from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml


SOURCE_SPLITS = ("train", "valid", "test")
TARGET_SPLITS = ("train", "valid", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class Item:
    image_path: Path
    label_path: Path
    class_ids: frozenset[int]
    box_counts: Counter[int]


def read_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8", errors="replace"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[index] for index in sorted(names)]
    raise SystemExit(f"Could not read class names from {data_yaml}")


def write_data_yaml(output_root: Path, names: list[str]) -> None:
    data = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def find_image(images_dir: Path, stem: str) -> Path:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    matches = [p for p in images_dir.iterdir() if p.is_file() and p.stem == stem]
    if not matches:
        raise FileNotFoundError(f"Missing image for {stem} in {images_dir}")
    return matches[0]


def parse_label(label_path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return counts
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 columns, got {len(parts)}")
        cls = int(float(parts[0]))
        values = [float(value) for value in parts[1:]]
        if cls < 0 or any(value < 0 or value > 1 for value in values) or values[2] <= 0 or values[3] <= 0:
            raise ValueError(f"{label_path}:{line_no}: invalid YOLO annotation")
        counts[cls] += 1
    return counts


def load_items(source_root: Path) -> list[Item]:
    items: list[Item] = []
    seen_stems: set[str] = set()
    for split in SOURCE_SPLITS:
        label_dir = source_root / split / "labels"
        image_dir = source_root / split / "images"
        for label_path in sorted(label_dir.glob("*.txt")):
            # If the same stem accidentally exists in more than one split, keep the first.
            if label_path.stem in seen_stems:
                continue
            seen_stems.add(label_path.stem)
            box_counts = parse_label(label_path)
            items.append(
                Item(
                    image_path=find_image(image_dir, label_path.stem),
                    label_path=label_path,
                    class_ids=frozenset(box_counts),
                    box_counts=box_counts,
                )
            )
    return items


def split_targets(total: int, train_ratio: float, valid_ratio: float, test_ratio: float) -> dict[str, int]:
    ratios = {"train": train_ratio, "valid": valid_ratio, "test": test_ratio}
    raw = {split: total * ratio for split, ratio in ratios.items()}
    targets = {split: int(raw[split]) for split in TARGET_SPLITS}
    remaining = total - sum(targets.values())
    for split in sorted(TARGET_SPLITS, key=lambda name: raw[name] - targets[name], reverse=True)[:remaining]:
        targets[split] += 1
    return targets


def class_image_totals(items: list[Item], class_count: int) -> Counter[int]:
    totals: Counter[int] = Counter()
    for item in items:
        for class_id in item.class_ids:
            if 0 <= class_id < class_count:
                totals[class_id] += 1
    return totals


def choose_split(
    item: Item,
    split_items: dict[str, list[Item]],
    split_class_counts: dict[str, Counter[int]],
    target_sizes: dict[str, int],
    target_class_counts: dict[str, dict[int, float]],
) -> str:
    best_split = ""
    best_score = float("-inf")
    for split in TARGET_SPLITS:
        if len(split_items[split]) >= target_sizes[split]:
            continue
        size_deficit = target_sizes[split] - len(split_items[split])
        score = (size_deficit / max(target_sizes[split], 1)) * 0.5
        if item.class_ids:
            for class_id in item.class_ids:
                target = max(target_class_counts[split].get(class_id, 0), 1)
                class_deficit = target - split_class_counts[split][class_id]
                score += max(class_deficit, 0) / target * 100
                score -= max(-class_deficit, 0) / target * 500
        else:
            # Empty labels should follow the split size ratio.
            score += size_deficit / max(target_sizes[split], 1) * 20
        if score > best_score:
            best_score = score
            best_split = split
    if not best_split:
        best_split = min(TARGET_SPLITS, key=lambda split: len(split_items[split]) - target_sizes[split])
    return best_split


def assign_splits(items: list[Item], names: list[str], targets: dict[str, int], ratios: dict[str, float], seed: int) -> dict[str, list[Item]]:
    rng = random.Random(seed)
    class_totals = class_image_totals(items, len(names))
    target_class_counts = {
        split: {class_id: class_totals[class_id] * ratios[split] for class_id in range(len(names))}
        for split in TARGET_SPLITS
    }
    split_items = {split: [] for split in TARGET_SPLITS}
    split_class_counts = {split: Counter() for split in TARGET_SPLITS}

    empty_items = [item for item in items if not item.class_ids]
    non_empty_items = [item for item in items if item.class_ids]
    rng.shuffle(empty_items)

    empty_targets = split_targets(len(empty_items), ratios["train"], ratios["valid"], ratios["test"])
    cursor = 0
    for split in TARGET_SPLITS:
        for item in empty_items[cursor : cursor + empty_targets[split]]:
            split_items[split].append(item)
        cursor += empty_targets[split]

    ordered = list(non_empty_items)
    rng.shuffle(ordered)
    ordered.sort(key=lambda item: (min((class_totals[class_id] for class_id in item.class_ids), default=10**9), len(item.class_ids)))

    for item in ordered:
        split = choose_split(item, split_items, split_class_counts, targets, target_class_counts)
        split_items[split].append(item)
        for class_id in item.class_ids:
            split_class_counts[split][class_id] += 1
    return split_items


def copy_split_items(output_root: Path, names: list[str], split_items: dict[str, list[Item]]) -> None:
    if output_root.exists():
        raise SystemExit(f"Output folder already exists: {output_root}")
    for split in TARGET_SPLITS:
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)
    write_data_yaml(output_root, names)
    for split, items in split_items.items():
        for item in items:
            shutil.copy2(item.image_path, output_root / split / "images" / item.image_path.name)
            shutil.copy2(item.label_path, output_root / split / "labels" / item.label_path.name)


def build_stats(split_items: dict[str, list[Item]], names: list[str], source_root: Path, ratios: dict[str, float], seed: int) -> dict:
    stats = {
        "source": str(source_root),
        "ratios": ratios,
        "seed": seed,
        "classes": names,
        "splits": {},
        "totals": {
            "images": 0,
            "labels": 0,
            "boxes": 0,
            "empty_labels": 0,
            "class_image_counts": Counter(),
            "class_box_counts": Counter(),
        },
    }
    for split in TARGET_SPLITS:
        class_image_counts: Counter[str] = Counter()
        class_box_counts: Counter[str] = Counter()
        boxes = 0
        empty = 0
        for item in split_items[split]:
            if not item.class_ids:
                empty += 1
            for class_id in item.class_ids:
                class_image_counts[names[class_id]] += 1
            for class_id, count in item.box_counts.items():
                class_box_counts[names[class_id]] += count
                boxes += count
        stats["splits"][split] = {
            "images": len(split_items[split]),
            "labels": len(split_items[split]),
            "boxes": boxes,
            "empty_labels": empty,
            "class_image_counts": dict(sorted(class_image_counts.items())),
            "class_box_counts": dict(sorted(class_box_counts.items())),
        }
        stats["totals"]["images"] += len(split_items[split])
        stats["totals"]["labels"] += len(split_items[split])
        stats["totals"]["boxes"] += boxes
        stats["totals"]["empty_labels"] += empty
        stats["totals"]["class_image_counts"].update(class_image_counts)
        stats["totals"]["class_box_counts"].update(class_box_counts)
    stats["totals"]["class_image_counts"] = dict(sorted(stats["totals"]["class_image_counts"].items()))
    stats["totals"]["class_box_counts"] = dict(sorted(stats["totals"]["class_box_counts"].items()))
    return stats


def print_summary(stats: dict) -> None:
    print("\n=== Split summary ===")
    print(f"{'split':<8} {'images':>8} {'labels':>8} {'boxes':>8} {'empty':>8}")
    for split in TARGET_SPLITS:
        row = stats["splits"][split]
        print(f"{split:<8} {row['images']:>8} {row['labels']:>8} {row['boxes']:>8} {row['empty_labels']:>8}")
    print("\n=== Class image counts by split ===")
    names = stats["classes"]
    print(f"{'class':<14} {'train':>8} {'valid':>8} {'test':>8} {'total':>8}")
    for name in names:
        train = stats["splits"]["train"]["class_image_counts"].get(name, 0)
        valid = stats["splits"]["valid"]["class_image_counts"].get(name, 0)
        test = stats["splits"]["test"]["class_image_counts"].get(name, 0)
        print(f"{name:<14} {train:>8} {valid:>8} {test:>8} {train + valid + test:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resplit a YOLO dataset into train/valid/test ratios.")
    parser.add_argument("--source", default="Data")
    parser.add_argument("--output", default="Data_split_70_15_15")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--valid", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total_ratio = args.train + args.valid + args.test
    if abs(total_ratio - 1.0) > 1e-6:
        raise SystemExit(f"Ratios must sum to 1.0, got {total_ratio}")

    source_root = Path(args.source)
    output_root = Path(args.output)
    names = read_names(source_root / "data.yaml")
    items = load_items(source_root)
    ratios = {"train": args.train, "valid": args.valid, "test": args.test}
    targets = split_targets(len(items), args.train, args.valid, args.test)
    split_items = assign_splits(items, names, targets, ratios, args.seed)
    copy_split_items(output_root, names, split_items)
    stats = build_stats(split_items, names, source_root, ratios, args.seed)
    stats["target_split_sizes"] = targets
    (output_root / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print_summary(stats)
    print(f"\nSaved dataset: {output_root}")


if __name__ == "__main__":
    main()
