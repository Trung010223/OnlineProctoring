from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml


SPLITS = ("train", "valid", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8", errors="replace"))
    return data["names"]


def find_image(images_dir: Path, stem: str) -> Path:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    matches = [p for p in images_dir.iterdir() if p.is_file() and p.stem == stem]
    if not matches:
        raise FileNotFoundError(stem)
    return matches[0]


def parse_label(label_path: Path) -> Counter[int]:
    counts: Counter[int] = Counter()
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    for line in text.splitlines() if text else []:
        cls = int(float(line.split()[0]))
        counts[cls] += 1
    return counts


def class_image_counts(root: Path, names: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for split in SPLITS:
        for label_path in (root / split / "labels").glob("*.txt"):
            seen = {names[class_id] for class_id in parse_label(label_path)}
            counts.update(seen)
    return counts


def collect_stats(root: Path, names: list[str]) -> dict:
    stats = {
        "splits": {},
        "totals": {"images": 0, "labels": 0, "boxes": 0, "empty_labels": 0, "class_image_counts": Counter(), "class_box_counts": Counter()},
    }
    for split in SPLITS:
        labels = list((root / split / "labels").glob("*.txt"))
        images = list((root / split / "images").iterdir())
        class_images: Counter[str] = Counter()
        class_boxes: Counter[str] = Counter()
        boxes_total = 0
        empty = 0
        for label_path in labels:
            box_counts = parse_label(label_path)
            if not box_counts:
                empty += 1
            for class_id in box_counts:
                class_images[names[class_id]] += 1
            for class_id, count in box_counts.items():
                class_boxes[names[class_id]] += count
                boxes_total += count
        stats["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": boxes_total,
            "empty_labels": empty,
            "class_image_counts": dict(sorted(class_images.items())),
            "class_box_counts": dict(sorted(class_boxes.items())),
        }
        stats["totals"]["images"] += len(images)
        stats["totals"]["labels"] += len(labels)
        stats["totals"]["boxes"] += boxes_total
        stats["totals"]["empty_labels"] += empty
        stats["totals"]["class_image_counts"].update(class_images)
        stats["totals"]["class_box_counts"].update(class_boxes)
    stats["totals"]["class_image_counts"] = dict(sorted(stats["totals"]["class_image_counts"].items()))
    stats["totals"]["class_box_counts"] = dict(sorted(stats["totals"]["class_box_counts"].items()))
    return stats


def trim(source: Path, output: Path, min_count: int, max_count: int) -> dict:
    if output.exists():
        raise SystemExit(f"Output folder already exists: {output}")
    shutil.copytree(source, output)

    names = read_names(output / "data.yaml")
    extra_id = names.index("extra_person")
    current = class_image_counts(output, names)
    removed = []

    train_labels = list((output / "train" / "labels").glob("*.txt"))
    while any(count > max_count for count in current.values()):
        best_label = None
        best_score = 0.0
        best_seen = set()
        for label_path in train_labels:
            if not label_path.exists():
                continue
            box_counts = parse_label(label_path)
            seen = set(box_counts)
            if extra_id in seen:
                continue
            if not seen:
                continue
            names_seen = {names[class_id] for class_id in seen}
            benefit = sum(max(0, current[name] - max_count) for name in names_seen)
            if benefit <= 0:
                continue
            penalty = sum(max(0, min_count - (current[name] - 1)) * 1000 for name in names_seen)
            score = benefit - penalty - len(seen) * 0.05
            if score > best_score:
                best_score = score
                best_label = label_path
                best_seen = seen
        if best_label is None:
            break
        image_path = find_image(output / "train" / "images", best_label.stem)
        image_path.unlink()
        best_label.unlink()
        for class_id in best_seen:
            current[names[class_id]] -= 1
        removed.append(best_label.name)

    stats = collect_stats(output, names)
    report = {
        "source": str(source),
        "output": str(output),
        "target_range": [min_count, max_count],
        "removed_train_images": len(removed),
        "removed_train_labels": removed,
        "stats": stats,
    }
    (output / "trim_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Trim overrepresented train classes without removing extra_person images.")
    parser.add_argument("--source", default="Data_ready_train")
    parser.add_argument("--output", default="Data_ready_train_balanced")
    parser.add_argument("--min", type=int, default=1600)
    parser.add_argument("--max", type=int, default=2000)
    args = parser.parse_args()
    report = trim(Path(args.source), Path(args.output), args.min, args.max)
    print(json.dumps({
        "removed_train_images": report["removed_train_images"],
        "totals": report["stats"]["totals"],
        "train": report["stats"]["splits"]["train"],
    }, indent=2))


if __name__ == "__main__":
    main()
