from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


TARGET_NAMES = [
    "book",
    "earphone",
    "headphones",
    "laptop",
    "phone",
    "smartwatch",
    "extra_person",
    "student",
]

SOURCE_TO_TARGET = {
    0: 0,  # book -> book
    1: 4,  # cell phone -> phone
    2: 2,  # headphone -> headphones
    3: 3,  # laptop -> laptop
    4: None,  # person -> skipped to avoid overtraining the student class
    5: None,  # tv -> skipped
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    split: str
    mapped_classes: frozenset[int]
    label_lines: tuple[str, ...]
    digest: str = ""


def image_stem_candidates(label: Path) -> list[Path]:
    image_dir = label.parent.parent / "images"
    return [image_dir / f"{label.stem}{ext}" for ext in IMAGE_EXTS]


def find_image(label: Path) -> Path | None:
    for candidate in image_stem_candidates(label):
        if candidate.exists():
            return candidate
    return None


def file_digest(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def convert_label(label: Path) -> tuple[tuple[str, ...], frozenset[int], Counter]:
    lines: list[str] = []
    mapped_classes: set[int] = set()
    skipped = Counter()

    for raw_line in label.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            skipped["bad_label_format"] += 1
            continue
        try:
            source_class = int(float(parts[0]))
            values = [float(value) for value in parts[1:]]
        except ValueError:
            skipped["bad_label_value"] += 1
            continue

        target_class = SOURCE_TO_TARGET.get(source_class)
        if target_class is None:
            skipped[f"skip_source_class_{source_class}"] += 1
            continue
        if not all(0.0 <= value <= 1.0 for value in values):
            skipped["bad_box_range"] += 1
            continue
        width = values[2]
        height = values[3]
        if width <= 0.001 or height <= 0.001:
            skipped["tiny_or_invalid_box"] += 1
            continue

        mapped_classes.add(target_class)
        lines.append(f"{target_class} {values[0]:.10f} {values[1]:.10f} {values[2]:.10f} {values[3]:.10f}")

    return tuple(lines), frozenset(mapped_classes), skipped


def collect_samples(source: Path) -> tuple[list[Sample], Counter]:
    samples: list[Sample] = []
    skipped = Counter()

    for split in ("train", "valid", "test"):
        label_dir = source / split / "labels"
        if not label_dir.exists():
            continue
        for label in label_dir.glob("*.txt"):
            image = find_image(label)
            if image is None:
                skipped["missing_image"] += 1
                continue
            converted_lines, mapped_classes, label_skipped = convert_label(label)
            skipped.update(label_skipped)
            if not converted_lines:
                skipped["no_mapped_boxes"] += 1
                continue
            samples.append(
                Sample(
                    image=image,
                    label=label,
                    split=split,
                    mapped_classes=mapped_classes,
                    label_lines=converted_lines,
                )
            )
    return samples, skipped


def validate_and_dedupe_selected(samples: list[Sample], skipped: Counter) -> list[Sample]:
    selected: list[Sample] = []
    seen_digests: set[str] = set()
    for sample in samples:
        if not validate_image(sample.image):
            skipped["bad_image"] += 1
            continue
        digest = file_digest(sample.image)
        if digest in seen_digests:
            skipped["duplicate_selected_image"] += 1
            continue
        seen_digests.add(digest)
        selected.append(
            Sample(
                image=sample.image,
                label=sample.label,
                split=sample.split,
                mapped_classes=sample.mapped_classes,
                label_lines=sample.label_lines,
                digest=digest,
            )
        )
    return selected


def count_class_images(dataset: Path) -> Counter:
    counts = Counter()
    for split in ("train", "valid", "test"):
        label_dir = dataset / split / "labels"
        if not label_dir.exists():
            continue
        for label in label_dir.glob("*.txt"):
            classes = set()
            for raw_line in label.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if not parts:
                    continue
                try:
                    cls = int(float(parts[0]))
                except ValueError:
                    continue
                if 0 <= cls < len(TARGET_NAMES):
                    classes.add(cls)
            for cls in classes:
                counts[cls] += 1
    return counts


def split_samples(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    rng = random.Random(seed)
    grouped: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        primary = min(sample.mapped_classes)
        grouped[primary].append(sample)

    result = {"train": [], "valid": [], "test": []}
    for items in grouped.values():
        rng.shuffle(items)
        total = len(items)
        train_n = int(total * 0.70)
        valid_n = int(total * 0.15)
        result["train"].extend(items[:train_n])
        result["valid"].extend(items[train_n : train_n + valid_n])
        result["test"].extend(items[train_n + valid_n :])

    for split_items in result.values():
        rng.shuffle(split_items)
    return result


def select_balanced_additions(
    samples: list[Sample],
    base_counts: Counter,
    per_class_cap: int,
    max_target_after_merge: int,
    seed: int,
) -> list[Sample]:
    rng = random.Random(seed)
    selected: list[Sample] = []
    current_add = Counter()
    candidates = samples[:]
    rng.shuffle(candidates)

    def deficit(cls: int) -> int:
        target_room = max(0, max_target_after_merge - base_counts.get(cls, 0))
        return max(0, min(per_class_cap, target_room) - current_add[cls])

    def allowed(sample: Sample) -> bool:
        return all(deficit(cls) > 0 for cls in sample.mapped_classes)

    candidates.sort(key=lambda sample: (len(sample.mapped_classes), min(sample.mapped_classes)))
    for sample in candidates:
        if not allowed(sample):
            continue
        selected.append(sample)
        for cls in sample.mapped_classes:
            current_add[cls] += 1

    rng.shuffle(selected)
    return selected


def copy_base_dataset(base: Path, output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    for source_path in base.rglob("*"):
        relative = source_path.relative_to(base)
        target_path = output / relative
        if source_path.is_dir():
            target_path.mkdir(parents=True, exist_ok=True)
            continue
        if source_path.name.endswith(".cache") or source_path.name == "labels.cache":
            continue
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if relative.parts and len(relative.parts) >= 2 and relative.parts[-2] == "images":
            try:
                os.link(source_path, target_path)
            except OSError:
                shutil.copy2(source_path, target_path)
        else:
            shutil.copy2(source_path, target_path)


def unique_target_paths(output: Path, split: str, image: Path) -> tuple[Path, Path]:
    prefix = "data2__"
    image_name = prefix + image.name
    image_target = output / split / "images" / image_name
    label_target = output / split / "labels" / f"{Path(image_name).stem}.txt"
    counter = 1
    while image_target.exists() or label_target.exists():
        image_name = f"{prefix}{image.stem}_{counter}{image.suffix}"
        image_target = output / split / "images" / image_name
        label_target = output / split / "labels" / f"{Path(image_name).stem}.txt"
        counter += 1
    return image_target, label_target


def copy_selected(output: Path, split_map: dict[str, list[Sample]]) -> Counter:
    added_counts = Counter()
    for split, samples in split_map.items():
        image_dir = output / split / "images"
        label_dir = output / split / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            image_target, label_target = unique_target_paths(output, split, sample.image)
            shutil.copy2(sample.image, image_target)
            label_target.write_text("\n".join(sample.label_lines) + "\n", encoding="utf-8")
            for cls in sample.mapped_classes:
                added_counts[cls] += 1
    return added_counts


def write_data_yaml(output: Path) -> None:
    lines = [
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        f"nc: {len(TARGET_NAMES)}",
        "names:",
        *[f"- {name}" for name in TARGET_NAMES],
        "",
    ]
    (output / "data.yaml").write_text("\n".join(lines), encoding="utf-8")


def print_counts(title: str, counts: Counter) -> None:
    print(f"\n{title}")
    print("class                 count")
    print("--------------------------")
    for idx, name in enumerate(TARGET_NAMES):
        print(f"{name:<20} {counts.get(idx, 0):>5}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely merge Data2 into the training dataset with class mapping and caps.")
    parser.add_argument("--base", type=Path, default=Path("Data_ready_train_balanced"))
    parser.add_argument("--source", type=Path, default=Path("Data2"))
    parser.add_argument("--output", type=Path, default=Path("Data_ready_train_plus_data2"))
    parser.add_argument("--per-class-cap", type=int, default=600)
    parser.add_argument("--max-target-after-merge", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base = args.base
    source = args.source
    output = args.output
    if not base.exists():
        raise SystemExit(f"Base dataset not found: {base}")
    if not source.exists():
        raise SystemExit(f"Source dataset not found: {source}")

    base_counts = count_class_images(base)
    samples, skipped = collect_samples(source)
    source_mapped_counts = Counter()
    for sample in samples:
        for cls in sample.mapped_classes:
            source_mapped_counts[cls] += 1

    selected = select_balanced_additions(
        samples=samples,
        base_counts=base_counts,
        per_class_cap=args.per_class_cap,
        max_target_after_merge=args.max_target_after_merge,
        seed=args.seed,
    )
    selected = validate_and_dedupe_selected(selected, skipped)
    split_map = split_samples(selected, seed=args.seed)

    copy_base_dataset(base, output)
    added_counts = copy_selected(output, split_map)
    write_data_yaml(output)
    final_counts = count_class_images(output)

    report = {
        "base": str(base),
        "source": str(source),
        "output": str(output),
        "mapping": {
            "book": "book",
            "cell phone": "phone",
            "headphone": "headphones",
            "laptop": "laptop",
            "person": "skipped",
            "tv": "skipped",
        },
        "per_class_cap": args.per_class_cap,
        "max_target_after_merge": args.max_target_after_merge,
        "skipped": dict(skipped),
        "selected_images": len(selected),
        "split_added_images": {split: len(items) for split, items in split_map.items()},
        "base_class_images": {TARGET_NAMES[idx]: base_counts.get(idx, 0) for idx in range(len(TARGET_NAMES))},
        "source_mapped_class_images": {TARGET_NAMES[idx]: source_mapped_counts.get(idx, 0) for idx in range(len(TARGET_NAMES))},
        "added_class_images": {TARGET_NAMES[idx]: added_counts.get(idx, 0) for idx in range(len(TARGET_NAMES))},
        "final_class_images": {TARGET_NAMES[idx]: final_counts.get(idx, 0) for idx in range(len(TARGET_NAMES))},
    }
    (output / "merge_data2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print_counts("Base class image counts", base_counts)
    print_counts("Data2 mapped class image counts", source_mapped_counts)
    print_counts("Added class image counts", added_counts)
    print_counts("Final class image counts", final_counts)
    print("\nSkipped")
    for key, value in sorted(skipped.items()):
        print(f"{key:<24} {value}")
    print(f"\nSelected images: {len(selected)}")
    print(f"Split additions: {report['split_added_images']}")
    print(f"Saved dataset: {output}")
    print(f"Saved report: {output / 'merge_data2_report.json'}")


if __name__ == "__main__":
    main()
