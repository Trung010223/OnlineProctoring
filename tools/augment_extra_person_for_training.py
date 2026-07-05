from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps
import yaml


SPLITS = ("train", "valid", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8", errors="replace"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[index] for index in sorted(names)]
    raise SystemExit(f"Could not read names from {data_yaml}")


def find_image(images_dir: Path, stem: str) -> Path:
    for ext in IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    matches = [p for p in images_dir.iterdir() if p.is_file() and p.stem == stem]
    if not matches:
        raise FileNotFoundError(f"Missing image for {stem} in {images_dir}")
    return matches[0]


def parse_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    boxes = []
    if not text:
        return boxes
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 columns, got {len(parts)}")
        cls = int(float(parts[0]))
        x, y, w, h = (float(value) for value in parts[1:])
        if cls < 0 or any(value < 0 or value > 1 for value in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"{label_path}:{line_no}: invalid YOLO annotation")
        boxes.append((cls, x, y, w, h))
    return boxes


def write_label(label_path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{cls} {x:.12g} {y:.12g} {w:.12g} {h:.12g}" for cls, x, y, w, h in boxes]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_data_yaml(output_root: Path, names: list[str]) -> None:
    data = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (output_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def jitter(image: Image.Image, rng: random.Random) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.85, 1.15))
    return image


def flip_boxes(boxes: list[tuple[int, float, float, float, float]]) -> list[tuple[int, float, float, float, float]]:
    return [(cls, 1.0 - x, y, w, h) for cls, x, y, w, h in boxes]


def crop_around_target(
    image: Image.Image,
    boxes: list[tuple[int, float, float, float, float]],
    target_class_id: int,
    rng: random.Random,
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]] | None:
    width, height = image.size
    target_boxes = [box for box in boxes if box[0] == target_class_id]
    if not target_boxes:
        return None

    target = rng.choice(target_boxes)
    _, tx, ty, tw, th = target
    cx = tx * width
    cy = ty * height
    target_w = tw * width
    target_h = th * height

    for _ in range(30):
        scale = rng.uniform(1.25, 2.2)
        crop_w = min(width, max(target_w * scale, width * rng.uniform(0.28, 0.55)))
        crop_h = min(height, max(target_h * scale, height * rng.uniform(0.35, 0.70)))

        left = cx - crop_w * rng.uniform(0.42, 0.58)
        top = cy - crop_h * rng.uniform(0.42, 0.58)
        left = max(0.0, min(left, width - crop_w))
        top = max(0.0, min(top, height - crop_h))
        right = left + crop_w
        bottom = top + crop_h

        new_boxes = []
        for cls, x, y, w, h in boxes:
            x1 = (x - w / 2) * width
            y1 = (y - h / 2) * height
            x2 = (x + w / 2) * width
            y2 = (y + h / 2) * height
            nx1 = max(x1, left)
            ny1 = max(y1, top)
            nx2 = min(x2, right)
            ny2 = min(y2, bottom)
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            old_area = (x2 - x1) * (y2 - y1)
            new_area = (nx2 - nx1) * (ny2 - ny1)
            min_keep = 0.75 if cls == target_class_id else 0.45
            if old_area <= 0 or new_area / old_area < min_keep:
                continue
            new_x = ((nx1 + nx2) / 2 - left) / crop_w
            new_y = ((ny1 + ny2) / 2 - top) / crop_h
            new_w = (nx2 - nx1) / crop_w
            new_h = (ny2 - ny1) / crop_h
            new_boxes.append((cls, new_x, new_y, new_w, new_h))

        if any(cls == target_class_id for cls, *_ in new_boxes):
            cropped = image.crop((round(left), round(top), round(right), round(bottom))).resize((width, height))
            return cropped, new_boxes
    return None


def collect_stats(root: Path, names: list[str]) -> dict:
    stats = {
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
    for split in SPLITS:
        image_count = len(list((root / split / "images").iterdir()))
        labels = list((root / split / "labels").glob("*.txt"))
        class_images: Counter[str] = Counter()
        class_boxes: Counter[str] = Counter()
        boxes_total = 0
        empty = 0
        for label_path in labels:
            boxes = parse_label(label_path)
            if not boxes:
                empty += 1
            seen = {names[cls] for cls, *_ in boxes}
            class_images.update(seen)
            for cls, *_ in boxes:
                class_boxes[names[cls]] += 1
                boxes_total += 1
        stats["splits"][split] = {
            "images": image_count,
            "labels": len(labels),
            "boxes": boxes_total,
            "empty_labels": empty,
            "class_image_counts": dict(sorted(class_images.items())),
            "class_box_counts": dict(sorted(class_boxes.items())),
        }
        stats["totals"]["images"] += image_count
        stats["totals"]["labels"] += len(labels)
        stats["totals"]["boxes"] += boxes_total
        stats["totals"]["empty_labels"] += empty
        stats["totals"]["class_image_counts"].update(class_images)
        stats["totals"]["class_box_counts"].update(class_boxes)
    stats["totals"]["class_image_counts"] = dict(sorted(stats["totals"]["class_image_counts"].items()))
    stats["totals"]["class_box_counts"] = dict(sorted(stats["totals"]["class_box_counts"].items()))
    return stats


def augment_extra_person(source: Path, output: Path, target_total: int, seed: int) -> dict:
    if output.exists():
        raise SystemExit(f"Output folder already exists: {output}")

    names = read_names(source / "data.yaml")
    extra_id = names.index("extra_person")
    rng = random.Random(seed)

    shutil.copytree(source, output)
    write_data_yaml(output, names)

    before = collect_stats(output, names)
    current_total = before["totals"]["class_image_counts"].get("extra_person", 0)
    needed = max(0, target_total - current_total)

    train_images_dir = output / "train" / "images"
    train_labels_dir = output / "train" / "labels"
    candidates = []
    for label_path in sorted(train_labels_dir.glob("*.txt")):
        boxes = parse_label(label_path)
        if any(cls == extra_id for cls, *_ in boxes):
            candidates.append((label_path, find_image(train_images_dir, label_path.stem), boxes))
    if needed and not candidates:
        raise SystemExit("No train candidates found for extra_person")

    generated = 0
    attempts = 0
    class_gain: Counter[str] = Counter()
    recipes = ("crop_jitter", "crop_flip_jitter", "crop_jitter")
    while generated < needed and attempts < needed * 30:
        attempts += 1
        label_path, image_path, boxes = rng.choice(candidates)
        image = Image.open(image_path).convert("RGB")
        augmented = crop_around_target(image, boxes, extra_id, rng)
        if augmented is None:
            continue
        out_image, out_boxes = augmented
        recipe = recipes[generated % len(recipes)]
        if "flip" in recipe:
            out_image = ImageOps.mirror(out_image)
            out_boxes = flip_boxes(out_boxes)
        out_image = jitter(out_image, rng)
        if not any(cls == extra_id for cls, *_ in out_boxes):
            continue

        generated += 1
        stem = f"aug_extra_person_fix_{generated:04d}_{recipe}_{abs(hash((label_path.stem, generated, seed))) % 10**10}"
        out_image.save(train_images_dir / f"{stem}.jpg", quality=95)
        write_label(train_labels_dir / f"{stem}.txt", out_boxes)
        class_gain.update({names[cls] for cls, *_ in out_boxes})

    after = collect_stats(output, names)
    report = {
        "source": str(source),
        "output": str(output),
        "seed": seed,
        "target_extra_person_total_images": target_total,
        "before": before,
        "generated_images": generated,
        "generation_attempts": attempts,
        "generated_image_class_gain": dict(sorted(class_gain.items())),
        "after": after,
        "note": "Only train split was augmented; valid/test stayed unchanged for honest evaluation.",
    }
    (output / "fix_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "stats.json").write_text(json.dumps(after, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fix underrepresented extra_person by train-only safe augmentation.")
    parser.add_argument("--source", default="Data_split_70_15_15_v2")
    parser.add_argument("--output", default="Data_ready_train")
    parser.add_argument("--target-extra-person", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = augment_extra_person(Path(args.source), Path(args.output), args.target_extra_person, args.seed)
    after = report["after"]
    print(json.dumps({
        "generated_images": report["generated_images"],
        "totals": after["totals"],
        "train_class_image_counts": after["splits"]["train"]["class_image_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
