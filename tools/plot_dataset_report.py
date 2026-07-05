from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml


SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GENERATED_MARKERS = ("_aug_", "_generated_")
COLORS = {
    "book": "#4E79A7",
    "earphone": "#F28E2B",
    "headphones": "#E15759",
    "laptop": "#76B7B2",
    "phone": "#59A14F",
    "smartwatch": "#EDC948",
    "extra_person": "#B07AA1",
    "student": "#FF9DA7",
}


def read_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8", errors="replace"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list):
        return names
    if isinstance(names, dict):
        return [names[index] for index in sorted(names)]
    raise SystemExit(f"Could not find names in {data_yaml}")


def parse_label(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    text = label_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    boxes = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 columns, got {len(parts)}")
        cls = int(float(parts[0]))
        x, y, w, h = (float(value) for value in parts[1:])
        if cls < 0 or any(value < 0 or value > 1 for value in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f"{label_path}:{line_no}: invalid YOLO bbox")
        boxes.append((cls, x, y, w, h))
    return boxes


def collect(root: Path, names: list[str]) -> dict:
    data = {
        "splits": {},
        "totals": {
            "images": 0,
            "labels": 0,
            "boxes": 0,
            "empty_labels": 0,
            "class_image_counts": Counter(),
            "class_box_counts": Counter(),
        },
        "bbox_area_by_class": defaultdict(list),
        "bbox_aspect_by_class": defaultdict(list),
        "objects_per_image": [],
        "cooccurrence": np.zeros((len(names), len(names)), dtype=int),
    }

    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        images = [p for p in image_dir.iterdir() if p.is_file()] if image_dir.exists() else []
        labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []
        split_image_counts: Counter[str] = Counter()
        split_box_counts: Counter[str] = Counter()
        boxes_total = 0
        empty = 0

        for label_path in labels:
            boxes = parse_label(label_path)
            if not boxes:
                empty += 1
            seen = {cls for cls, *_ in boxes}
            for cls in seen:
                if 0 <= cls < len(names):
                    split_image_counts[names[cls]] += 1
            for class_a in seen:
                for class_b in seen:
                    if 0 <= class_a < len(names) and 0 <= class_b < len(names):
                        data["cooccurrence"][class_a, class_b] += 1
            for cls, _, _, width, height in boxes:
                class_name = names[cls]
                split_box_counts[class_name] += 1
                data["bbox_area_by_class"][class_name].append(width * height)
                data["bbox_aspect_by_class"][class_name].append(width / height)
                boxes_total += 1
            data["objects_per_image"].append(len(boxes))

        data["splits"][split] = {
            "images": len(images),
            "labels": len(labels),
            "boxes": boxes_total,
            "empty_labels": empty,
            "class_image_counts": split_image_counts,
            "class_box_counts": split_box_counts,
        }
        data["totals"]["images"] += len(images)
        data["totals"]["labels"] += len(labels)
        data["totals"]["boxes"] += boxes_total
        data["totals"]["empty_labels"] += empty
        data["totals"]["class_image_counts"].update(split_image_counts)
        data["totals"]["class_box_counts"].update(split_box_counts)

    return data


def save_bar(values: dict[str, int], title: str, ylabel: str, output: Path, target_band: tuple[int, int] | None = None) -> None:
    labels = list(values)
    counts = [values[label] for label in labels]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(labels, counts, color=[COLORS.get(label, "#999999") for label in labels])
    if target_band:
        ax.axhspan(target_band[0], target_band[1], color="#D9EAD3", alpha=0.45, label=f"target {target_band[0]}-{target_band[1]}")
        ax.legend(loc="upper right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_split_grouped(data: dict, names: list[str], output: Path) -> None:
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    for idx, split in enumerate(SPLITS):
        values = [data["splits"][split]["class_image_counts"].get(name, 0) for name in names]
        ax.bar(x + (idx - 1) * width, values, width, label=split)
    ax.set_title("Images containing each class by split")
    ax.set_ylabel("Images")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_split_totals(data: dict, output: Path) -> None:
    splits = list(SPLITS)
    images = [data["splits"][split]["images"] for split in splits]
    boxes = [data["splits"][split]["boxes"] for split in splits]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].pie(images, labels=splits, autopct="%1.1f%%", startangle=90, colors=["#4E79A7", "#F28E2B", "#59A14F"])
    axes[0].set_title("Image split ratio")
    axes[1].pie(boxes, labels=splits, autopct="%1.1f%%", startangle=90, colors=["#4E79A7", "#F28E2B", "#59A14F"])
    axes[1].set_title("Box split ratio")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_hist(values: list[float], title: str, xlabel: str, output: Path, bins=40, log_x: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(values, bins=bins, color="#4E79A7", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    if log_x:
        ax.set_xscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_boxplot_by_class(values_by_class: dict[str, list[float]], names: list[str], title: str, ylabel: str, output: Path) -> None:
    values = [values_by_class.get(name, []) for name in names]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(values, tick_labels=names, showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_heatmap(matrix: np.ndarray, names: list[str], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_title("Class co-occurrence by image")
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            value = matrix[i, j]
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8, color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_generated_chart(dataset_root: Path, output: Path) -> None:
    values = {}
    found_from_filenames = False
    for split in SPLITS:
        image_dir = dataset_root / split / "images"
        generated = 0
        if image_dir.exists():
            for image_path in image_dir.iterdir():
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                name = image_path.name.lower()
                if any(marker in name for marker in GENERATED_MARKERS):
                    generated += 1
        values[split] = generated
        found_from_filenames = found_from_filenames or generated > 0

    if found_from_filenames:
        save_bar(values, "Generated images by split", "Generated images", output)
        return

    stats_path = dataset_root / "stats.json"
    if not stats_path.exists():
        save_bar(values, "Generated images by split", "Generated images", output)
        return
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    splits = stats.get("splits", {})
    values = {split: splits.get(split, {}).get("generated_images", 0) for split in SPLITS}
    save_bar(values, "Generated images by split", "Generated images", output)


def write_summary(output: Path, data: dict, names: list[str]) -> None:
    summary = {
        "classes": names,
        "totals": {
            "images": data["totals"]["images"],
            "labels": data["totals"]["labels"],
            "boxes": data["totals"]["boxes"],
            "empty_labels": data["totals"]["empty_labels"],
            "class_image_counts": dict(sorted(data["totals"]["class_image_counts"].items())),
            "class_box_counts": dict(sorted(data["totals"]["class_box_counts"].items())),
            "objects_per_image_mean": float(np.mean(data["objects_per_image"])) if data["objects_per_image"] else 0.0,
            "objects_per_image_median": float(np.median(data["objects_per_image"])) if data["objects_per_image"] else 0.0,
        },
        "splits": {
            split: {
                "images": data["splits"][split]["images"],
                "labels": data["splits"][split]["labels"],
                "boxes": data["splits"][split]["boxes"],
                "empty_labels": data["splits"][split]["empty_labels"],
                "class_image_counts": dict(sorted(data["splits"][split]["class_image_counts"].items())),
                "class_box_counts": dict(sorted(data["splits"][split]["class_box_counts"].items())),
            }
            for split in SPLITS
        },
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pre-training evaluation charts for a YOLO dataset.")
    parser.add_argument("--dataset", default="Data")
    parser.add_argument("--output", default="reports/Data_pretraining")
    parser.add_argument("--min-target", type=int, default=1600)
    parser.add_argument("--max-target", type=int, default=2000)
    args = parser.parse_args()

    root = Path(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    names = read_names(root / "data.yaml")
    data = collect(root, names)
    class_images = {name: data["totals"]["class_image_counts"].get(name, 0) for name in names}
    class_boxes = {name: data["totals"]["class_box_counts"].get(name, 0) for name in names}
    object_counts = data["objects_per_image"]
    areas = [area for values in data["bbox_area_by_class"].values() for area in values]
    aspects = [aspect for values in data["bbox_aspect_by_class"].values() for aspect in values]

    save_bar(class_images, "Images per class before training", "Images containing class", output / "01_images_per_class.png", target_band=(args.min_target, args.max_target))
    save_bar(class_boxes, "Bounding boxes per class before training", "Boxes", output / "02_boxes_per_class.png")
    save_split_grouped(data, names, output / "03_class_images_by_split.png")
    save_split_totals(data, output / "04_split_ratios.png")
    save_hist(object_counts, "Objects per image", "Objects", output / "05_objects_per_image.png", bins=range(0, max(object_counts) + 2))
    save_hist(areas, "Bounding box normalized area distribution", "BBox area (w*h)", output / "06_bbox_area_distribution.png", bins=50)
    save_hist(aspects, "Bounding box aspect ratio distribution", "BBox width/height", output / "07_bbox_aspect_ratio_distribution.png", bins=50, log_x=True)
    save_boxplot_by_class(data["bbox_area_by_class"], names, "BBox area by class", "Normalized area", output / "08_bbox_area_by_class.png")
    save_heatmap(data["cooccurrence"], names, output / "09_class_cooccurrence.png")
    save_generated_chart(root, output / "10_generated_images_by_split.png")
    write_summary(output, data, names)

    print(json.dumps({"output": str(output), "charts": sorted(p.name for p in output.glob("*.png"))}, indent=2))


if __name__ == "__main__":
    main()
