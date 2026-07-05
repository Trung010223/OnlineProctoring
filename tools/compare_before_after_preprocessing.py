from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SPLITS = ("train", "valid", "test")
COLORS = {
    "before": "#4E79A7",
    "after": "#F28E2B",
    "target": "#59A14F",
}


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Summary not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_grouped_bar(
    labels: list[str],
    before: list[float],
    after: list[float],
    title: str,
    ylabel: str,
    output: Path,
    target_band: tuple[float, float] | None = None,
) -> None:
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 6))
    if target_band:
        ax.axhspan(target_band[0], target_band[1], color=COLORS["target"], alpha=0.18, label=f"target {target_band[0]:.0f}-{target_band[1]:.0f}")
    bars_before = ax.bar(x - width / 2, before, width, label="Before", color=COLORS["before"])
    bars_after = ax.bar(x + width / 2, after, width, label="After", color=COLORS["after"])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(bars_before, padding=3, fontsize=8, fmt="%.0f")
    ax.bar_label(bars_after, padding=3, fontsize=8, fmt="%.0f")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_split_ratio(before_summary: dict, after_summary: dict, output: Path) -> None:
    before_total = before_summary["totals"]["images"]
    after_total = after_summary["totals"]["images"]
    before = [before_summary["splits"][split]["images"] / before_total * 100 for split in SPLITS]
    after = [after_summary["splits"][split]["images"] / after_total * 100 for split in SPLITS]
    x = np.arange(len(SPLITS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    bars_before = ax.bar(x - width / 2, before, width, label="Before", color=COLORS["before"])
    bars_after = ax.bar(x + width / 2, after, width, label="After", color=COLORS["after"])
    ax.axhline(70, color="#333333", linewidth=1, linestyle="--", alpha=0.55)
    ax.axhline(15, color="#333333", linewidth=1, linestyle="--", alpha=0.55)
    ax.set_title("Image split ratio before vs after preprocessing")
    ax.set_ylabel("Images (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(SPLITS)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    ax.bar_label(bars_before, padding=3, fontsize=9, fmt="%.1f%%")
    ax.bar_label(bars_after, padding=3, fontsize=9, fmt="%.1f%%")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_totals(before_summary: dict, after_summary: dict, output: Path) -> None:
    labels = ["images", "labels", "boxes", "empty labels"]
    before = [
        before_summary["totals"]["images"],
        before_summary["totals"]["labels"],
        before_summary["totals"]["boxes"],
        before_summary["totals"]["empty_labels"],
    ]
    after = [
        after_summary["totals"]["images"],
        after_summary["totals"]["labels"],
        after_summary["totals"]["boxes"],
        after_summary["totals"]["empty_labels"],
    ]
    save_grouped_bar(labels, before, after, "Dataset totals before vs after preprocessing", "Count", output)


def save_balance_scores(before_summary: dict, after_summary: dict, classes: list[str], output: Path) -> dict:
    before_counts = np.array([before_summary["totals"]["class_image_counts"].get(name, 0) for name in classes], dtype=float)
    after_counts = np.array([after_summary["totals"]["class_image_counts"].get(name, 0) for name in classes], dtype=float)

    metrics = {
        "min_class_images_before": int(before_counts.min()),
        "max_class_images_before": int(before_counts.max()),
        "class_image_range_before": int(before_counts.max() - before_counts.min()),
        "coefficient_variation_before": float(before_counts.std() / before_counts.mean()),
        "min_class_images_after": int(after_counts.min()),
        "max_class_images_after": int(after_counts.max()),
        "class_image_range_after": int(after_counts.max() - after_counts.min()),
        "coefficient_variation_after": float(after_counts.std() / after_counts.mean()),
    }

    labels = ["min class", "max class", "range", "CV x100"]
    before = [
        metrics["min_class_images_before"],
        metrics["max_class_images_before"],
        metrics["class_image_range_before"],
        metrics["coefficient_variation_before"] * 100,
    ]
    after = [
        metrics["min_class_images_after"],
        metrics["max_class_images_after"],
        metrics["class_image_range_after"],
        metrics["coefficient_variation_after"] * 100,
    ]
    save_grouped_bar(labels, before, after, "Class balance metrics before vs after", "Value", output)
    return metrics


def save_per_split_class_heatmap(summary: dict, classes: list[str], title: str, output: Path) -> None:
    matrix = np.array(
        [[summary["splits"][split]["class_image_counts"].get(name, 0) for name in classes] for split in SPLITS],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(12, 4))
    image = ax.imshow(matrix, cmap="YlGnBu")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(SPLITS)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(SPLITS)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, f"{matrix[row, col]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dataset reports before and after preprocessing.")
    parser.add_argument("--before", default="reports/Data_initial/summary.json")
    parser.add_argument("--after", default="reports/Data_ready_train_plus_data2_training_eval/summary.json")
    parser.add_argument("--output", default="reports/dataset_before_after_preprocessing")
    parser.add_argument("--target-min", type=int, default=1600)
    parser.add_argument("--target-max", type=int, default=2400)
    args = parser.parse_args()

    before_summary = load_summary(Path(args.before))
    after_summary = load_summary(Path(args.after))
    classes = before_summary["classes"]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    before_images = [before_summary["totals"]["class_image_counts"].get(name, 0) for name in classes]
    after_images = [after_summary["totals"]["class_image_counts"].get(name, 0) for name in classes]
    before_boxes = [before_summary["totals"]["class_box_counts"].get(name, 0) for name in classes]
    after_boxes = [after_summary["totals"]["class_box_counts"].get(name, 0) for name in classes]

    save_grouped_bar(
        classes,
        before_images,
        after_images,
        "Images per class before vs after preprocessing",
        "Images containing class",
        output / "01_class_images_before_after.png",
        target_band=(args.target_min, args.target_max),
    )
    save_grouped_bar(
        classes,
        before_boxes,
        after_boxes,
        "Bounding boxes per class before vs after preprocessing",
        "Boxes",
        output / "02_class_boxes_before_after.png",
    )
    save_split_ratio(before_summary, after_summary, output / "03_split_ratio_before_after.png")
    save_totals(before_summary, after_summary, output / "04_dataset_totals_before_after.png")
    balance_metrics = save_balance_scores(before_summary, after_summary, classes, output / "05_class_balance_metrics.png")
    save_per_split_class_heatmap(before_summary, classes, "Before preprocessing: class images by split", output / "06_before_class_split_heatmap.png")
    save_per_split_class_heatmap(after_summary, classes, "After preprocessing: class images by split", output / "07_after_class_split_heatmap.png")

    before_mean = before_summary["totals"]["objects_per_image_mean"]
    after_mean = after_summary["totals"]["objects_per_image_mean"]
    before_median = before_summary["totals"]["objects_per_image_median"]
    after_median = after_summary["totals"]["objects_per_image_median"]
    save_grouped_bar(
        ["mean objects/image", "median objects/image"],
        [before_mean, before_median],
        [after_mean, after_median],
        "Objects per image before vs after preprocessing",
        "Objects per image",
        output / "08_objects_per_image_before_after.png",
    )

    summary = {
        "before": str(args.before),
        "after": str(args.after),
        "output": str(output),
        "classes": classes,
        "totals_before": before_summary["totals"],
        "totals_after": after_summary["totals"],
        "balance_metrics": balance_metrics,
        "charts": sorted(path.name for path in output.glob("*.png")),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "charts": summary["charts"], "balance_metrics": balance_metrics}, indent=2))


if __name__ == "__main__":
    main()
