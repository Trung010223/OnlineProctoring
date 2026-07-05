from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRIC_COLUMNS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}

LOSS_COLUMNS = {
    "box": ("train/box_loss", "val/box_loss"),
    "cls": ("train/cls_loss", "val/cls_loss"),
    "dfl": ("train/dfl_loss", "val/dfl_loss"),
}

YOLO_ARTIFACTS = {
    "confusion_matrix.png": "07_confusion_matrix.png",
    "confusion_matrix_normalized.png": "08_confusion_matrix_normalized.png",
    "BoxPR_curve.png": "09_pr_curve.png",
    "BoxF1_curve.png": "10_f1_curve.png",
    "BoxP_curve.png": "11_precision_curve.png",
    "BoxR_curve.png": "12_recall_curve.png",
    "results.png": "13_yolo_results_overview.png",
    "labels.jpg": "14_labels_overview.jpg",
    "val_batch0_pred.jpg": "15_val_batch0_predictions.jpg",
    "val_batch1_pred.jpg": "16_val_batch1_predictions.jpg",
    "val_batch2_pred.jpg": "17_val_batch2_predictions.jpg",
}


def read_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [column.strip() for column in df.columns]
    for column in df.columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def save_line_chart(
    df: pd.DataFrame,
    columns: list[str],
    labels: list[str],
    title: str,
    ylabel: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    epochs = df["epoch"]
    for column, label in zip(columns, labels):
        if column in df:
            ax.plot(epochs, df[column], linewidth=2, label=label)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_losses(df: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True)
    epochs = df["epoch"]
    for ax, (loss_name, (train_col, val_col)) in zip(axes, LOSS_COLUMNS.items()):
        if train_col in df:
            ax.plot(epochs, df[train_col], label="train", linewidth=2)
        if val_col in df:
            ax.plot(epochs, df[val_col], label="val", linewidth=2)
        ax.set_title(f"{loss_name.upper()} loss")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylabel("Loss")
    fig.suptitle("Training and validation losses")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_loss_gap(df: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    epochs = df["epoch"]
    for loss_name, (train_col, val_col) in LOSS_COLUMNS.items():
        if train_col in df and val_col in df:
            ax.plot(epochs, df[val_col] - df[train_col], linewidth=2, label=f"{loss_name} val-train")
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_title("Validation minus training loss gap")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss gap")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_metric_bars(df: pd.DataFrame, output: Path) -> dict:
    final_row = df.iloc[-1]
    final_values = {name: float(final_row[column]) for name, column in METRIC_COLUMNS.items() if column in df}
    best_values = {}
    best_epochs = {}
    for name, column in METRIC_COLUMNS.items():
        if column not in df:
            continue
        idx = df[column].idxmax()
        best_values[name] = float(df.loc[idx, column])
        best_epochs[name] = int(df.loc[idx, "epoch"])

    labels = list(final_values)
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.36
    ax.bar([value - width / 2 for value in x], [final_values[label] for label in labels], width=width, label="final")
    ax.bar([value + width / 2 for value in x], [best_values[label] for label in labels], width=width, label="best")
    ax.set_title("Final vs best validation metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for idx, label in enumerate(labels):
        ax.text(idx - width / 2, final_values[label] + 0.015, f"{final_values[label]:.3f}", ha="center", fontsize=9)
        ax.text(idx + width / 2, best_values[label] + 0.015, f"{best_values[label]:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)

    return {
        "final_metrics": final_values,
        "best_metrics": best_values,
        "best_metric_epochs": best_epochs,
    }


def copy_yolo_artifacts(run_dir: Path, output: Path) -> list[str]:
    copied = []
    for source_name, target_name in YOLO_ARTIFACTS.items():
        source = run_dir / source_name
        if source.exists():
            shutil.copy2(source, output / target_name)
            copied.append(target_name)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate final training evaluation charts from a YOLO run.")
    parser.add_argument("--run", default="runs/detect/proctor_plus_data2_960", help="YOLO run directory.")
    parser.add_argument("--output", default="reports/proctor_plus_data2_960_training_eval", help="Output directory.")
    args = parser.parse_args()

    run_dir = Path(args.run)
    output = Path(args.output)
    results_path = run_dir / "results.csv"
    if not results_path.exists():
        raise SystemExit(f"results.csv not found: {results_path}")

    output.mkdir(parents=True, exist_ok=True)
    df = read_results(results_path)

    save_losses(df, output / "01_train_val_losses.png")
    save_line_chart(
        df,
        [METRIC_COLUMNS["precision"], METRIC_COLUMNS["recall"]],
        ["precision", "recall"],
        "Precision and recall by epoch",
        "Score",
        output / "02_precision_recall.png",
    )
    save_line_chart(
        df,
        [METRIC_COLUMNS["mAP50"], METRIC_COLUMNS["mAP50-95"]],
        ["mAP50", "mAP50-95"],
        "mAP by epoch",
        "Score",
        output / "03_map_metrics.png",
    )
    save_line_chart(
        df,
        ["lr/pg0", "lr/pg1", "lr/pg2"],
        ["lr/pg0", "lr/pg1", "lr/pg2"],
        "Learning rate schedule",
        "Learning rate",
        output / "04_learning_rate.png",
    )
    save_loss_gap(df, output / "05_loss_gap_overfit_check.png")
    metric_summary = save_metric_bars(df, output / "06_final_vs_best_metrics.png")
    copied = copy_yolo_artifacts(run_dir, output)

    final_row = df.iloc[-1]
    summary = {
        "run": str(run_dir),
        "epochs": int(final_row["epoch"]),
        "weights": {
            "best": str(run_dir / "weights" / "best.pt"),
            "last": str(run_dir / "weights" / "last.pt"),
        },
        **metric_summary,
        "final_losses": {
            column: float(final_row[column])
            for columns in LOSS_COLUMNS.values()
            for column in columns
            if column in df
        },
        "charts": sorted(path.name for path in output.glob("*.png")) + sorted(path.name for path in output.glob("*.jpg")),
        "copied_yolo_artifacts": copied,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({"output": str(output), "charts": summary["charts"], "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
