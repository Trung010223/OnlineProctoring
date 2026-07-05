from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "runs" / "detect" / "proctor_plus_data2_960" / "weights" / "last.pt"
DEFAULT_DATA = ROOT / "Data_ready_train_plus_data2" / "data.yaml"


def configure_environment() -> None:
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume YOLO training with visible terminal logs.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Checkpoint path.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="YOLO data.yaml path.")
    parser.add_argument("--workers", type=int, default=0, help="Use 0 on Windows to avoid dataloader hangs.")
    parser.add_argument("--device", default="0", help="CUDA device id, or cpu.")
    parser.add_argument("--fresh-768", action="store_true", help="Start a faster 768px fine-tune run from last.pt.")
    return parser.parse_args()


def main() -> None:
    configure_environment()
    mp.freeze_support()

    args = parse_args()
    model_path = Path(args.model)
    data_path = Path(args.data)

    print("[1/5] Python runner started", flush=True)
    print(f"[2/5] Model: {model_path}", flush=True)
    print(f"[3/5] Data:  {data_path}", flush=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    print("[4/5] Importing Ultralytics...", flush=True)
    from ultralytics import YOLO

    print("[5/5] Starting training. Leave this terminal open.", flush=True)
    model = YOLO(str(model_path))

    if args.fresh_768:
        model.train(
            data=str(data_path),
            imgsz=768,
            epochs=30,
            batch=2,
            workers=args.workers,
            device=args.device,
            name="proctor_plus_data2_768_continue",
        )
    else:
        model.train(
            resume=True,
            workers=args.workers,
            device=args.device,
        )


if __name__ == "__main__":
    main()
