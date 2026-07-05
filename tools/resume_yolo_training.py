from __future__ import annotations

from ultralytics import YOLO


def main() -> None:
    model = YOLO("runs/detect/proctor_plus_data2_960/weights/last.pt")
    model.train(resume=True, workers=0)


if __name__ == "__main__":
    main()
