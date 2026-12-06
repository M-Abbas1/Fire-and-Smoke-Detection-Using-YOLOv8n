"""Train a YOLO detector using a dataset YAML file."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="dataset YAML (with train/val and class names)")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="starting weights or model config (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=50, help="training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="batch size (default: 16)")
    parser.add_argument("--device", help="training device, such as cpu or 0")
    parser.add_argument("--project", type=Path, default=PROJECT_DIR / "runs" / "detect",
                        help="directory for training outputs")
    parser.add_argument("--name", default="train", help="run name (default: train)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    if not data_path.is_file():
        raise SystemExit(f"Dataset YAML not found: {data_path}")
    if args.epochs < 1 or args.imgsz < 1 or args.batch < 1:
        raise SystemExit("--epochs, --imgsz, and --batch must be positive integers")

    model = YOLO(args.model)
    train_args = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(args.project.expanduser().resolve()),
        "name": args.name,
    }
    if args.device is not None:
        train_args["device"] = args.device
    model.train(**train_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
