"""Detect fire and smoke in an image and save an annotated copy."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "best.pt"
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="YOLO weights file (default: models/best.pt)")
    parser.add_argument("--output", type=Path,
                        help="output image (default: runs/detect/<input>_annotated.<ext>)")
    parser.add_argument("--conf", type=float, default=0.40,
                        help="minimum detection confidence (0-1; default: 0.40)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="inference image size (default: 640)")
    parser.add_argument("--device", help="inference device, such as cpu or 0")
    args = parser.parse_args()

    image_path = args.image.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    output_path = args.output or (PROJECT_DIR / "runs" / "detect" /
                                  f"{image_path.stem}_annotated{image_path.suffix or '.jpg'}")
    output_path = output_path.expanduser().resolve()
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise SystemExit(f"Model weights not found: {model_path}")
    if not 0 <= args.conf <= 1 or args.imgsz < 1:
        raise SystemExit("--conf must be between 0 and 1 and --imgsz must be positive")
    if output_path == image_path:
        raise SystemExit("Output path must differ from the input image")

    model = YOLO(str(model_path))
    predict_args = {"source": str(image_path), "conf": args.conf,
                    "imgsz": args.imgsz, "verbose": False}
    if args.device is not None:
        predict_args["device"] = args.device
    result = model.predict(**predict_args)[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not result.save(str(output_path)):
        raise SystemExit(f"Could not save annotated image: {output_path}")
    print(f"Detections: {len(result.boxes)}")
    print(f"Saved: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
