"""Run real-time fire and smoke detection from a webcam."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="YOLO weights file (default: models/best.pt)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.40,
                        help="minimum detection confidence (0-1; default: 0.40)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="inference image size (default: 640)")
    parser.add_argument("--device", help="inference device, such as cpu or 0")
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise SystemExit(f"Model weights not found: {model_path}")
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")
    if args.imgsz < 1 or args.width < 1 or args.height < 1:
        raise SystemExit("--imgsz, --width, and --height must be positive integers")

    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    print("Fire and smoke detection is running. Press q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped providing frames.")
                break

            prediction_args = {"source": frame, "conf": args.conf,
                               "imgsz": args.imgsz, "verbose": False}
            if args.device is not None:
                prediction_args["device"] = args.device
            annotated = model.predict(**prediction_args)[0].plot()
            cv2.imshow("Fire and Smoke Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
