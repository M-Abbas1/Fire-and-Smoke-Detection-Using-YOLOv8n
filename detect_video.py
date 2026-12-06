"""Run fire and smoke detection on a video and save an annotated copy."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "best.pt"
DEFAULT_VIDEO = PROJECT_DIR / "input" / "304943_medium.mp4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", type=Path, default=DEFAULT_VIDEO,
                        help="input video (default: bundled sample)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="YOLO weights file (default: models/best.pt)")
    parser.add_argument("--output", type=Path,
                        help="output video (default: runs/detect/<input>_annotated.mp4)")
    parser.add_argument("--conf", type=float, default=0.15,
                        help="minimum detection confidence (0-1; default: 0.15)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="inference image size (default: 1280)")
    parser.add_argument("--device", help="inference device, such as cpu, 0, or 0,1")
    parser.add_argument("--show", action="store_true", help="show a preview while processing")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = args.video.expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    output_path = args.output or (PROJECT_DIR / "runs" / "detect" /
                                  f"{video_path.stem}_annotated.mp4")
    output_path = output_path.expanduser().resolve()

    if not video_path.is_file():
        raise SystemExit(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise SystemExit(f"Model weights not found: {model_path}")
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")
    if args.imgsz < 1:
        raise SystemExit("--imgsz must be a positive integer")
    if output_path == video_path:
        raise SystemExit("Output path must differ from the input video")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        model = YOLO(str(model_path))
        print(f"Input: {video_path}")
        print(f"Model: {model_path} | classes: {model.names}")
        print(f"Inference settings: confidence={args.conf}, image size={args.imgsz}")
        print(f"Output: {output_path}")
        print(f"Frames: {frame_count or 'unknown'} | FPS: {fps:.2f}")

        processed = 0
        detected_frames = 0
        detection_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            prediction_args = {"source": frame, "conf": args.conf,
                               "imgsz": args.imgsz, "verbose": False}
            if args.device is not None:
                prediction_args["device"] = args.device
            result = model.predict(**prediction_args)[0]
            annotated = result.plot()
            frame_detections = len(result.boxes)
            if frame_detections:
                detected_frames += 1
                detection_count += frame_detections

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise SystemExit(f"Could not create output video: {output_path}")

            writer.write(annotated)
            processed += 1
            if args.show:
                cv2.imshow("Fire and Smoke Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if processed % 100 == 0:
                print(f"Processed {processed}/{frame_count or '?'} frames")

        if processed == 0:
            raise SystemExit(f"No readable frames found in: {video_path}")
        print(
            f"Done. Processed {processed} frames; found {detection_count} detections "
            f"in {detected_frames} frames; saved {output_path}"
        )
        if detection_count == 0:
            print(
                "No objects passed the confidence threshold. You can review low-confidence "
                "proposals with --conf 0.01, but these may be false positives. For reliable "
                "results, fine-tune and validate with labeled frames from similar videos."
            )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
