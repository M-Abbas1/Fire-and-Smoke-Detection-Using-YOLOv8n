# Fire and Smoke Detection

This project runs a trained Ultralytics YOLO detector on images, videos, or a webcam. The weights in `models/best.pt` are included. Sample media is in `input/`.

## Setup

Use Python 3.10 or 3.11 in a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ultralytics uses CUDA when a compatible PyTorch/CUDA installation is available; otherwise inference runs on the CPU. Use the PyTorch installation selector if you need a particular CUDA build.

## Detect in a video

The bundled sample is used when no input path is given:

```powershell
python detect_video.py
```

Choose another video and output path, or show a live preview:

```powershell
python detect_video.py input\my_video.mp4 --output runs\detect\my_video_annotated.mp4 --show
```

Video inference defaults to `--conf 0.15` and `--imgsz 1280` to improve detection of small or distant fire and smoke in high-resolution footage. Adjust `--conf`, `--imgsz`, or `--device cpu` (or a GPU index such as `0`) as needed. Press **q** to stop a preview. The script reports how many detections it found; the annotated video is saved under `runs/detect/` by default.

## Detect in an image

```powershell
python detect_image.py path\to\photo.jpg
python detect_image.py path\to\photo.jpg --output runs\detect\photo_annotated.jpg
```

Pass an image path; the annotated image is saved in `runs/detect/` unless an output path is supplied. No sample image is bundled.

## Detect with a webcam

```powershell
python detect_webcam.py
```

Select a different camera with `--camera 1`, or set the requested camera resolution with `--width 1280 --height 720`. Press **q** to quit.

## Visual results

Example predictions on a validation batch from the saved `train-2` run:

![Fire and smoke predictions on validation batch 0](runs/detect/train-2/val_batch0_pred.jpg)

The training run also saved its learning curves and normalized confusion matrix:

| Training curves | Normalized confusion matrix |
| --- | --- |
| ![YOLO training and validation metrics across epochs](runs/detect/train-2/results.png) | ![Normalized confusion matrix for fire and smoke detection](runs/detect/train-2/confusion_matrix_normalized.png) |

## Model and dataset

### Model

- **Architecture:** Ultralytics YOLOv8n object detector, initialized from the pretrained `yolov8n.pt` weights.
- **Project checkpoint:** `models/best.pt` (the best checkpoint from the saved `train-2` run).
- **Training configuration:** 3 epochs, 640-pixel image size, batch size 16, pretrained weights, and automatic optimizer selection. The Kaggle notebook trained on a Tesla T4 GPU.
- **Model size:** 3,132,950 parameters, 73 fused layers, and 8.6 GFLOPs, as reported by the validation run.
- **Classes:** `fire` and `smoke`.

### Dataset

The notebook downloads **Fire-Smoke**, version 1, from the Roboflow project `latifa-sassi-zqgnz/fire-smoke-mx4z8` in YOLOv8 format. The training run reports:

| Split | Images | Background images | Labeled instances |
| --- | ---: | ---: | ---: |
| Train | 6,193 | 170 | Not reported in the saved run output |
| Validation | 1,680 | 12 | 4,147 |

Validation instances comprise 3,002 fire boxes and 1,145 smoke boxes. The dataset itself is not included in this repository; the notebook downloads it from Roboflow when run with a valid API key.

## Train or fine-tune

Training requires an object detection dataset and a YAML file that describes its train/validation image paths and class names. The training dataset used to produce the supplied weights is not included. Example:

```yaml
path: C:/datasets/fire-smoke
train: images/train
val: images/val
names:
  0: fire
  1: smoke
```

Labels must use YOLO detection format and be stored in corresponding `labels/train` and `labels/val` directories. Train from the small pretrained YOLOv8 model:

```powershell
python train.py C:\datasets\fire-smoke\data.yaml --epochs 50 --imgsz 640 --batch 16
```

To fine-tune the included weights instead, pass `--model models/best.pt`. Training outputs (including `weights/best.pt`) are written under `runs/detect/train/` by default. A pretrained `yolov8n.pt` starting model may be downloaded by Ultralytics on the first training run.

## Included files

- `models/best.pt`: trained detector weights.
- `detect_video.py`: annotate a video and save the result.
- `detect_image.py`: annotate a still image and save the result.
- `detect_webcam.py`: real-time webcam inference.
- `train.py`: train or fine-tune using a YOLO dataset YAML.
- `input/`: bundled sample video.
- `runs/detect/train-2/`: saved training metrics and visualizations. Its recorded final validation metrics report precision 0.973, recall 0.972, mAP50 0.991, and mAP50-95 0.944. These are the run's reported metrics and do not guarantee performance on other cameras or environments.
