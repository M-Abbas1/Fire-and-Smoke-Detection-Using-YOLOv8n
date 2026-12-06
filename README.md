# Fire and Smoke Detection Using YOLOv8n

Real-time fire and smoke detection using Ultralytics YOLOv8n. The project detects fire and smoke in images and videos with a lightweight object detection model. It also supports webcam inference.

## Features

- Real-time fire and smoke detection
- Image, video, and webcam inference
- Lightweight YOLOv8n architecture
- Bounding-box visualization
- Adjustable confidence threshold, image size, and inference device

## Project Demo

Example predictions from the saved validation run:

![Fire and smoke detection using YOLOv8n](runs/detect/train-2/val_batch0_pred.jpg)

## Technologies Used

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV

## Installation

Clone the repository and install its Python dependencies:

```bash
git clone https://github.com/M-Abbas1/Fire-and-Smoke-Detection-Using-YOLOv8n.git
cd Fire-and-Smoke-Detection-Using-YOLOv8n
python -m venv .venv
```

Activate the virtual environment, then run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use Python 3.10 or 3.11. Ultralytics uses CUDA when a compatible PyTorch/CUDA installation is available; otherwise, inference runs on the CPU. Install the PyTorch build appropriate for your system if you need CUDA support.

## Usage

The bundled sample video is `input/304943_medium.mp4`.

Run video inference with the bundled sample and save an annotated video under `runs/detect/`:

```bash
python detect_video.py
```

Choose a different video, output path, confidence threshold, or device:

```bash
python detect_video.py input/my_video.mp4 --output runs/detect/my_video_annotated.mp4 --conf 0.15 --imgsz 1280 --device cpu
```

Show a live preview while processing by adding `--show`. Press **q** to stop the preview.

Run image inference by providing an image path:

```bash
python detect_image.py path/to/photo.jpg
python detect_image.py path/to/photo.jpg --output runs/detect/photo_annotated.jpg
```

Run webcam inference and press **q** to quit:

```bash
python detect_webcam.py
```

Use `--camera 1` to select another camera, or set a requested resolution with `--width 1280 --height 720`.

## Model

The included `models/best.pt` checkpoint is a fine-tuned Ultralytics YOLOv8n object detector, initialized from the pretrained `yolov8n.pt` model. It detects two classes: `fire` and `smoke`. The checkpoint has 3,132,950 parameters, 73 fused layers, and 8.6 GFLOPs, as reported by the saved validation run.

The training notebook downloads version 1 of the Fire-Smoke dataset from the Roboflow project [latifa-sassi-zqgnz/fire-smoke-mx4z8](https://universe.roboflow.com/latifa-sassi-zqgnz/fire-smoke-mx4z8/dataset/1) in YOLOv8 format. The dataset is not included in this repository. Running the notebook requires a valid Roboflow API key configured in Kaggle Secrets as `ROBOFLOW_API_KEY`.

The saved training run used 3 epochs, 640-pixel images, batch size 16, pretrained weights, and automatic optimizer selection on a Tesla T4 GPU. To train or fine-tune with your own YOLO detection dataset, use `train.py` with a dataset YAML file:

```bash
python train.py /path/to/data.yaml --epochs 50 --imgsz 640 --batch 16
```

To fine-tune from the included checkpoint, add `--model models/best.pt`. Training outputs are written under `runs/detect/train/` by default.

## Results

The saved run reported the following validation results:

| Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
| ---: | ---: | ---: | ---: |
| 0.973 | 0.972 | 0.991 | 0.944 |

These are metrics from the recorded validation set and do not guarantee performance on other cameras or environments. The repository includes the run's prediction example, training curves, and normalized confusion matrix:

| Training curves | Normalized confusion matrix |
| --- | --- |
| ![YOLO training and validation metrics](runs/detect/train-2/results.png) | ![Normalized confusion matrix](runs/detect/train-2/confusion_matrix_normalized.png) |

## License

See the [LICENSE](LICENSE) file.
