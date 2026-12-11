# Vessel Detection Prototype

## Project Overview

An experimental computer vision prototype exploring YOLO-World vessel classification on recorded footage and the VESSA dataset.

## Project Data and Resources

Additional project data and resources are available in the
following Google Drive folder:

[Download Project Data and Resources](https://drive.google.com/drive/folders/1sK2YnAjVq7xINMOlvwKGA0iAkXJ1rjSU?usp=sharing)

## Application Features

- **Live Camera:** browser tab sharing and video preview only.
- **Tanker Demo:** prerecorded predictions from the fine-tuned model, with bounding boxes, class labels, confidence scores and a visual and acoustic notification.
- **Multiple Vessels Demo:** prerecorded predictions from the pretrained model, illustrating localization and classification errors.

The browser displays precomputed JSON predictions synchronized with video playback. No model inference is performed during playback.

## Technology Stack

Python, PyTorch, Ultralytics YOLO-World, OpenCV, FastAPI, Uvicorn, HTML, CSS, JavaScript and Google Colab.

## Running the Application

From the project root, activate the existing virtual environment or create one if needed:

```bash
python3 -m venv .venv  # Only if it does not exist
source .venv/bin/activate
python -m pip install fastapi uvicorn
python -m uvicorn scripts.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/index.html in Chrome. Keep the terminal open. Press Ctrl+C to stop the server. Demo playback does not require a GPU, model installation or Google Colab. The recorded videos and JSON files must be present.

## Project Structure

| Path | Purpose |
| --- | --- |
| `index.html` | Browser interface |
| `scripts/server.py` | Local web server |
| `scripts/check_model.py` | Model comparison |
| `scripts/check_video.py` | Recorded-video experiment |
| `scripts/prepare_demo_data.py` | Precomputed demo data generation |
| `weights/` | Model checkpoints |
| `test_data/` | Test media |
| `demo_data/` | Precomputed predictions |
| `results/` | Experimental visualizations |

## Model Training and Evaluation

The original pretrained YOLO-World and a checkpoint fine-tuned on VESSA for one epoch were compared. Validation performance improved, but external media experiments revealed missed detections and classification errors. See [MODEL_TRAINING.md](MODEL_TRAINING.md) for the documented results.

## Implementation Status and Limitations

| Component | Status |
| --- | --- |
| Browser interface and local server | Implemented |
| Browser tab sharing and live preview | Implemented |
| Recorded-video demonstrations | Implemented |
| Visual and acoustic demo notification | Implemented |
| Model training and evaluation | Completed for the documented experiment |
| Real-time inference on external streams | Not implemented |
| Live detection visualization and alerts | Not implemented |
| End-to-end live inference validation | Not performed |

Implementation assistance for automated detection on external live video streams was restricted due to AI-assisted development safety considerations. This is not a demonstrated technical limitation of the software stack.

The prototype is not a production-ready monitoring system. Predictions and notifications are not independently verified vessel classifications.

## Additional Documentation

- [English User Guide](USER_GUIDE_EN.md) — application instructions.
- [Ukrainian User Guide](USER_GUIDE_UKR.md) — Ukrainian application instructions.
- [Model Training and Evaluation](MODEL_TRAINING.md) — dataset, training configuration, metrics and experimental results.
- [Project Log and Media Sources](PROJECT_LOG.md) — development history, unsuccessful experiments, technical decisions and media references.
