# Vessel Detection — User Guide

The Live camera tab provides a video preview. Two recorded-video demos display precomputed model predictions. No GPU or Google Colab session is needed for playback.

## Open the application

From the project root, activate the existing virtual environment and start the local server:

```bash
source .venv/bin/activate
python -m uvicorn scripts.server:app --host 127.0.0.1 --port 8000
```

For first-time setup, see [README.md](README.md). Open http://127.0.0.1:8000/index.html in Chrome. Keep the terminal open; press Ctrl+C to stop the server.

## Live camera — share a camera tab

1. Paste the camera webpage URL into **Camera URL**.
2. Click **Open camera** and start the video in the new tab.
3. Return to the application and click **Share video tab**.
4. Select the video tab in the browser sharing dialog and confirm.
5. Click **Stop sharing** when finished.

This tab is preview-only. Live model inference and live alerts are not implemented.

## Tanker demo — try the alert

1. Open **Tanker demo** and click **Play demo with sound**.
2. At the first prerecorded tanker prediction, two short tones sound and **Possible tanker detected** appears.
3. Inspect the box. The message remains visible even if the box disappears.

The alert sounds once per playback. Click **Play demo with sound** again to restart. The actual vessel type is unverified.

## Multiple vessels demo

Open **Multiple vessels demo**, click **Play demo**, and pause at approximately five seconds. The DFDS ferry is on the left and the red tugboat on the right. The tugboat is incorrectly labelled `passenger ship`. Review both box position and class label.

## How the demos work

The tanker demo uses the fine-tuned YOLO-World model's precomputed predictions; the multiple-vessel demo uses pretrained YOLO-World predictions. The browser synchronizes saved predictions with the recorded videos. No inference occurs during playback.

## Intended use

The demos illustrate recorded-video model evaluation and classification errors. Notifications are not verified vessel classifications. See [MODEL_TRAINING.md](MODEL_TRAINING.md) for experimental results.
