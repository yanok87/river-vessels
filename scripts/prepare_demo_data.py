import json
from pathlib import Path

import cv2
from ultralytics import YOLOWorld


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "demo_data"
CLASS_NAMES = [
    "passenger ship",
    "ro-ro passenger ship",
    "tugboat",
    "tanker ship",
]


def prepare_demo(video_name, weights_name, model_label, use_pretrained_classes):
    video_path = ROOT / "test_data" / video_name
    weights_path = ROOT / weights_name

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model = YOLOWorld(str(weights_path))
    if use_pretrained_classes:
        model.set_classes(CLASS_NAMES)

    video = cv2.VideoCapture(str(video_path))
    frames = []
    tanker_frame_count = 0

    try:
        if not video.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = video.get(cv2.CAP_PROP_FPS)
        if not fps > 0:
            raise RuntimeError(f"Could not read frame rate: {video_path}")

        while True:
            ok, frame = video.read()
            if not ok:
                break

            result = model.predict(
                source=frame,
                imgsz=640,
                conf=0.05,
                device="cpu",
                verbose=False,
            )[0]

            detections = []
            for box in result.boxes:
                label = result.names[int(box.cls.item())]
                detections.append({
                    "label": label,
                    "score": round(box.conf.item(), 4),
                    "xyxy_normalized": [
                        round(value, 6) for value in box.xyxyn[0].tolist()
                    ],
                })

            if any(item["label"] == "tanker ship" for item in detections):
                tanker_frame_count += 1

            frames.append(detections)
            if len(frames) % 100 == 0:
                print(f"  Processed {len(frames)} frames", flush=True)
    finally:
        video.release()

    if not frames:
        raise RuntimeError(f"No frames decoded: {video_path}")

    # For these fixed-frame-rate demo clips, frame N starts at N / fps seconds.
    payload = {
        "video": video_name,
        "model": model_label,
        "fps": fps,
        "frame_count": len(frames),
        "confidence_threshold": 0.05,
        "frames": frames,
    }

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / f"{video_path.stem}.json"
    temporary_path = output_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(payload), encoding="utf-8")
    temporary_path.replace(output_path)

    print(f"  Frames decoded: {len(frames)}")
    print(f"  Frames labelled tanker ship: {tanker_frame_count}")
    print(f"  Saved: {output_path.relative_to(ROOT)}")


if __name__ == "__main__":
    print("Preparing tanker demo...", flush=True)
    prepare_demo(
        video_name="tanker_test.mp4",
        weights_name="weights/vessa_world_1epoch.pt",
        model_label="YOLO-World fine-tuned on VESSA (1 epoch)",
        use_pretrained_classes=False,
    )

    print("\nPreparing multiple vessels demo...", flush=True)
    prepare_demo(
        video_name="dfds_ferry_and_tug.mp4",
        weights_name="weights/yolov8s-worldv2.pt",
        model_label="Pretrained YOLO-World",
        use_pretrained_classes=True,
    )