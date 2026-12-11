from pathlib import Path

import cv2
from ultralytics import YOLOWorld


project_dir = Path(__file__).resolve().parents[1]
video_path = project_dir / "test_data" / "tanker_test.mp4"
weights_path = project_dir / "weights" / "vessa_world_1epoch.pt"
output_dir = project_dir / "results" / "full_clip_check"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "tanker_test_annotated.mp4"

model = YOLOWorld(str(weights_path))
capture = cv2.VideoCapture(str(video_path))
writer = None

frame_count = 0
frames_with_detections = 0
frames_with_tanker = 0
best_score = -1.0
best_frame = None
best_frame_number = None

try:
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps > 0:
        raise RuntimeError("Could not read the source frame rate.")

    while True:
        success, frame = capture.read()
        if not success:
            break

        frame_count += 1

        if writer is None:
            height, width = frame.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create video: {output_path}")

        result = model.predict(
            source=frame,
            imgsz=640,
            conf=0.05,
            device="cpu",
            verbose=False,
        )[0]

        boxes = result.boxes
        annotated = result.plot()

        if len(boxes):
            frames_with_detections += 1
        else:
            cv2.putText(
                annotated, "No detections", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                cv2.LINE_AA,
            )

        tanker_scores = [
            box.conf.item()
            for box in boxes
            if result.names[int(box.cls.item())] == "tanker ship"
        ]
        if tanker_scores:
            frames_with_tanker += 1
            frame_score = max(tanker_scores)
            if frame_score > best_score:
                best_score = frame_score
                best_frame = annotated.copy()
                best_frame_number = frame_count

        writer.write(annotated)

finally:
    capture.release()
    if writer is not None:
        writer.release()

if frame_count == 0:
    raise RuntimeError("No frames were decoded.")

print(f"Frames decoded: {frame_count}")
print(f"Frames with any detection: {frames_with_detections}")
print(f"Frames labelled tanker ship: {frames_with_tanker}")
print(f"Annotated video: {output_path}")

if best_frame is not None:
    best_path = output_dir / f"best_frame_{best_frame_number}.jpg"
    if not cv2.imwrite(str(best_path), best_frame):
        raise RuntimeError(f"Could not save image: {best_path}")
    print(f"Highest tanker score: {best_score:.3f}")
    print(f"Best frame: {best_path}")