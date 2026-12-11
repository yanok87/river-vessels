from pathlib import Path

from ultralytics import YOLOWorld

project_dir = Path(__file__).resolve().parents[1]
image_path = project_dir / "test_data" / "tanker_ref.jpg"
output_dir = project_dir / "results" / "tanker_ref_comparison"
output_dir.mkdir(parents=True, exist_ok=True)

class_names = ["passenger ship", "ro-ro passenger ship", "tugboat", "tanker ship"]

checkpoints = {
    "before_training": project_dir / "weights" / "yolov8s-worldv2.pt",
    "after_one_epoch": project_dir / "weights" / "vessa_world_1epoch.pt",
}

for path in [image_path, *checkpoints.values()]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

for run_name, weights_path in checkpoints.items():
    model = YOLOWorld(str(weights_path))

    if run_name == "before_training":
        model.set_classes(class_names)

    # The fine-tuned checkpoint should already contain the training classes.
    actual_names = [model.names[i] for i in range(len(model.names))]
    if actual_names != class_names:
        raise ValueError(f"Unexpected classes in {run_name}: {actual_names}")

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=0.05,
        device="cpu",
        verbose=False,
    )[0]

    output_path = output_dir / f"{run_name}.jpg"
    result.save(filename=str(output_path))

    print(f"\n{run_name}: {len(result.boxes)} detections")
    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        print(f"  {label}: {box.conf.item():.3f}")
    print(f"Saved: {output_path}")