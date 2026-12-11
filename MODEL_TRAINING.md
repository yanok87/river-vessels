# Vessel detection prototype — model training and evaluation

## Goal

I wanted to test whether fine-tuning YOLO-World would help it recognise different types of vessels, especially tankers. In an early test, the pretrained model labelled a confirmed inland tanker as a ferry. I kept the original weights so I could compare both versions on the same images.

[Open the training and evaluation notebook in Google Colab](https://colab.research.google.com/drive/1TLK8KciUU-7p_wGVYgkWNBaVmcLbpSTG?usp=sharing)

## Models

| Version | Weights used in the local project |
| --- | --- |
| Pretrained YOLO-World | `weights/yolov8s-worldv2.pt` |
| YOLO-World fine-tuned on VESSA for one epoch | `weights/vessa_world_1epoch.pt` |

## Dataset

I used the **Vessel Encyclopedia for Sea by Software Analysis (VESSA)** dataset by P. Rangel et al. I downloaded the ready-to-use archive and used the images and bounding-box annotations from `first_schema`. I selected `labels_v1` because it keeps the detailed vessel classes used in this experiment.

[Dataset on Zenodo](https://doi.org/10.5281/zenodo.15459993) · [Authors’ GitHub repository](https://github.com/pablorangel82/ship-detector-classifier)

The experiment used the v1 release; the authors’ current repository references a newer release. The original archive checksum was not independently verified.

I selected four classes and mapped their original IDs to consecutive IDs for training.

| VESSA class | Original ID | Model label | Model ID | Valid training boxes |
| --- | ---: | --- | ---: | ---: |
| Passenger Ship | 2 | `passenger ship` | 0 | 5,035 |
| Ro-ro Passenger Ship | 3 | `ro-ro passenger ship` | 1 | 7,079 |
| Tug | 5 | `tugboat` | 2 | 11,739 |
| Tanker | 21 | `tanker ship` | 3 | 18,973 |

### Training data

I used all **125,443 training images**. Of these, 42,796 contained at least one selected class. The remaining 82,647 had no annotations for the four target classes. I kept them as background examples, including images showing other vessel types.

During preparation, I skipped 21 invalid annotation rows. Four belonged to target classes. Each affected image still had at least one valid target box, so I kept those images and their valid annotations.

### Validation data

I selected **300 images** from the VESSA validation split using seed 42 and saved their IDs in `vessa_val_300_seed42.txt`. The sample contained 103 target boxes across 103 images. The other 197 images had no target boxes. Both models were evaluated on this same sample.

I excluded one validation label file that had no matching image. I also checked that the training, validation, and test splits had no shared image IDs. The results below are from the 300-image validation sample.

## Training environment

| Setting | Value used in this run |
| --- | --- |
| Platform | Google Colab with GPU acceleration |
| GPU | NVIDIA Tesla T4, 14,913 MiB reported by PyTorch |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Ultralytics | 8.4.233 |
| Starting checkpoint | `yolov8s-worldv2.pt` |
| Epochs | 1 |
| Training fraction | 1.0 — all 125,443 training images |
| Image size | 640 |
| Batch size | 8 |
| Device | `device=0` |
| Data loader workers | 2 |
| Optimizer | `optimizer=auto` selected AdamW with a learning rate of 0.00125 |
| Mixed precision | `amp=True` |
| Reproducibility settings | `seed=42`, `deterministic=True` |
| Run name | `vessa_world_full_1epoch` |
| Runtime | 40 min 37 s for the training epoch, 44.8 min for the full run |

## How I ran the experiment in Colab

1. **Set up the runtime.** I selected a GPU runtime and checked the Python and PyTorch versions, CUDA availability, and GPU name. The run reported a Tesla T4.
2. **Mount Google Drive.** I mounted Drive at `/content/drive`. I kept the original VESSA archive in `MyDrive/river-vessel-yolo/datasets/` and the validation manifest in `MyDrive/river-vessel-yolo/vessa_val_300_seed42.txt`.
3. **Prepare the data on local disk.** I extracted the training images and labels to the Colab runtime, remapped the four classes, and prepared the fixed validation sample. The dataset configuration was `/content/vessa_full/data.yaml`. After a runtime reset, these local files need to be restored from Drive.
4. **Verify the paths and start training.** Ultralytics found 125,443 training images and 300 validation images with matching label files. I started from `yolov8s-worldv2.pt` and trained for one epoch using the settings above.
5. **Save and compare the weights.** The run saved `best.pt` and `last.pt` to Drive. I used `best.pt` for the comparison and copied it to my Mac as `weights/vessa_world_1epoch.pt`.

To reproduce the run in another Google account, place the dataset archive and validation manifest in your own Drive or update the paths in the notebook. Reuse the saved manifest to evaluate the same 300 images.

| File | Path used in Colab |
| --- | --- |
| Dataset configuration | `/content/vessa_full/data.yaml` |
| Validation manifest | `/content/drive/MyDrive/river-vessel-yolo/vessa_val_300_seed42.txt` |
| Trained checkpoint | `/content/drive/MyDrive/river-vessel-yolo/runs/vessa_world_full_1epoch/weights/best.pt` |

## Validation results

I compared both models on the same 300 validation images and four classes. AP50 is average precision for an individual class at IoU 0.50. mAP50 is the mean AP50 across classes. mAP50–95 averages mAP across IoU thresholds from 0.50 to 0.95 in steps of 0.05.

| Class | Validation boxes | Pretrained AP50 | Fine-tuned AP50 |
| --- | ---: | ---: | ---: |
| Passenger ship | 12 | 0.082 | 0.280 |
| Ro-ro passenger ship | 18 | 0.208 | 0.461 |
| Tugboat | 31 | 0.493 | 0.555 |
| Tanker ship | 42 | 0.099 | 0.713 |
| **Overall** | **103** | **0.220** | **0.502** |

Tankers showed the largest improvement. At the operating point reported by the validator, the fine-tuned model had **tanker recall of 0.905** and **precision of 0.319**. It found most of the labelled tankers, but many tanker predictions were false positives. The external video checks below show what that can look like in the demo.

### Additional validation metrics

| Metric | Pretrained | Fine-tuned |
| --- | ---: | ---: |
| Overall mAP50–95 | 0.153 | 0.366 |
| Overall recall | 0.712 | 0.608 |
| Tanker precision | 0.095 | 0.319 |
| Tanker recall | 0.429 | 0.905 |

Overall recall decreased despite improved AP50. These are validation results, not official test-set results.

## Checks on external images and videos

I ran these checks locally in PyCharm on my Mac using Python 3.11.15, Ultralytics 8.4.233, and OpenCV. For the recorded-video comparisons, I used `imgsz=640`, `conf=0.05`, and `device="cpu"`. The low threshold let me inspect weak predictions.

| Input | What I observed |
| --- | --- |
| Confirmed inland tanker, `test_data/tanker_ref.jpg` | The fine-tuned model returned no detections. Part of the hull extends beyond the image. |
| Suspected tanker, `test_data/tanker_test.mp4` | The fine-tuned model produced a tanker prediction in 65 of 414 frames (15.7%). The highest score was 0.157. When a box appeared, it stayed on the central vessel, although it sometimes included excess background. The vessel type is unverified. The 15.7% figure measures how often a prediction appeared in this clip. |
| Clear ferry, `test_data/ferry_clear.jpg` | With the same four classes, the pretrained model drew two overlapping boxes on the ferry. The fine-tuned model returned no detections. |
| Ferry and tugboat screenshot, `test_data/ferry_and_tug.webm` | Both models returned zero detections on the selected screenshot. Cropping the scene also produced no detections with the fine-tuned model. |
| DFDS ferry and tugboat, `test_data/dfds_ferry_and_tug.mp4` | At 5 seconds, both vessels were fully visible. The pretrained model drew one box around each vessel. It labelled the ferry `ro-ro passenger ship` (0.575) and the tugboat `passenger ship` (0.447). The exact ferry subtype is unverified. The fine-tuned model missed the tugboat and labelled the ferry `tanker ship` (0.199). At 13 seconds, its incorrect tanker score reached 0.336. |

The DFDS ferry received a higher tanker score (0.336) than any frame in the suspected-tanker clip (maximum 0.157). Raising the threshold enough to suppress that ferry prediction would also suppress every tanker prediction in the first clip. These two recordings show why a confidence score alone is insufficient to confirm a tanker sighting.

## Model choice for the demo

| Demo | Selected model | Reason |
| --- | --- | --- |
| Tanker demo | Fine-tuned YOLO-World | It achieved the highest tanker AP50 on the VESSA sample and produced visible detections in the recorded clip. The suggested message is `Possible tanker detected` so the user knows to review the frame. |
| Multiple vessels demo | Pretrained YOLO-World | On the reviewed 5-second frame, it located the ferry and tugboat separately. Its incorrect tugboat label also gives a concrete example of a classification error. |

I stopped after one epoch and kept both checkpoints. Each demo should display the model it uses. Live-camera alert accuracy remains unmeasured. Choosing a default model for live use would require independently labelled recordings from representative cameras, including scenes with ferries, tugboats, other traffic, and no tankers.

## Local CPU Inference Performance

Model: YOLO-World fine-tuned on VESSA (1 epoch)

- Weights: `weights/vessa_world_1epoch.pt`
- Device: CPU (MacBook Pro)
- Input size: 640
- Test image: `test_data/tanker_ref.jpg`

| Processing stage | Time |
|---|---:|
| Preprocessing | 1.06 ms |
| Inference | 70.85 ms |
| Postprocessing | 0.50 ms |
| Total | 72.42 ms |
| Theoretical throughput | 13.81 FPS |

The model successfully performs local CPU inference.

The benchmark is based on a single test image.
Actual video processing throughput has not yet
been measured. Video decoding, rendering and
backend communication overhead are not included.