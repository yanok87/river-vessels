# Vessel detection prototype — project log

I tested whether YOLO-World could locate vessels and identify their type in recorded footage. The original model recognised a clearly visible ferry, but labelled a confirmed tanker as a ferry. I then fine-tuned the same model on VESSA. After one epoch, tanker AP50 increased from 0.099 to 0.713 on a fixed validation sample of 300 images. Video alert performance still needs to be tested.

## 1. Local setup

- Environment: Python 3.11.15, Ultralytics 8.4.233 and OpenCV in PyCharm.
- Starting checkpoint: `weights/yolov8s-worldv2.pt`.
- Initial class names: `tanker ship`, `tugboat`, `ferry`.
- Separate diagnostic: I also tested the general class `boat` to see whether the model could locate a vessel when it struggled to identify its type.

[YOLO-World documentation](https://docs.ultralytics.com/models/yolo-world/)

## 2. Test photos and videos

| ID | Source and credit | How I used it |
| --- | --- | --- |
| F1 | [Mohács ferry crossing the Danube](https://commons.wikimedia.org/wiki/File:Mohacs_-_ferryboat_crossing_the_Danube.ogv), Ex13, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | Saved one frame as `test_data/ferry_test.png`. The ferry is small and blurry in this frame. |
| F2 | [Waldshut–Full ferry](https://commons.wikimedia.org/wiki/File:F%C3%A4hre_Waldshut-Full.jpg), EBB, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Used the photograph as `test_data/ferry_clear.jpg` to test a clearly visible ferry. Saved a copy with the predicted boxes. |
| T1 | [Kmarin Rigour tanker video](https://commons.wikimedia.org/wiki/File:Schiffstransit_%28Kmarin_Rigour%29.webm), Rhetos | Checked video decoding. The first frame was a title card, and the close-up footage showed only part of the vessel. |
| T2 | [Pexels video 28496106](https://www.pexels.com/video/a-large-ship-is-in-the-water-near-a-mountain-28496106/) | Saved the first frame as `test_data/tanker_preview.jpg`. The full central vessel is visible from the side. Its type and the creator credit remain unverified. |
| T3 | [EILTANK 24 on the Rhine](https://commons.wikimedia.org/wiki/File:TMS_EILTANK_24_%2851007098965%29.jpg), Wikimedia Commons | Used as `test_data/tanker_ref.jpg`. The source identifies the vessel as a tanker. Part of its hull extends beyond the right edge of the image. |

## 3. Initial tests — 10 December 2026

I used the original YOLO-World weights for all predictions in this section.

| Input | Class names | Confidence threshold | Result |
| --- | --- | ---: | --- |
| F1 — blurry ferry | Three initial classes | 0.20 and 0.05 | No boxes at either threshold. |
| F1 — same frame | `boat` | 0.20 | No boxes. |
| F1 — same frame | `boat` | 0.05 | One box correctly located the vessel, with a score of 0.18. |
| F2 — clear ferry | Three initial classes | 0.05 | The model correctly labelled the main vessel `ferry` with a score of 0.98. Two additional boxes on the opposite bank scored 0.16 and 0.06 and appeared to be false detections. |
| T1 and T2 — video previews | OpenCV only | — | The script decoded and saved the first frame of each video. This step checked video input only. |
| T2 — first frame | Three initial classes | 0.05 | Two boxes matched visible vessels. The central vessel was labelled `ferry` (0.90), as was a smaller vessel on the left (0.19). Neither vessel had an independently confirmed reference class. |
| T3 — confirmed tanker | Three initial classes | 0.05 | The model returned five boxes, all labelled `ferry`. The strongest prediction (0.95) covered the stern and superstructure. Four smaller predictions (0.06–0.11) covered parts of the same vessel. |

T3 gave me a confirmed classification error. Raising the confidence threshold to 0.20 would remove the four weaker boxes but keep the incorrect `ferry` prediction. I decided to test whether training on labelled vessel images would improve classification.

## 4. Training dataset — VESSA v1

I downloaded **Vessel Encyclopedia for Sea by Software Analysis (VESSA), version 1**, by P. Rangel and colleagues. The 30.01 GB archive was published on Zenodo on 18 May 2025. It contains vessel photographs and bounding-box annotations in YOLO format.

[Dataset and download on Zenodo](https://zenodo.org/records/15459993) · [DOI: 10.5281/zenodo.15459993](https://doi.org/10.5281/zenodo.15459993)

I used `first_schema/images_v1` and `labels_v1` within the dataset splits. In the samples I inspected, `labels_v1` and `labels_v2` had identical box coordinates, but `labels_v2` grouped some vessel types under the same ID. I checked the authors’ class definitions from the date of the v1 release because the numbering changed later. For example, `Tanker` was ID 21 in the release-date code and ID 20 in the later repository.

[Authors’ class definitions at the time of the v1 release](https://github.com/pablorangel82/ship-detector-classifier/blob/04aaab6602857ab7f26b41d1e8ec6d646dd75309/scripts/categories/category_en.py)

### Classes used for training and validation

| VESSA class | Original ID | Model class name | Training ID | Valid training boxes |
| --- | ---: | --- | ---: | ---: |
| Passenger Ship | 2 | `passenger ship` | 0 | 5,035 |
| Ro-ro Passenger Ship | 3 | `ro-ro passenger ship` | 1 | 7,079 |
| Tug | 5 | `tugboat` | 2 | 11,739 |
| Tanker | 21 | `tanker ship` | 3 | 18,973 |

VESSA v1 has separate passenger ship and ro-ro passenger ship classes. The initial local tests used the broader prompt `ferry`. For the VESSA comparison, both models used the same four class names listed above.

### Data preparation

- I kept the authors’ train, validation and test splits. No image IDs were shared between splits. This check does not rule out different photos of the same vessel.
- I used all **125,443 training images**. Of these, **42,796** had at least one valid target annotation, for a total of **42,826 target boxes**. The other **82,647** images had no valid annotations for the four selected classes. They could still contain other vessel types.
- The training label check found **21 invalid annotation rows**, including four from the selected classes. I skipped those rows and kept the valid boxes. Each of the four affected target images still had at least one valid target box.
- For validation, I selected **300 images** from the official validation split using seed `42` and saved their IDs in `vessa_val_300_seed42.txt`. The sample contained **103 target boxes** and **197 images without target annotations**.
- I used the same validation images before and after training. The official test split was not used for the results below.

## 5. Fine-tuning — 11 December 2026

I fine-tuned YOLO-World from the same `weights/yolov8s-worldv2.pt` checkpoint used in the initial tests.

| Setting | Value |
| --- | --- |
| Environment | Google Colab, Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.4.233 |
| GPU | Tesla T4 |
| Training data | 125,443 images |
| Epochs | 1 |
| Image size | 640 |
| Batch size | 8 |
| Optimizer | AdamW, automatically selected by Ultralytics |
| Initial learning rate | 0.00125 |
| Seed | 42 |
| Training epoch time | 40 min 37 s |
| Total run time | 44.8 min, including setup and validation |
| Saved checkpoint in Google Drive | `/content/drive/MyDrive/river-vessel-yolo/runs/vessa_world_full_1epoch/weights/best.pt` |
| Local checkpoint | `weights/vessa_world_1epoch.pt` |

## 6. Results before and after fine-tuning

For the final comparison, I ran both the original checkpoint and `weights/vessa_world_1epoch.pt` through the same Ultralytics validator on the same 300 images, with the same class names, image size and batch size. The table reports per-class AP at IoU 0.50.

| Class | Validation boxes | AP50 before | AP50 after one epoch | Change |
| --- | ---: | ---: | ---: | ---: |
| Passenger ship | 12 | 0.082 | 0.280 | +0.198 |
| Ro-ro passenger ship | 18 | 0.208 | 0.461 | +0.253 |
| Tugboat | 31 | 0.493 | 0.555 | +0.062 |
| Tanker ship | 42 | 0.099 | 0.713 | +0.614 |

Across the four classes, **mAP50 increased from 0.220 to 0.502**, and **mAP50–95 increased from 0.153 to 0.366**. The largest gain was for tankers. On the 42 tanker examples, the validator reported that recall increased from **0.429 to 0.905** and precision increased from **0.095 to 0.319**. False tanker detections therefore remain an important limitation for the prototype.

AP50 improved for all four classes. The overall recall reported by the validator decreased from 0.712 to 0.608, so the improvement was not uniform across all metrics. I saved the comparison in `ap50_before_after_one_epoch.csv`. Its current storage location is unconfirmed; it is not present in the supplied local project listing.

## 7. External Image and Video Evaluation


### Local comparison on EILTANK 24

I tested both checkpoints on the same confirmed tanker photograph, using
the same four class names, image size (640) and confidence threshold (0.05).
The original model returned one detection labelled `ro-ro passenger ship`
(0.637). The fine-tuned model returned no detections. Although tanker AP50
improved on the VESSA validation sample, neither checkpoint correctly
identified the tanker in this photograph. Part of the hull is outside the frame.


### Full-clip test on the Pexels video

I ran the fine-tuned checkpoint on all 414 frames of `test_data/tanker_test.mp4`
at a confidence threshold of 0.05. The model predicted `tanker ship` in
65 frames (15.7%) and returned no detections in the other 349 frames.
The highest score was 0.157 on frame 133. On visual review, that box
covered the large central vessel. Its type remains unverified.

### Ferry check before and after fine-tuning

I tested both models on `test_data/ferry_clear.jpg` using the same four class names, image size (640), and confidence threshold (0.05). The pretrained model produced two overlapping boxes on the same ferry: `passenger ship` (0.647) and `ro-ro passenger ship` (0.566). After one epoch of fine-tuning, the model returned no detections. Neither model labelled the ferry as a tanker.

### Two vessels in one frame — DFDS ferry and tugboat

Source: [DFDS Ferry and Tugboat on Open Sea](https://www.pexels.com/video/dfds-ferry-and-tugboat-on-open-sea-31124944/), by Konstantinos Linardos.

At 5 seconds, the ferry and the red tugboat are both fully visible. I tested both models on the same frame with the same four classes, image size of 640, and confidence threshold of 0.05.

The pretrained model drew a separate box around each vessel. It labelled the ferry `ro-ro passenger ship` (0.575) and the tugboat `passenger ship` (0.447). The exact ferry subtype is unverified.

After one epoch of fine-tuning, the model labelled the ferry `tanker ship` (0.199) and missed the tugboat. A tanker alert based on this prediction would have been a false alarm.

## 8. Final Prototype and Project Organization

The final prototype includes a browser interface, local FastAPI server, browser tab sharing, live video preview, and two recorded-video demonstrations with precomputed JSON predictions. The visual and acoustic notification is demonstrated on recorded footage only. Temporary experimental components were removed. Live model inference was not implemented.

See [README.md](README.md) for launch instructions and limitations, and [MODEL_TRAINING.md](MODEL_TRAINING.md) for training and evaluation.
