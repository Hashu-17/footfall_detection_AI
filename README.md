# footfall_AI

Counts people crossing a line or entering a zone from a single camera, in real time, on a laptop or a
Raspberry Pi. A second module reads vehicle number plates. Both are measured on public labelled data,
not just eyeballed on demo videos.

```
camera → YOLOv8 (person) → SORT / ByteTrack → [OSNet re-identification] → line & zone counters → CSV
camera → YOLOv8 (vehicle) → SORT → YOLOv8 (plate, fine-tuned) → EasyOCR → layout fix → vote per vehicle
```

## Layout

| | |
|---|---|
| `footfall/detector.py` | YOLOv8 wrapper returning plain arrays; loads `.pt` or exported NCNN/ONNX |
| `footfall/trackers/sort.py` | SORT written from the paper: Kalman filter + Hungarian matching on IoU |
| `footfall/trackers/bytetrack.py` | ByteTrack (Ultralytics) behind the same interface |
| `footfall/reid.py` | OSNet embeddings and `ReIDLinker`: links a new track to a recently lost person |
| `footfall/counting.py` | Directional line counter with a dead band, polygon zone counter with occupancy |
| `footfall/scene.py`, `draw.py` | Click to draw lines/zones (saved to `scene.json`); boxes, ids, trails, counts |
| `footfall/video.py` | Files, webcams, RTSP, YouTube, Pi camera; live sources drop stale frames |
| `footfall/eval/` | MOT17 loader, ground-truth counts, EDA, MOTA/IDF1/count error, benchmark grid, detector fine-tuning |
| `alpr/` | Plate dataset prep + training, EasyOCR with layout correction, per-vehicle voting, OCR eval |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# people: draw a line (l) or zone (z) on the first frame, d sets the direction, s starts
python -m footfall.count --source people1.mp4 --show
python -m footfall.count --source people1.mp4 --tracker bytetrack --conf 0.1 --reid --show --log counts.csv
python -m footfall.count --source picam --weights yolov8n_ncnn_model --imgsz 320 --skip 2   # on the Pi

# vehicles use the same counter
python -m footfall.count --source night.mp4 --target vehicle --show

# number plates: train the plate detector once, then read
python -m alpr.plates prepare && python -m alpr.plates train --epochs 50
python -m alpr.run --source traffic.mp4 --plates runs/detect/plates/weights/best.pt --format IN --show

python -m pytest -q
```

## Evaluate

MOT17 (download `MOT17.zip`, 5.5 GB, from motchallenge.net; the labels alone are 10 MB) labels every
pedestrian with a persistent id in every frame. Running the same line counter over those ground-truth
tracks gives the true number of crossings, so count accuracy needs no hand labelling.
Split by sequence: train MOT17-05/10/11, val 13, test 02/04/09 (the static-camera ones, where a fixed counting line makes sense).

```bash
python -m footfall.eval.eda --mot-root data/MOT17/train                      # labels only
python -m footfall.eval.benchmark --mot-root data/MOT17/train \
    --models yolov8n.pt yolov8s.pt --trackers sort bytetrack --reid none msmt17 imagenet \
    --reid-threshold 0.6 0.7 0.8 --skip 1 3
python -m footfall.eval.detection prepare --mot-root data/MOT17/train
python -m footfall.eval.detection val --weights yolov8n.pt                  # pretrained mAP
python -m footfall.eval.detection train --weights yolov8n.pt --epochs 30    # fine-tuned mAP
python -m footfall.speed --source people1.mp4 --imgsz 320 480 640 --export ncnn   # run on the Pi too
python -m alpr.eval_ocr --crops crops/ --format IN
```

## Results so far

Measured here (Apple M3, CPU only). The benchmark grid on real detections (detector × tracker × ReID) and the fine-tuned mAP still need the MOT17 images: run the commands under Evaluate.

**Data (MOT17 train labels, `docs/eda/`)**: 112k pedestrian boxes; 41% under half visible, 23% shorter than a
tenth of the frame. In the three test sequences, 84–92% of people are hidden at some point. Occlusion, not
detection, is the main problem for counting.

**Tracking with perfect detections** (ground-truth boxes ≥ 30% visible, test sequences, 205 true crossings):

| tracker | MOTA | IDF1 | ID switches | count error |
|---|---|---|---|---|
| SORT | 0.677 | 0.736 | 87 | 21.5% |
| ByteTrack | 0.679 | 0.726 | 92 | 20.5% |

Even a perfect detector leaves about 20% count error from people lost behind others. That is the gap ReID is for.

**Detector speed** (yolov8n, `footfall.speed`, 100 frames):

| size | PyTorch | NCNN | people found / frame |
|---|---|---|---|
| 320 | 61 FPS | 93 FPS | 7.2 |
| 480 | 33 FPS | 50 FPS | 9.2 |
| 640 | 19 FPS | 30 FPS | 10.2 |

**Plate OCR** (849 labelled Indonesian plate crops, DamarJati/IND-number-plate on Hugging Face, `alpr.eval_ocr --format ID`):

| | exact plate | character error |
|---|---|---|
| EasyOCR raw | 60.2% | 8.4% |
| + layout correction | 67.5% | 6.9% |
| + upscale & CLAHE | 65.6% | 6.9% |
| + both | 69.5% | 6.0% |

The main remaining miss is systematic (one plate series read as `74…` instead of `AA…`). Fixing it needs an
OCR model trained on the target country's plates, not more rules.

## Data and licences

MOT17: CC BY-NC-SA 3.0 (research use). Plate detection data: Vehicle Registration Plates, Augmented Startups /
Roboflow Universe, CC BY 4.0. OSNet weights: torchreid (MIT), from the author's Hugging Face repo.
YOLOv8 / Ultralytics: AGPL-3.0.
