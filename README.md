# Satellite Object Detection on xView

Detecting small cars, fixed-wing aircraft and maritime vessels in 0.3 m satellite
imagery with YOLOv8, with error analysis by class, object size and crowding.

**Demo:** _coming soon (Hugging Face Spaces)_

## Results

_To be filled in after evaluation._

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| Small Car | | | |
| Fixed-wing Aircraft | | | |
| Maritime Vessel | | | |

## Error analysis

_To be written._

## How it works

1. **Data:** xView training images and GeoJSON labels.
2. **Tiling:** large images cut into 640 px tiles with overlap; labels converted to YOLO format.
3. **Split:** train/validation split by whole source image, to avoid leakage between overlapping tiles.
4. **Training:** YOLOv8 (Ultralytics), on Colab and UW CHTC.
5. **Demo:** upload an image, tile it, detect, stitch boxes back together.

## Setup

```bash
pip install -r requirements.txt
```

Download xView (free registration) and place it as described in `data/README.md`.

_Pipeline commands to be added._

## Repo layout

```
scripts/         data download checks, tiling, label conversion
src/xview_det/   shared helpers
split/           train/validation split
configs/         class mapping and training configs
analysis/        evaluation and error analysis
demo/            web demo
docs/            write-up
```

## Data license

xView is licensed CC BY-NC-SA 4.0. This repo contains no xView imagery.
