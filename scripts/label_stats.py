"""Summarize xView labels: class counts, box sizes, objects per image.

Usage:
    python scripts/label_stats.py --labels data/raw/xView_train.geojson \
        --out data/processed/stats

Prints a table for all xView classes and writes two CSVs for your own analysis:
- per_class.csv: one row per xView class (counts and box size percentiles)
- per_image.csv: one row per image, with object counts for each class in
  configs/classes.yaml (after any subclass merging you configured)

This only reports numbers; interpreting them is part of your exploration.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from xview_det.labels import load_class_map, load_xview_geojson  # noqa: E402
from xview_det.xview_classes import class_name  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=Path("data/raw/xView_train.geojson"))
    ap.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    ap.add_argument("--images", type=Path, default=None,
                    help="if given, only count images present in this folder (for subset downloads)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/stats"))
    args = ap.parse_args()

    labels = load_xview_geojson(args.labels)
    if args.images is not None:
        present = {p.name for p in args.images.glob("*.tif")}
        labels = {k: v for k, v in labels.items() if k in present}
    cmap = load_class_map(args.classes)

    # Per xView class: counts, images containing it, box widths/heights.
    count: Counter[int] = Counter()
    images_with: dict[int, set[str]] = defaultdict(set)
    widths: dict[int, list[float]] = defaultdict(list)
    heights: dict[int, list[float]] = defaultdict(list)
    for image_id, boxes in labels.items():
        for b in boxes:
            count[b.type_id] += 1
            images_with[b.type_id].add(image_id)
            widths[b.type_id].append(b.width)
            heights[b.type_id].append(b.height)

    args.out.mkdir(parents=True, exist_ok=True)
    per_class_rows = []
    for tid in sorted(count, key=lambda t: -count[t]):
        w, h = np.array(widths[tid]), np.array(heights[tid])
        per_class_rows.append({
            "type_id": tid,
            "name": class_name(tid),
            "yolo_class": cmap.names[cmap.yolo_id(tid)] if cmap.yolo_id(tid) is not None else "",
            "count": count[tid],
            "n_images": len(images_with[tid]),
            "w_p10": np.percentile(w, 10), "w_median": np.median(w), "w_p90": np.percentile(w, 90),
            "h_p10": np.percentile(h, 10), "h_median": np.median(h), "h_p90": np.percentile(h, 90),
            "n_nonpositive": int(((w <= 0) | (h <= 0)).sum()),  # degenerate boxes
        })

    with open(args.out / "per_class.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0]))
        writer.writeheader()
        writer.writerows(per_class_rows)

    print(f"{len(labels)} images, {sum(count.values())} objects, {len(count)} classes\n")
    print(f"{'id':>3}  {'name':<24} {'in use as':<20} {'count':>7} {'images':>6}  "
          f"{'median w x h (px)':>17}")
    for r in per_class_rows:
        print(f"{r['type_id']:>3}  {r['name']:<24} {r['yolo_class']:<20} {r['count']:>7} "
              f"{r['n_images']:>6}  {r['w_median']:>7.1f} x {r['h_median']:<7.1f}")

    # Per image: counts of each configured (YOLO) class.
    with open(args.out / "per_image.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "n_objects_all_classes", *cmap.names])
        for image_id, boxes in sorted(labels.items()):
            per_yolo = Counter(cmap.yolo_id(b.type_id) for b in boxes)
            writer.writerow([image_id, len(boxes), *(per_yolo.get(i, 0) for i in range(len(cmap.names)))])

    print(f"\nWrote {args.out / 'per_class.csv'} and {args.out / 'per_image.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
