"""Cut xView images into overlapping tiles and write YOLO labels.

Usage:
    python scripts/make_tiles.py --images data/raw/train_images \
        --labels data/raw/xView_train.geojson --out data/processed/tiles

Output:
    <out>/images/<stem>_x<X>_y<Y>.jpg   one image per tile
    <out>/labels/<stem>_x<X>_y<Y>.txt   YOLO labels (empty file = no objects)
    <out>/manifest.csv                  one row per tile: source image, offsets,
                                        object counts per class, black fraction

The images/ and labels/ folders sit side by side because that's how Ultralytics
finds labels: it swaps "images" for "labels" in each image path.

This script does NOT split train/val. Use manifest.csv (source_image column) to
build the split by whole source image.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from xview_det.labels import load_class_map, load_xview_geojson  # noqa: E402
from xview_det.tiling import clip_box_to_tile, tile_name, tile_starts, to_yolo_line  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=Path("data/raw/train_images"))
    ap.add_argument("--labels", type=Path, default=Path("data/raw/xView_train.geojson"))
    ap.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/tiles"))
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--min-visible", type=float, default=0.6,
                    help="keep a cut box only if this fraction of it is inside the tile")
    ap.add_argument("--max-black", type=float, default=0.99,
                    help="skip tiles with no objects that are at least this fraction pure black "
                         "(xView images have black no-data borders)")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg",
                    help="jpg is ~6x smaller; png is lossless")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N images")
    args = ap.parse_args()

    cmap = load_class_map(args.classes)
    labels = load_xview_geojson(args.labels)

    # Only images that are both downloaded and labeled. An image with no labels
    # can't be trusted as "empty": it may simply not have been annotated.
    image_paths = sorted(p for p in args.images.glob("*.tif") if p.name in labels)
    if args.limit:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        print("No labeled images found on disk. Check --images and --labels.")
        return 1

    img_dir, lbl_dir = args.out / "images", args.out / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    totals: Counter[str] = Counter()
    manifest_path = args.out / "manifest.csv"
    with open(manifest_path, "w", newline="") as mf:
        writer = csv.writer(mf)
        writer.writerow(["tile", "source_image", "x0", "y0", "n_objects", *cmap.names, "black_frac"])

        for path in tqdm(image_paths, desc="tiling"):
            with Image.open(path) as im:
                arr = np.asarray(im.convert("RGB"))
            h, w = arr.shape[:2]

            # Keep only boxes of the configured classes; everything else
            # becomes background.
            boxes = [(b, cmap.yolo_id(b.type_id)) for b in labels[path.name]]
            boxes = [(b, yid) for b, yid in boxes if yid is not None]

            for y0 in tile_starts(h, args.tile, args.overlap):
                for x0 in tile_starts(w, args.tile, args.overlap):
                    crop = arr[y0 : y0 + args.tile, x0 : x0 + args.tile]
                    if crop.shape[0] < args.tile or crop.shape[1] < args.tile:
                        # Image smaller than a tile: pad bottom/right with black
                        # so every tile is the same size. Box coords are unaffected.
                        padded = np.zeros((args.tile, args.tile, 3), dtype=arr.dtype)
                        padded[: crop.shape[0], : crop.shape[1]] = crop
                        crop = padded

                    kept = []
                    for b, yid in boxes:
                        tb = clip_box_to_tile(b, yid, x0, y0, args.tile, args.min_visible)
                        if tb is not None:
                            kept.append(tb)

                    black_frac = float((crop.max(axis=2) == 0).mean())
                    if not kept and black_frac >= args.max_black:
                        totals["skipped_black"] += 1
                        continue

                    name = tile_name(path.name, x0, y0)
                    out_img = img_dir / f"{name}.{args.format}"
                    if args.format == "jpg":
                        Image.fromarray(crop).save(out_img, quality=args.quality)
                    else:
                        Image.fromarray(crop).save(out_img)
                    (lbl_dir / f"{name}.txt").write_text(
                        "".join(to_yolo_line(tb, args.tile) + "\n" for tb in kept)
                    )

                    per_class = Counter(tb.yolo_id for tb in kept)
                    writer.writerow([name, path.name, x0, y0, len(kept),
                                     *(per_class.get(i, 0) for i in range(len(cmap.names))),
                                     f"{black_frac:.3f}"])
                    totals["tiles"] += 1
                    totals["tiles_empty"] += not kept
                    for i, n in per_class.items():
                        totals[cmap.names[i]] += n

    print(f"\nImages processed: {len(image_paths)}")
    print(f"Tiles written:    {totals['tiles']}  ({totals['tiles_empty']} with no objects)")
    print(f"Skipped (black):  {totals['skipped_black']}")
    for n in cmap.names:
        print(f"  {n}: {totals[n]} boxes (an object in an overlap zone is counted once per tile)")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
