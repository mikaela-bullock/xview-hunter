"""Check that the manual xView download is complete and consistent.

Usage:
    python scripts/check_download.py --images data/raw/train_images \
        --labels data/raw/xView_train.geojson

Reports: how many images are on disk, how many images the labels mention, and
which ones are missing on either side. Opens a few images to confirm they read.
Exits with code 1 if labeled images are missing from disk, unless --allow-subset.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from xview_det.labels import load_xview_geojson  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # xView images are large; disable PIL's bomb guard


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=Path("data/raw/train_images"))
    ap.add_argument("--labels", type=Path, default=Path("data/raw/xView_train.geojson"))
    ap.add_argument("--sample", type=int, default=5, help="images to open as a read test")
    ap.add_argument("--allow-subset", action="store_true",
                    help="don't fail when only some labeled images were downloaded")
    args = ap.parse_args()

    if not args.images.is_dir():
        print(f"Image folder not found: {args.images}")
        return 1
    if not args.labels.is_file():
        print(f"Label file not found: {args.labels}")
        return 1

    on_disk = {p.name for p in args.images.glob("*.tif")}
    labels = load_xview_geojson(args.labels)
    labeled = set(labels)

    n_boxes = sum(len(v) for v in labels.values())
    print(f"Images on disk:        {len(on_disk)}")
    print(f"Images in labels:      {len(labeled)}")
    print(f"Labeled objects:       {n_boxes}")

    missing = sorted(labeled - on_disk)
    unlabeled = sorted(on_disk - labeled)
    print(f"Labeled but not on disk: {len(missing)}  {missing[:10]}")
    print(f"On disk but unlabeled:   {len(unlabeled)}  {unlabeled[:10]}")

    # Open a few images to catch truncated downloads early.
    sample = random.Random(0).sample(sorted(on_disk), min(args.sample, len(on_disk)))
    for name in sample:
        try:
            with Image.open(args.images / name) as im:
                im.load()
                print(f"  read OK: {name}  size={im.size}  mode={im.mode}")
        except Exception as e:  # report every bad file, don't stop at the first
            print(f"  READ FAILED: {name}: {e}")

    # Starting with a subset is fine (the plan says to), so pass --allow-subset.
    return 1 if missing and not args.allow_subset else 0


if __name__ == "__main__":
    sys.exit(main())
