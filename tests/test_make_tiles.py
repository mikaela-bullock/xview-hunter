"""End-to-end test of scripts/make_tiles.py on a small synthetic image."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def run_tiler(tmp_path, boxes, size=(1152, 640), black_right=False):
    """Write a fake image + GeoJSON, run the tiler, return the output dir."""
    w, h = size
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    arr = np.full((h, w, 3), 128, dtype=np.uint8)
    if black_right:
        arr[:, 640:] = 0  # simulate a no-data border
    Image.fromarray(arr).save(img_dir / "7.tif")

    feats = [{"type": "Feature", "geometry": None,
              "properties": {"image_id": "7.tif", "type_id": t, "bounds_imcoords": b}}
             for b, t in boxes]
    (tmp_path / "l.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))

    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/make_tiles.py"),
         "--images", str(img_dir), "--labels", str(tmp_path / "l.geojson"),
         "--classes", str(REPO / "configs/classes.yaml"), "--out", str(out), "--format", "png"],
        check=True, capture_output=True,
    )
    return out


def test_tiles_labels_and_manifest(tmp_path):
    # 1152 px wide -> tiles at x=0 and x=512 (20% overlap), one row.
    # Car (id 18 -> class 0) at x 100..120: only in the first tile.
    # Ship (id 40 -> class 2) at x 600..640: in both tiles.
    # Building (id 73): not a configured class, so ignored.
    out = run_tiler(tmp_path, [("100,50,120,60", 18), ("600,300,640,320", 40), ("10,10,50,50", 73)])

    names = sorted(p.stem for p in (out / "images").iterdir())
    assert names == ["7_x0_y0", "7_x512_y0"]

    first = (out / "labels/7_x0_y0.txt").read_text().splitlines()
    second = (out / "labels/7_x512_y0.txt").read_text().splitlines()
    assert sorted(l.split()[0] for l in first) == ["0", "2"]
    assert second == ["2 0.168750 0.484375 0.062500 0.031250"]  # ship x 600..640 -> 88..128 in tile; centre 108/640

    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert {r["source_image"] for r in rows} == {"7.tif"}
    assert {r["tile"]: r["n_objects"] for r in rows} == {"7_x0_y0": "2", "7_x512_y0": "1"}

    with Image.open(out / "images/7_x512_y0.png") as im:
        assert im.size == (640, 640)


def test_empty_black_tile_is_skipped(tmp_path):
    # Right half black. Tile x=512 is only 80% black, so it is kept;
    # make the image wide enough that the last tile is fully black.
    out = run_tiler(tmp_path, [("100,50,120,60", 18)], size=(1792, 640), black_right=True)
    names = sorted(p.stem for p in (out / "images").iterdir())
    assert "7_x1152_y0" not in names  # x 1152..1792 is all black and empty
    assert "7_x0_y0" in names


def test_small_image_is_padded(tmp_path):
    out = run_tiler(tmp_path, [("10,10,30,30", 18)], size=(400, 300))
    with Image.open(out / "images/7_x0_y0.png") as im:
        assert im.size == (640, 640)
    assert (out / "labels/7_x0_y0.txt").read_text().startswith("0 ")
