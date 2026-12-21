import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xview_det.labels import Box  # noqa: E402
from xview_det.tiling import clip_box_to_tile, tile_name, tile_starts, to_yolo_line  # noqa: E402


# --- tile_starts ---------------------------------------------------------

def test_starts_cover_image_and_end_flush():
    starts = tile_starts(3000, 640, 0.2)
    assert starts[0] == 0
    assert starts[-1] == 3000 - 640          # last tile ends at the edge
    assert all(b > a for a, b in zip(starts, starts[1:]))
    # consecutive tiles overlap by at least 20%: no gaps
    assert all(b - a <= 512 for a, b in zip(starts, starts[1:]))


def test_starts_exact_fit_has_no_extra_tile():
    assert tile_starts(640 + 512, 640, 0.2) == [0, 512]


def test_starts_small_image_single_tile():
    assert tile_starts(400, 640, 0.2) == [0]


def test_starts_no_overlap():
    assert tile_starts(1280, 640, 0.0) == [0, 640]


def test_starts_rejects_bad_overlap():
    with pytest.raises(ValueError):
        tile_starts(1000, 640, 1.0)


# --- clip_box_to_tile ----------------------------------------------------

def test_box_fully_inside_is_shifted_to_tile_coords():
    tb = clip_box_to_tile(Box(700, 100, 720, 110, 18), 0, x0=640, y0=0, tile=640)
    assert (tb.xmin, tb.ymin, tb.xmax, tb.ymax) == (60, 100, 80, 110)


def test_box_outside_tile_is_dropped():
    assert clip_box_to_tile(Box(10, 10, 20, 20, 18), 0, x0=640, y0=0, tile=640) is None


def test_box_mostly_inside_is_kept_and_clipped():
    # 100 px wide, 70 px inside the tile (x 570..640) -> 70% visible
    tb = clip_box_to_tile(Box(570, 0, 670, 50, 11), 1, x0=0, y0=0, tile=640)
    assert tb is not None and tb.xmax == 640 and tb.yolo_id == 1


def test_box_mostly_outside_is_dropped():
    # only 30% inside
    assert clip_box_to_tile(Box(610, 0, 710, 50, 11), 1, x0=0, y0=0, tile=640) is None


def test_degenerate_box_is_dropped():
    assert clip_box_to_tile(Box(5, 5, 5, 20, 18), 0, x0=0, y0=0, tile=640) is None


def test_thin_sliver_is_dropped():
    assert clip_box_to_tile(Box(5, 5, 6, 30, 18), 0, x0=0, y0=0, tile=640) is None


# --- to_yolo_line / tile_name --------------------------------------------

def test_yolo_line_normalizes_centre_and_size():
    from xview_det.tiling import TileBox
    line = to_yolo_line(TileBox(2, 0, 0, 64, 32), tile=640)
    assert line == "2 0.050000 0.025000 0.100000 0.050000"


def test_tile_name_keeps_source_id():
    assert tile_name("1036.tif", 640, 0) == "1036_x640_y0"
