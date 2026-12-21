"""Tiling geometry: where tiles go, and how boxes map into them.

Why tile at all: xView images are about 3000 x 3000 px, and a small car is about
10 x 10 px. YOLO resizes its input to 640 px, so feeding a whole image would
shrink each car to about 2 px and it would vanish. Cutting 640 px tiles keeps
the native 0.3 m resolution.

Why overlap: an object on a tile boundary gets cut in half. With overlap, almost
every object appears whole in at least one tile. 20% of 640 is 128 px, far
larger than a car and larger than most aircraft and boats.

Everything here is pure maths with no file reading, so it can be unit tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from .labels import Box


def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets of tiles along one axis (width or height).

    Tiles step by `tile * (1 - overlap)`. The last tile is pushed back so it
    ends exactly at the image edge, rather than running off it. That keeps every
    tile full size (no padding) at the cost of a bit more overlap at the end.

    An image shorter than one tile gets a single tile at 0; the caller pads it.
    """
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if length <= tile:
        return [0]
    stride = max(1, int(round(tile * (1 - overlap))))
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)  # flush with the far edge
    return starts


@dataclass(frozen=True)
class TileBox:
    """A box in tile-local pixel coordinates, with its YOLO class id."""

    yolo_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def clip_box_to_tile(
    box: Box,
    yolo_id: int,
    x0: int,
    y0: int,
    tile: int,
    min_visible: float = 0.6,
    min_side: float = 2.0,
) -> TileBox | None:
    """Return the part of `box` inside the tile at (x0, y0), or None to drop it.

    Rules, in order:
    1. Intersect the box with the tile square.
    2. Drop it if the visible part is under `min_visible` of the box's full area.
       A sliver of a plane is a bad training example: the model would learn to
       fire on wingtips. Thanks to overlap, the whole object is usually in a
       neighbouring tile anyway.
    3. Drop it if either visible side is under `min_side` px (too thin to learn).

    Coordinates returned are relative to the tile's top-left corner.
    """
    full_area = box.area
    if full_area <= 0:
        return None  # degenerate label (zero width or height)

    ix1 = max(box.xmin, x0)
    iy1 = max(box.ymin, y0)
    ix2 = min(box.xmax, x0 + tile)
    iy2 = min(box.ymax, y0 + tile)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return None  # no overlap with this tile

    if (iw * ih) / full_area < min_visible:
        return None
    if iw < min_side or ih < min_side:
        return None

    return TileBox(yolo_id, ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0)


def to_yolo_line(tb: TileBox, tile: int) -> str:
    """Format one box as a YOLO label line: `class cx cy w h`.

    YOLO wants the box centre and size, each divided by the image size so they
    fall in [0, 1]. Tiles are square, so one `tile` size serves both axes.
    """
    cx = (tb.xmin + tb.xmax) / 2 / tile
    cy = (tb.ymin + tb.ymax) / 2 / tile
    w = (tb.xmax - tb.xmin) / tile
    h = (tb.ymax - tb.ymin) / tile
    return f"{tb.yolo_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def tile_name(image_id: str, x0: int, y0: int) -> str:
    """Tile file stem that keeps the source image id, e.g. '1036_x640_y0'.

    Keeping the source id in the name lets the train/val split group tiles by
    source image, so overlapping tiles never land on both sides of the split.
    """
    stem = image_id.rsplit(".", 1)[0]
    return f"{stem}_x{x0}_y{y0}"
