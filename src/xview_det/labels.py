"""Load xView labels and the class mapping.

xView ships one big GeoJSON file. Each feature is one labeled object. The fields
we use, all under `properties`:

- `image_id`: file name of the image it belongs to, e.g. "1036.tif"
- `type_id`: xView class id (see configs/classes.yaml)
- `bounds_imcoords`: "xmin,ymin,xmax,ymax" in PIXEL coordinates, as a string

The `geometry` field holds the same box in longitude/latitude. We ignore it:
pixel coordinates are what the detector needs, and they avoid a map projection.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Box:
    """One labeled object, in pixel coordinates of its full source image."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    type_id: int

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


def load_xview_geojson(path: str | Path) -> dict[str, list[Box]]:
    """Return {image_id: [Box, ...]} for every feature in the GeoJSON.

    Features with a missing or unparseable box are skipped and counted, rather
    than crashing: xView has a small number of malformed labels.
    """
    with open(path) as f:
        data = json.load(f)  # the train file is large; this needs a few GB of RAM

    boxes: dict[str, list[Box]] = defaultdict(list)
    skipped = 0
    for feat in data["features"]:
        props = feat.get("properties", {})
        try:
            xmin, ymin, xmax, ymax = (float(v) for v in props["bounds_imcoords"].split(","))
            box = Box(xmin, ymin, xmax, ymax, int(props["type_id"]))
            image_id = props["image_id"]
        except (KeyError, ValueError, AttributeError):
            skipped += 1
            continue
        boxes[image_id].append(box)

    if skipped:
        print(f"[labels] skipped {skipped} malformed features")
    return dict(boxes)


@dataclass(frozen=True)
class ClassMap:
    """Maps xView type_ids to YOLO class ids (0, 1, 2, ...)."""

    names: list[str]
    xview_to_yolo: dict[int, int]

    def yolo_id(self, xview_type_id: int) -> int | None:
        """YOLO id for an xView id, or None if that class is not in use."""
        return self.xview_to_yolo.get(xview_type_id)


def load_class_map(path: str | Path) -> ClassMap:
    """Read configs/classes.yaml. Several xView ids may map to one YOLO class."""
    with open(path) as f:
        cfg = yaml.safe_load(f)

    names: list[str] = []
    mapping: dict[int, int] = {}
    for yolo_id, entry in enumerate(cfg["classes"]):
        names.append(entry["name"])
        for xid in entry["xview_ids"]:
            if xid in mapping:
                raise ValueError(f"xView id {xid} is listed under two classes")
            mapping[int(xid)] = yolo_id
    return ClassMap(names, mapping)
