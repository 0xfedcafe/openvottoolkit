"""Checks that vot_legacy reproduces vot-toolkit 0.7.1 for what DAM4SAM uses.

Run it twice, once with the old toolkit on the path and once with the current one plus
the shim, and compare the two outputs:

    PYTHONPATH=<vot-toolkit-0.7.1 source> python check_vot_legacy.py old.json
    python check_vot_legacy.py new.json --shim
    cmp old.json new.json
"""
import json
import sys

import numpy as np

if "--shim" in sys.argv:
    import vot_legacy  # noqa: F401

import vot
from vot.region import RegionType
from vot.region.raster import calculate_overlaps
from vot.region.shapes import Mask

generator = np.random.default_rng(0)
rows = []
for _ in range(400):
    height, width = (int(value) for value in generator.integers(40, 200, 2))
    masks = []
    for _ in range(2):
        mask = np.zeros((height, width), dtype=np.uint8)
        if generator.random() > 0.05:
            top, left = (int(value) for value in generator.integers(0, 30, 2))
            bottom = int(generator.integers(top + 1, height))
            right = int(generator.integers(left + 1, width))
            mask[top:bottom, left:right] = generator.random((bottom - top, right - left)) > 0.6
        masks.append(mask)
    boxes = [Mask(mask).convert(RegionType.RECTANGLE) for mask in masks]
    overlap = calculate_overlaps([boxes[0]], [boxes[1]])[0]
    raster = Mask(masks[0].astype(bool)).rasterize((0, 0, width - 1, height - 1))
    rows.append([[float(v) for v in (box.x, box.y, box.width, box.height)] for box in boxes] + [float(overlap), int(raster.sum())])

with open(sys.argv[1], "w") as handle:
    json.dump(rows, handle)
print("toolkit", getattr(vot, "__version__", "?"), "rows", len(rows))
