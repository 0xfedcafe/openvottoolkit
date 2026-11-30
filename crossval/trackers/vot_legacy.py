"""Lets tracker code written for vot-toolkit 0.7 import against the current toolkit.

Toolkit 0.9 removed vot.region.RegionType and turned region.convert(type) into static
constructors (Rectangle.convert(region)). DAM4SAM uses the old form to turn a mask into
its bounding box. Importing this module puts both back, with the bounding box computed
exactly as 0.7.1 did (width = right - left, height = bottom - top), so that the tracker
makes the same memory decisions as with the toolkit version it was published for.
check_vot_legacy.py compares the two on random masks.
"""
from enum import Enum

import vot.region
from vot.region import Mask, Rectangle, RegionException
from vot.region.raster import mask_bounds


class RegionType(Enum):
    SPECIAL = 0
    RECTANGLE = 1
    POLYGON = 2
    MASK = 3


_static_convert = Mask.convert


def _convert(first, kind=None):
    """Mask.convert(region) as in 0.9, or mask.convert(RegionType) as in 0.7."""
    if kind is None:
        return _static_convert(first)
    if kind is RegionType.MASK:
        return first.copy()
    if kind is RegionType.RECTANGLE:
        left, top, right, bottom = (int(value) for value in mask_bounds(first.mask))
        return Rectangle(left + first.offset[0], top + first.offset[1], right - left, bottom - top)
    raise RegionException("Unable to convert mask region to {}".format(kind))


Mask.convert = _convert
vot.region.RegionType = RegionType
