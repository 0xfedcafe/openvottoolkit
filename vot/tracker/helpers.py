"""Helpers for trackers integrated through the native ``python`` runtime protocol.

Such a tracker (see :mod:`vot.tracker.python`) runs in a worker process and only sees
plain serializable values: encoded regions (tuples / dicts) and image file paths.
These helpers convert between that form and :class:`~vot.region.Region` objects,
normalise the per-frame object argument and load frame images. The runtime uses the
same functions, so both sides agree on the encoding.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from vot.region import Region, Mask, Rectangle, Point, Polygon, Special, SpecialCode, is_special
from vot.utilities import normalize_path

if TYPE_CHECKING:
    from vot.tracker import Tracker

#: Wire form of a region: a 4-tuple (rectangle), a 2-tuple (point), a list of
#: point pairs (polygon) or a ``{"mask", "offset"}`` dict (mask). ``None`` is an
#: unknown region, such as the query of the referral experiment.
EncodedRegion = dict[str, Any] | tuple[float, ...] | list[tuple[float, float]]


def encode_region(region: Region) -> EncodedRegion | None:
    """Encode a :class:`~vot.region.Region` into its plain serializable wire form."""
    if is_special(region, SpecialCode.UNKNOWN):
        return None
    if isinstance(region, Mask):
        # A mask needs both its bitmap and its offset.
        return {"mask": region.mask.tolist(), "offset": list(region.offset)}
    if isinstance(region, Rectangle):
        return (region.x, region.y, region.width, region.height)
    if isinstance(region, Point):
        return (region.x, region.y)
    if isinstance(region, Polygon):
        return [(float(x), float(y)) for x, y in region.points()]
    raise ValueError("Unknown region type: {}".format(type(region)))


def decode_region(data: dict[str, Any] | list[Any] | tuple[Any, ...] | None) -> Region:
    """Decode a region wire payload back into a :class:`~vot.region.Region`.

    The concrete type mirrors what :func:`encode_region` produced -- mask,
    polygon, rectangle or point, or an unknown region for ``None``.

    :raises ValueError: if ``data`` is not a recognised region payload.
    """
    if data is None:
        return Special(SpecialCode.UNKNOWN)
    if isinstance(data, dict) and "mask" in data:
        offset = data["offset"]
        return Mask(np.asarray(data["mask"], dtype=np.uint8),
                    (int(offset[0]), int(offset[1])))
    if isinstance(data, list) and all(
            isinstance(p, (list, tuple)) and len(p) == 2 for p in data):
        return Polygon([(float(px), float(py)) for px, py in data])
    if isinstance(data, (list, tuple)) and len(data) == 4:
        return Rectangle(*(float(v) for v in data))
    if isinstance(data, (list, tuple)) and len(data) == 2:
        return Point(*(float(v) for v in data))
    raise ValueError("Cannot decode region from payload: {!r}".format(data))


def convert_region(region: Region, target: str | None) -> Region:
    """Convert ``region`` to a target shape.

    :param target: One of ``"mask"``, ``"rectangle"``, ``"point"`` or
        ``"polygon"``; ``None`` returns ``region`` unchanged.
    """
    if target is None or is_special(region):
        return region
    target = target.lower()
    if target == "mask":
        return Mask.convert(region)
    if target == "rectangle":
        return Rectangle.convert(region)
    if target == "point":
        return Point.convert(region)
    if target == "polygon":
        return Polygon.convert(region)
    raise ValueError("Unknown target region type: {}".format(target))


def spawn_process(command: str, cwd: str, env: dict[str, str]) -> subprocess.Popen[bytes]:
    """Launch ``command`` as a tracker subprocess with piped stdio.

    On POSIX the command is split with :func:`shlex.split` and run without a shell; on
    Windows the raw string is passed through.

    :param command: The command line to run.
    :param cwd: Working directory for the process.
    :param env: Environment variables for the process.

    :returns: The spawned process."""
    args = command if sys.platform.startswith("win") else shlex.split(command)
    return subprocess.Popen(
        args,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env, bufsize=0, close_fds=False)


def normalize_paths(paths: list[str], tracker: "Tracker") -> list[str]:
    """Normalizes a list of paths relative to the tracker source.

    :param paths: The paths to normalize.
    :param tracker: The tracker whose source directory is the normalization root.

    :returns: The normalized paths."""
    root = os.path.dirname(tracker.source)
    return [normalize_path(path, root) for path in paths]


def encode_rectangle(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Encode a raw ``(x, y, w, h)`` box into the rectangle wire form.

    Convenience for trackers that compute boxes directly; equivalent to
    ``encode_region(Rectangle(*box))``.
    """
    x, y, w, h = box
    return (float(x), float(y), float(w), float(h))


def normalize_new(new: tuple[Any, ...] | list[Any] | None) -> list[Any]:
    """Normalise the per-frame ``new`` argument (``None``, one ``(encoded_region,
    properties)`` pair or a list of pairs) into a list of pairs."""
    if new is None:
        return []
    # A single pair: its second element is a dict.
    if isinstance(new, tuple) and len(new) == 2 and isinstance(new[1], dict):
        return [new]
    if isinstance(new, list):
        return list(new)
    return [new]


def read_frame(frame: str | dict[str, str], channel: str | None = None) -> npt.NDArray[Any]:
    """Load the image for a runtime ``frame`` payload as a BGR ``numpy`` array.

    :param frame: An image path for a single-channel sequence, or a
        ``{channel: path}`` mapping for a multi-channel one.
    :param channel: Channel to load from a multi-channel ``frame``; when omitted a
        colour channel is preferred, falling back to any available one.

    :raises IOError: if the image file cannot be read.
    """
    import cv2

    if isinstance(frame, dict):
        if channel is not None and channel in frame:
            source = frame[channel]
        else:
            source = next((frame[k] for k in ("color", "rgb") if k in frame),
                           next(iter(frame.values())))
    else:
        source = frame

    path = str(source)
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError("Unable to read image: {}".format(path))
    return image
