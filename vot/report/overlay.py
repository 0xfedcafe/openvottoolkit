"""Interactive previews: a video of the plain frames of a sequence, with the regions kept
beside it as data that the page of the HTML report draws (``overlay.js``).

One video file then serves any number of trackers, and the reader chooses which of them
are shown.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from vot.dataset import FrameList
from vot.region import Point, Region, Special, SpecialCode, calculate_overlap
from vot.region.io import mask_to_rle
from vot.region.shapes import Mask, Polygon, Rectangle, Shape
from vot.report import StyleManager, Video
from vot.tracker import Tracker
from vot.utilities.draw import Color

Regions = list[Region | None]

GROUNDTRUTH_COLOR = "#ffffff"

#: Colours of the tracks when the colours of the report cannot be used: bright for dark
#: footage, and no white, which is the groundtruth.
PALETTE = ("#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#42d4f4", "#f032e6", "#bfef45",
           "#fabed4", "#dcbeff", "#911eb4", "#469990", "#aaffc3", "#ffd8b1", "#9a6324", "#fffac8")

#: The overlap of a frame is written as one character: a level from ``0`` (none) to
#: ``z`` (identical), or ``-`` if there is nothing to compare.
OVERLAP_LEVELS = "0123456789abcdefghijklmnopqrstuvwxyz"
NO_OVERLAP = "-"


def _hex(color: Color) -> str:
    red, green, blue, _ = color.to_int()
    return "#{:02x}{:02x}{:02x}".format(red, green, blue)


def _report_colors(trackers: list[Tracker]) -> list[str] | None:
    """The colours the trackers have in the tables and plots of the report, or ``None``
    if those do not tell every tracker apart from the others and from the groundtruth."""
    manager = StyleManager.default()
    colors = []

    for tracker in trackers:
        color = manager.plot_style(tracker).region_style().get("color")
        if isinstance(color, Color):
            colors.append(_hex(color))

    complete = len(colors) == len(trackers)
    distinct = len(set(colors)) == len(colors)
    if complete and distinct and GROUNDTRUTH_COLOR not in colors:
        return colors

    return None


def track_colors(trackers: list[Tracker], objects: int) -> list[list[str]]:
    """Returns the colour of every object of every tracker in an interactive preview.

    Report colours are used on single-object sequences as long as they are unique per
    tracker; otherwise (many trackers, or several objects) a longer palette is used."""
    if objects == 1:
        colors = _report_colors(trackers)
        if colors is not None:
            return [[color] for color in colors]

    def palette(position: int, index: int) -> str:
        return PALETTE[(position * objects + index) % len(PALETTE)]

    return [[palette(position, index) for index in range(objects)] for position in range(len(trackers))]


def _coordinate(value: float) -> int | float:
    """Rounds a coordinate to 0.1 px; whole numbers become ints to keep the data short."""
    rounded = round(float(value), 1)
    return int(rounded) if rounded == int(rounded) else rounded


def _encode_mask(region: Mask) -> dict[str, Any]:
    mask = region.mask
    if mask.size == 0 or not mask.any():
        return {"m": [0, 0, 0, 0], "r": []}

    left, top = int(region.offset[0]), int(region.offset[1])
    height, width = int(mask.shape[0]), int(mask.shape[1])
    runs = [int(run) for run in mask_to_rle(mask)]

    return {"m": [left, top, width, height], "r": runs}


def encode_region(region: Region | None) -> Any:
    """Returns a region in the JSON form the preview page draws.

    ``None`` is no region, a number a special code, ``[x, y, w, h]`` a rectangle,
    ``{"p": [x1, y1, ...]}`` a polygon, ``{"c": [x, y]}`` a point and
    ``{"m": [x, y, w, h], "r": runs}`` a mask with row-wise run lengths inside the box
    (zeros first, see :func:`vot.region.io.mask_to_rle`)."""
    if isinstance(region, Special):
        return int(region.code)

    if isinstance(region, Rectangle):
        return [_coordinate(value) for value in (region.x, region.y, region.width, region.height)]

    if isinstance(region, Polygon):
        return {"p": [_coordinate(value) for point in region.points() for value in point]}

    if isinstance(region, Mask):
        return _encode_mask(region)

    if isinstance(region, Point):
        return {"c": [_coordinate(region.x), _coordinate(region.y)]}

    return None


def _covered(encoded: list[Any]) -> tuple[int, int] | None:
    """First and last frame that hold a region. A frame the run never reached holds a
    region of unknown state, which counts as none."""
    unknown = int(SpecialCode.UNKNOWN)

    def reached(region: Any) -> bool:
        return region is not None and not (isinstance(region, int) and region == unknown)

    frames = [frame for frame, region in enumerate(encoded) if reached(region)]
    return (frames[0], frames[-1]) if frames else None


def overlap_level(region: Region | None, truth: Region | None, bounds: tuple[int, int] | None) -> str:
    """The overlap of a region with the groundtruth as one of :data:`OVERLAP_LEVELS`."""
    if not isinstance(region, Shape) or not isinstance(truth, Shape):
        return NO_OVERLAP

    overlap = calculate_overlap(region, truth, bounds=bounds)
    clamped = max(0.0, min(1.0, overlap))
    highest = len(OVERLAP_LEVELS) - 1

    return OVERLAP_LEVELS[int(round(clamped * highest))]


def encode_run(regions: Regions | None, groundtruth: Regions | None = None,
               bounds: tuple[int, int] | None = None) -> dict[str, Any] | None:
    """Returns one run trimmed to its first and last region, as ``{"s": first frame,
    "r": regions}``, or ``None`` if it has none.

    With a groundtruth the result also has ``"o"``: the overlap per frame as a string
    of levels, drawn in the timeline of the preview."""
    if regions is None:
        return None

    encoded = [encode_region(region) for region in regions]
    span = _covered(encoded)
    if span is None:
        return None

    first, last = span
    run: dict[str, Any] = {"s": first, "r": encoded[first:last + 1]}

    if groundtruth is not None:
        frames = range(first, last + 1)
        truths = [groundtruth[frame] if frame < len(groundtruth) else None for frame in frames]
        levels = [overlap_level(regions[frame], truth, bounds) for frame, truth in zip(frames, truths)]
        run["o"] = "".join(levels)

    return run


@dataclass
class OverlayTrack:
    """The regions of one object as given by the groundtruth or by one tracker."""
    group: str                          # tracker identifier or "groundtruth"; switched together
    label: str                          # name in the legend
    color: str                          # "#rrggbb"
    visible: bool                       # shown before the reader chooses
    groundtruth: bool                   # drawn with a dashed line
    runs: list[dict[str, Any] | None]   # encoded regions, once per run

    def describe(self) -> dict[str, Any]:
        return dict(group=self.group, label=self.label, color=self.color, visible=self.visible,
                    groundtruth=self.groundtruth, runs=self.runs)


class OverlayVideo(Video):
    """A video of the plain frames of a sequence, with the regions kept beside it.

    The HTML report writes the frames once and the page draws the regions over the
    video, so one file serves any number of trackers. Other formats skip the element
    (``overlay`` trait)."""

    def __init__(self, identifier: str, frames: FrameList, source: str, fps: int = 30,
                 runs: list[str] | None = None, fallback: bool = False) -> None:
        """Creates the video.

        :param identifier: Identifier of the element; the region data is stored under it.
        :param frames: The frames to show.
        :param source: Name of the video file without the extension; elements with the
            same source share one file.
        :param fps: Frame rate of the video.
        :param runs: Names of the runs, in the order of the lists given to :meth:`track`.
        :param fallback: Draw a track with its first stored run if it has none for the
            chosen run.
        """
        super().__init__(identifier, frames, fps=fps, traits="overlay")
        self._source = source
        self._runs = list(runs) if runs else []
        self._fallback = fallback
        self._tracks: list[OverlayTrack] = []

    @property
    def source(self) -> str:
        """Name of the video file, without the extension."""
        return self._source

    def track(self, group: str, label: str, color: str, runs: list[Regions | None],
              visible: bool = True, groundtruth: bool = False,
              reference: Regions | None = None, bounds: tuple[int, int] | None = None) -> None:
        """Adds the regions of one object, from the groundtruth or from one tracker.

        :param group: Tracker identifier or ``groundtruth``; toggled together in the page.
        :param label: Name shown in the legend.
        :param color: Colour of the regions, as ``#rrggbb``.
        :param runs: Regions per frame, once per run; a single list is used for every run.
        :param visible: Whether the track is shown initially.
        :param groundtruth: Marks the groundtruth, which is drawn dashed.
        :param reference: Groundtruth regions of the object; the per-frame overlap with
            them is stored for the timeline.
        :param bounds: Width and height of the frames, which limit the compared regions.
        """
        encoded = [encode_run(run, reference, bounds) for run in runs]
        self._tracks.append(OverlayTrack(group, label, color, visible, groundtruth, encoded))

    def draw(self, frame: int, key: Any, data: Any) -> None:
        raise NotImplementedError("The regions of an interactive preview are added with track()")

    def render(self, frame: int) -> npt.NDArray[np.uint8]:
        """Returns the plain frame."""
        image = self._frames.frame(frame).image()
        if image is None:
            raise ValueError(f"Frame {frame} has no image data")
        return image

    def overlay(self) -> dict[str, Any]:
        """Returns everything the page needs to draw the regions over the video."""
        tracks = [track.describe() for track in self._tracks]
        return dict(fps=self._fps, frames=len(self), runs=self._runs, fallback=self._fallback, tracks=tracks)
