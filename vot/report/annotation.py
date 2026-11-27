"""Text drawn onto the frames of a preview video: a title, a frame counter, running
tallies of failures, a label at every box or a legend strip under the frame.

:class:`AnnotatedObjectVideo` is the video; :class:`TextPainter`, :class:`Tally` and
:class:`LegendStrip` are the parts it draws with, and :class:`AnnotationStyle` holds
their sizes and colours.
"""

from bisect import bisect_right
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from vot.dataset import FrameList
from vot.region import Region
from vot.region.shapes import Shape
from vot.report import ObjectVideo, Traits
from vot.utilities.draw import Color

Image = npt.NDArray[np.uint8]
RGB = tuple[int, int, int]


@dataclass(frozen=True)
class AnnotationStyle:
    """Sizes and colours of the annotations. Lengths are pixels at text scale 1."""

    reference_side: int = 720           # shorter frame side at which the text scale is 1
    minimum_scale: float = 0.5
    small_scale: float = 0.7            # box labels, badge and legend, relative to the title
    minimum_small_scale: float = 0.4
    stroke: int = 2                     # thickness of the text

    margin: int = 12                    # between the texts and the border of the frame
    first_row: int = 28                 # baseline of the title and the counter, below the margin
    row_gap: int = 14                   # between the rows of tallies

    plate_opacity: float = 0.55         # of the dark plate behind a text
    plate_side: int = 4                 # padding of the plate left and right of the text
    plate_top: int = 6
    plate_bottom: int = 2

    label_lift: int = 6                 # of a box label above its box
    label_drop: int = 8                 # of a box label below the top of its box, if there is no room above
    label_inset: int = 8                # kept free at the right border of the frame
    label_floor: int = 4                # and at the bottom border

    text: RGB = (255, 255, 255)
    alert: RGB = (255, 90, 90)          # a tally that is not zero
    badge: RGB = (220, 180, 60)

    legend_background: int = 24
    legend_text: RGB = (235, 235, 235)
    legend_margin: int = 8
    legend_minimum_gap: int = 4


class TextSize(NamedTuple):
    width: int
    height: int
    baseline: int


def _opencv() -> Any:
    """The OpenCV module, or ``None`` if it is not installed."""
    try:
        import cv2
    except ImportError:
        return None
    return cv2


def region_bounds(region: Region | None) -> tuple[int, int, int, int] | None:
    """Returns the ``(x1, y1, x2, y2)`` bounding box of a shape region, or ``None`` for
    special / empty regions that have no spatial extent."""
    if not isinstance(region, Shape):
        return None

    try:
        x1, y1, x2, y2 = region.bounds()
    except Exception:
        return None

    return int(x1), int(y1), int(x2), int(y2)


class TextPainter:
    """Draws text onto an image, on a dark plate that keeps it legible on bright frames."""

    def __init__(self, cv2: Any, image: Image, style: AnnotationStyle) -> None:
        self._cv2 = cv2
        self._font = getattr(cv2, "FONT_HERSHEY_SIMPLEX")
        self._antialiased = getattr(cv2, "LINE_AA")
        self._style = style

        self.image = image
        self.height, self.width = image.shape[:2]

        self.scale = max(style.minimum_scale, min(self.width, self.height) / style.reference_side)
        self.small_scale = max(style.minimum_small_scale, self.scale * style.small_scale)
        self.thickness = max(1, int(round(style.stroke * self.scale)))

    def measure(self, text: str, scale: float) -> TextSize:
        (width, height), baseline = self._cv2.getTextSize(text, self._font, scale, self.thickness)
        return TextSize(width, height, baseline)

    def write(self, image: Image, text: str, x: int, y: int, scale: float, color: RGB) -> None:
        """Puts a text with its baseline starting at ``(x, y)``, without a plate."""
        self._cv2.putText(image, text, (x, y), self._font, scale, color, self.thickness, self._antialiased)

    def fill(self, image: Image, corner: tuple[int, int], opposite: tuple[int, int], color: RGB) -> None:
        """Fills a rectangle."""
        self._cv2.rectangle(image, corner, opposite, color, -1)

    def draw(self, text: str, x: int, y: int, scale: float, color: RGB | None = None) -> None:
        """Draws a text on a plate, with its baseline starting at ``(x, y)``."""
        style, image = self._style, self.image
        size = self.measure(text, scale)

        corner = (x - style.plate_side, y - size.height - style.plate_top)
        opposite = (x + size.width + style.plate_side, y + size.baseline + style.plate_bottom)
        opacity = style.plate_opacity

        plate = image.copy()
        self.fill(plate, corner, opposite, (0, 0, 0))
        self._cv2.addWeighted(plate, opacity, image, round(1 - opacity, 6), 0, image)

        self.write(image, text, x, y, scale, style.text if color is None else color)


@dataclass
class Tally:
    """A running count of marked frames, e.g. of the failures up to the frame on screen."""
    name: str
    frames: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.frames = sorted(self.frames)

    def count(self, frame: int) -> int:
        """Number of marked frames up to and including ``frame``."""
        return bisect_right(self.frames, frame)

    def text(self, frame: int) -> str:
        return "{}: {}".format(self.name, self.count(frame))


@dataclass(frozen=True)
class LegendEntry:
    label: str
    color: RGB


class LegendStrip:
    """A strip under the frame that names every labelled region next to a patch of its
    colour. Entries wrap to further rows."""

    def __init__(self, entries: list[LegendEntry], style: AnnotationStyle) -> None:
        self._entries = entries
        self._style = style

    def render(self, painter: TextPainter) -> Image:
        """Returns the strip as an RGB image as wide as the frame of the painter."""
        style = self._style
        scale = painter.small_scale
        widths = [painter.measure(entry.label, scale).width for entry in self._entries]
        text_height = max(painter.measure(entry.label, scale).height for entry in self._entries)

        patch = text_height
        gap = max(style.legend_minimum_gap, text_height // 2)
        margin = style.legend_margin
        row_height = text_height + 2 * gap

        # Lay the entries out from the left; one that does not fit starts a new row.
        places: list[tuple[int, int]] = []
        x, row = margin, 0
        for width in widths:
            entry_width = patch + gap + width
            if x > margin and x + entry_width > painter.width - margin:
                x, row = margin, row + 1
            places.append((x, row))
            x += entry_width + 3 * gap

        # The H.264 encoders refuse frames with an odd side.
        height = (row + 1) * row_height
        height += height % 2

        strip = np.full((height, painter.width, 3), style.legend_background, dtype=np.uint8)
        for entry, (x, row) in zip(self._entries, places):
            top = row * row_height + gap
            text_x = x + patch + gap
            text_y = top + text_height

            painter.fill(strip, (x, top), (x + patch, top + patch), entry.color)
            painter.write(strip, entry.label, text_x, text_y, scale, style.legend_text)

        return strip

    @staticmethod
    def like(strip: Image, image: Image) -> Image:
        """The RGB strip with the channels of ``image``, which may be grey or RGBA."""
        if image.ndim == 2:
            return strip.mean(axis=2).astype(np.uint8)

        if image.shape[2] == 4:
            opaque = np.full(strip.shape[:2], 255, dtype=np.uint8)
            return np.dstack([strip, opaque])

        return strip


class AnnotatedObjectVideo(ObjectVideo):
    """An :class:`ObjectVideo` with a title and a ``frame / total`` counter on every frame.

    Regions can be named, either next to their box (:meth:`set_box_label`) or, with
    ``legend``, in a strip under the frame, where the names do not cover each other when
    trackers agree. A video of one tracker can show running tallies of its failures.
    """

    #: The tallies in the order they are drawn in, under the frame counter.
    TALLIES = ("failures", "crashes", "lost")

    def __init__(self, identifier: str, frames: FrameList, fps: int = 10, traits: Traits = None,
                 label: str | None = None, abs_frames: list[int] | None = None,
                 image_cache: MutableMapping | None = None, cache_key: str | None = None,
                 legend: bool = False, fill: bool | None = None,
                 style: AnnotationStyle = AnnotationStyle()) -> None:
        """Creates the video.

        :param label: Title drawn in the top left corner.
        :param abs_frames: The sequence frame shown at every frame of the video.
        :param image_cache: Decoded frames shared by the videos of a report, by
            ``(cache_key, sequence frame)``.
        :param legend: Name the regions in a strip under the frame instead of at their boxes.
        :param fill: Overrides the fill of the region styles, if not ``None``.
        """
        super().__init__(identifier, frames, fps=fps, traits=traits)
        self._label = label
        self._fill = fill
        self._annotation = style

        self._abs_frames = abs_frames
        self._image_cache = image_cache
        self._cache_key = cache_key

        self._legend = legend
        self._legend_strip: Image | None = None
        self._box_labels: dict[str, str] = {}

        self._tallies: dict[str, Tally] = {}
        self._cached_frames: frozenset[int] = frozenset()

    def _load_image(self, frame: int) -> Image:
        if self._image_cache is None:
            return super()._load_image(frame)

        sequence_frame = self._abs_frames[frame] if self._abs_frames is not None else frame
        key = (self._cache_key, sequence_frame)

        cached = self._image_cache.get(key)
        if cached is None:
            cached = super()._load_image(frame)
            self._image_cache[key] = cached

        # Drawing happens in place: work on a copy and keep the cached frame clean.
        return cached.copy()

    def set_box_label(self, key: str, text: str) -> None:
        """Names the regions stored under ``key``."""
        self._box_labels[key] = text

    def set_failures(self, frames: list[int]) -> None:
        """Shows a running count of the given frames, at which the tracker failed."""
        self._tallies["failures"] = Tally("failures", frames)

    def set_crashes(self, frames: list[int]) -> None:
        """Shows a running count of the given frames, at which the tracker process crashed."""
        self._tallies["crashes"] = Tally("crashes", frames)

    def set_losses(self, frames: list[int]) -> None:
        """Shows a running count of the given frames, at which the tracker reported an empty mask."""
        self._tallies["lost"] = Tally("lost", frames)

    def set_cached_frames(self, frames: list[int]) -> None:
        """Marks the frames at which a realtime runtime replayed its previous answer."""
        self._cached_frames = frozenset(frames)

    def _box_label_color(self, key: str) -> RGB:
        """Returns the colour of the regions stored under ``key``."""
        try:
            color = self._style(key).region_style().get("color")
        except Exception:
            return self._annotation.text

        if not isinstance(color, Color):
            return self._annotation.text

        red, green, blue, _ = color.to_int()
        return (red, green, blue)

    def render(self, frame: int) -> Image:
        image = super().render(frame)

        cv2 = _opencv()
        if cv2 is None:
            return image

        # The array may be read-only; OpenCV needs a writable one.
        if not image.flags.writeable:
            image = np.copy(image)

        painter = TextPainter(cv2, image, self._annotation)

        if not self._legend:
            self._draw_box_labels(painter, frame)
        self._draw_title(painter)
        self._draw_counters(painter, frame)
        self._draw_cached_badge(painter, frame)

        if self._legend and self._box_labels:
            return np.vstack([image, self._legend_for(painter)])
        return image

    def _draw_box_labels(self, painter: TextPainter, frame: int) -> None:
        """Names each region at its box, in the colour of the box."""
        style = self._annotation

        for key, text in self._box_labels.items():
            regions = self._regions.get(key)
            bounds = region_bounds(regions[frame]) if regions is not None else None
            if bounds is None:
                continue

            left, top, _, _ = bounds
            size = painter.measure(text, painter.small_scale)

            # Keep the label inside the frame; below the top of the box if there is no room above.
            x = min(max(0, left), max(0, painter.width - size.width - style.label_inset))
            y = top - style.label_lift
            if y - size.height < 0:
                y = min(top + size.height + style.label_drop, painter.height - style.label_floor)

            painter.draw(text, x, y, painter.small_scale, self._box_label_color(key))

    def _first_row(self, painter: TextPainter) -> int:
        """Baseline of the title and the frame counter."""
        return self._annotation.margin + int(self._annotation.first_row * painter.scale)

    def _draw_title(self, painter: TextPainter) -> None:
        if self._label:
            painter.draw(self._label, self._annotation.margin, self._first_row(painter), painter.scale)

    def _draw_counters(self, painter: TextPainter, frame: int) -> None:
        """The frame counter in the top right corner and the tallies under it."""
        style = self._annotation
        y = self._first_row(painter)

        def right_aligned(text: str, color: RGB | None = None) -> TextSize:
            size = painter.measure(text, painter.scale)
            painter.draw(text, painter.width - size.width - style.margin, y, painter.scale, color)
            return size

        size = right_aligned("{}/{}".format(frame + 1, len(self)))

        for name in self.TALLIES:
            tally = self._tallies.get(name)
            if tally is None:
                continue

            y += size.baseline + size.height + style.row_gap
            size = right_aligned(tally.text(frame), style.alert if tally.count(frame) else style.text)

    def _draw_cached_badge(self, painter: TextPainter, frame: int) -> None:
        if frame in self._cached_frames:
            style = self._annotation
            painter.draw("cached", style.margin, painter.height - style.margin, painter.small_scale, style.badge)

    def _legend_for(self, painter: TextPainter) -> Image:
        """The legend strip for the frame of the painter; drawn once and kept."""
        if self._legend_strip is None or self._legend_strip.shape[1] != painter.width:
            entries = [LegendEntry(text, self._box_label_color(key)) for key, text in self._box_labels.items()]
            self._legend_strip = LegendStrip(entries, self._annotation).render(painter)

        return LegendStrip.like(self._legend_strip, painter.image)
