"""Video report helpers and report element implementations."""

import os
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from attributee import Boolean, Integer, List, String

from vot.dataset import FrameList, Sequence
from vot.dataset.proxy import FrameMapSequence
from vot.region import Point, Region, Special, SpecialCode, calculate_overlap, is_special
from vot.region.io import mask_to_rle
from vot.region.shapes import Mask, Polygon, Rectangle, Shape
from vot.tracker import Tracker
from vot.tracker.results import Trajectory
from vot.experiment.multirun import MultiRunExperiment, Experiment
from vot.experiment.multistart import MultiStartExperiment, find_anchors
from vot.report import ObjectVideo, SeparableReport, StyleManager, Traits, Video
from vot.utilities.draw import Color

# Experiment types whose ``gather`` returns full-length trajectories in sequence coordinates.
_VIDEO_EXPERIMENTS = (MultiRunExperiment, MultiStartExperiment)

# Lower bound for the shared decoded-frame cache; it is sized to the longest previewed sequence.
_IMAGE_CACHE_FRAMES = 512


# Fallback colours for overlay previews (see ``_overlay_colors``): bright for dark
# footage, and no white, which is the groundtruth.
_OVERLAY_COLORS = ("#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#42d4f4", "#f032e6",
                   "#bfef45", "#fabed4", "#dcbeff", "#911eb4", "#469990", "#aaffc3", "#ffd8b1",
                   "#9a6324", "#fffac8")
_OVERLAY_GROUNDTRUTH = "#ffffff"


def _overlay_colors(trackers: list[Tracker], objects: int) -> list[list[str]]:
    """Returns the colour of every object of every tracker in an interactive preview.

    Report colours are used on single-object sequences as long as they are unique per
    tracker; otherwise (many trackers, or several objects) a longer palette is used."""
    if objects == 1:
        manager = StyleManager.default()
        colors = []
        for tracker in trackers:
            color = manager.plot_style(tracker).region_style().get("color")
            if isinstance(color, Color):
                colors.append("#{:02x}{:02x}{:02x}".format(*color.to_int()[:3]))
        if len(colors) == len(trackers) and len(set(colors)) == len(colors) \
                and _OVERLAY_GROUNDTRUTH not in colors:
            return [[color] for color in colors]
    return [[_OVERLAY_COLORS[(position * objects + index) % len(_OVERLAY_COLORS)] for index in range(objects)]
            for position in range(len(trackers))]


def _coordinate(value: float) -> int | float:
    """Rounds a coordinate to 0.1 px; whole numbers become ints to keep the data short."""
    rounded = round(float(value), 1)
    return int(rounded) if rounded == int(rounded) else rounded


def _encode_region(region: Region | None) -> Any:
    """Returns a region in the JSON form the preview page draws.

    ``None`` is no region, a number a special code, ``[x, y, w, h]`` a rectangle,
    ``{"p": [x1, y1, ...]}`` a polygon, ``{"c": [x, y]}`` a point and
    ``{"m": [x, y, w, h], "r": runs}`` a mask with row-wise run lengths inside the box
    (zeros first, see :func:`vot.region.io.mask_to_rle`)."""
    if region is None:
        return None
    if isinstance(region, Special):
        return int(region.code)
    if isinstance(region, Rectangle):
        return [_coordinate(region.x), _coordinate(region.y),
                _coordinate(region.width), _coordinate(region.height)]
    if isinstance(region, Polygon):
        return {"p": [_coordinate(value) for point in region.points() for value in point]}
    if isinstance(region, Mask):
        mask = region.mask
        if mask.size == 0 or not mask.any():
            return {"m": [0, 0, 0, 0], "r": []}
        return {"m": [int(region.offset[0]), int(region.offset[1]), int(mask.shape[1]), int(mask.shape[0])],
                "r": [int(run) for run in mask_to_rle(mask)]}
    if isinstance(region, Point):
        return {"c": [_coordinate(region.x), _coordinate(region.y)]}
    return None


# Per-frame overlap as one character: level 0 (none) to 35 (identical), ``-`` if
# there is nothing to compare.
_OVERLAP_LEVELS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _encode_run(regions: list[Region | None] | None, groundtruth: list[Region | None] | None = None,
                bounds: tuple[int, int] | None = None) -> dict[str, Any] | None:
    """Returns one run trimmed to its first and last region, as ``{"s": first frame,
    "r": regions}``, or ``None`` if it has none. Frames the run never reached (unknown
    state) count as no region.

    With a groundtruth the result also has ``"o"``: the overlap per frame as a string
    of levels (see ``_OVERLAP_LEVELS``), drawn in the timeline of the preview."""
    if regions is None:
        return None
    encoded = [_encode_region(region) for region in regions]
    unknown = int(SpecialCode.UNKNOWN)
    covered = [frame for frame, region in enumerate(encoded)
               if region is not None and not (isinstance(region, int) and region == unknown)]
    if not covered:
        return None
    first, last = covered[0], covered[-1]
    run: dict[str, Any] = {"s": first, "r": encoded[first:last + 1]}
    if groundtruth is not None:
        levels = []
        for frame in range(first, last + 1):
            region, truth = regions[frame], groundtruth[frame] if frame < len(groundtruth) else None
            if isinstance(region, Shape) and isinstance(truth, Shape):
                overlap = calculate_overlap(region, truth, bounds=bounds)
                levels.append(_OVERLAP_LEVELS[int(round(max(0.0, min(1.0, overlap)) * (len(_OVERLAP_LEVELS) - 1)))])
            else:
                levels.append("-")
        run["o"] = "".join(levels)
    return run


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
        self._tracks: list[dict[str, Any]] = []

    @property
    def source(self) -> str:
        """Name of the video file, without the extension."""
        return self._source

    def track(self, group: str, label: str, color: str, runs: list[list[Region | None] | None],
              visible: bool = True, groundtruth: bool = False,
              reference: list[Region | None] | None = None, bounds: tuple[int, int] | None = None) -> None:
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
        self._tracks.append(dict(group=group, label=label, color=color, visible=visible,
                                 groundtruth=groundtruth,
                                 runs=[_encode_run(run, reference, bounds) for run in runs]))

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
        return dict(fps=self._fps, frames=len(self), runs=self._runs,
                    fallback=self._fallback, tracks=self._tracks)


@dataclass(frozen=True, slots=True)
class _PreviewRun:
    """One preview video to generate for a sequence.

    A multistart experiment yields one run per anchor (each trimmed to the frames that
    anchor run covers, in the order the tracker actually ran them); other experiments
    yield a single full-length run.
    """

    suffix: str
    """Identifier/filename suffix that distinguishes this run's video ("" for a single run)."""

    label: str | None
    """Extra text describing the run, appended to the video's overlay label, or ``None``."""

    frames: tuple[int, ...] | None
    """Absolute sequence frame indices the video covers, in play order; ``None`` for the
    whole sequence in natural order. A backward multistart run lists them descending
    (anchor first) so the preview plays in the tracker's run direction."""

    index: int | None
    """Position of the run in ``gather()``'s trajectory list; ``None`` draws every trajectory."""


def _region_bounds(region: Region | None) -> tuple[int, int, int, int] | None:
    """Returns the ``(x1, y1, x2, y2)`` bounding box of a shape region, or ``None`` for
    special / empty regions that have no spatial extent."""
    from vot.region.shapes import Shape
    if not isinstance(region, Shape):
        return None
    try:
        x1, y1, x2, y2 = region.bounds()
    except Exception:
        return None
    return int(x1), int(y1), int(x2), int(y2)


class _LabeledObjectVideo(ObjectVideo):
    """An :class:`ObjectVideo` that draws a title and a ``frame / total`` counter onto every
    frame, and optionally a text label next to each box (see :meth:`set_box_label`)."""

    def __init__(self, identifier: str, frames: FrameList, fps: int = 10, traits: Traits = None,
                 label: str | None = None, abs_frames: list[int] | None = None,
                 image_cache: MutableMapping | None = None, cache_key: str | None = None,
                 legend: bool = False, fill: bool | None = None) -> None:
        super().__init__(identifier, frames, fps=fps, traits=traits)
        self._label = label
        self._fill = fill
        # With a legend, the box labels are listed once in a strip under the frame instead
        # of next to every box, where they overlap when trackers agree.
        self._legend = legend
        self._legend_strip: npt.NDArray[np.uint8] | None = None
        # Region key -> label drawn next to its box.
        self._box_labels: dict[str, str] = {}
        # ``abs_frames[f]`` is the sequence frame shown at video frame ``f``. ``image_cache``
        # is shared by the preview videos of a report and keyed by that index.
        self._abs_frames = abs_frames
        self._image_cache = image_cache
        self._cache_key = cache_key
        # Video frames with a FAILURE or CRASH region, for the running tallies (single-tracker
        # videos only); ``None`` leaves a counter off.
        self._failure_frames: list[int] | None = None
        self._crash_frames: list[int] | None = None
        self._lost_frames: list[int] | None = None
        self._cached_frames: frozenset[int] | None = None

    def _load_image(self, frame: int) -> npt.NDArray[np.uint8]:
        if self._image_cache is None:
            return super()._load_image(frame)
        abs_frame = self._abs_frames[frame] if self._abs_frames is not None else frame
        key = (self._cache_key, abs_frame)
        cached = self._image_cache.get(key)
        if cached is None:
            cached = super()._load_image(frame)
            self._image_cache[key] = cached
        # Drawing happens in place: work on a copy and keep the cached frame clean.
        return cached.copy()

    def set_box_label(self, key: str, text: str) -> None:
        """Register a text label to be drawn next to the bounding box stored under ``key``."""
        self._box_labels[key] = text

    def set_failures(self, frames: list[int]) -> None:
        """Record the video-frame indices at which the tracker failed; :meth:`render` then
        draws a running count of failures up to the current frame."""
        self._failure_frames = sorted(frames)

    def set_crashes(self, frames: list[int]) -> None:
        """Record the video-frame indices at which the tracker process crashed; :meth:`render`
        then draws a running count of crashes up to the current frame, separately from
        tracking failures."""
        self._crash_frames = sorted(frames)

    def set_losses(self, frames: list[int]) -> None:
        """Record video-frame indices where the tracker emitted a zero-pixel Mask;
        :meth:`render` draws a running tally beside failures and crashes."""
        self._lost_frames = sorted(frames)

    def set_cached_frames(self, frames: list[int]) -> None:
        """Record video-frame indices where the realtime runtime replayed a cached
        status. :meth:`render` draws a "cached" badge on each such frame."""
        self._cached_frames = frozenset(frames)

    def _box_label_color(self, key: str) -> tuple[int, int, int]:
        """Returns the RGB colour of region ``key`` so its label matches the drawn box."""
        try:
            from vot.utilities.draw import Color
            color = self._style(key).region_style().get("color")
            if not isinstance(color, Color):
                return (255, 255, 255)
            r, g, b, _ = color.to_int()
            return (r, g, b)
        except Exception:
            return (255, 255, 255)

    def render(self, frame: int) -> npt.NDArray[np.uint8]:
        image = super().render(frame)
        try:
            import cv2
        except ImportError:
            return image

        # The array may be read-only; OpenCV needs a writable copy.
        if not image.flags.writeable:
            image = np.copy(image)
        height, width = image.shape[:2]
        scale = max(0.5, min(width, height) / 720.0)
        thickness = max(1, int(round(2 * scale)))
        font = getattr(cv2, "FONT_HERSHEY_SIMPLEX")

        def _draw(text: str, origin: tuple[int, int], text_scale: float,
                  color: tuple[int, int, int] = (255, 255, 255)) -> None:
            (text_w, text_h), baseline = cv2.getTextSize(text, font, text_scale, thickness)
            x, y = origin
            # Semi-transparent dark plate behind the text so it stays legible on bright frames.
            plate = image.copy()
            cv2.rectangle(plate, (x - 4, y - text_h - 6), (x + text_w + 4, y + baseline + 2), (0, 0, 0), -1)
            cv2.addWeighted(plate, 0.55, image, 0.45, 0, image)
            cv2.putText(image, text, (x, y), font, text_scale, color, thickness, getattr(cv2, "LINE_AA"))

        # Label each region at its box, in the colour of the box.
        box_scale = max(0.4, scale * 0.7)
        for key, text in ({} if self._legend else self._box_labels).items():
            regions = self._regions.get(key)
            if regions is None:
                continue
            bounds = _region_bounds(regions[frame])
            if bounds is None:
                continue
            x1, y1, _, _ = bounds
            (text_w, text_h), _ = cv2.getTextSize(text, font, box_scale, thickness)
            # Clamp the label into the frame; drop it below the box if it would overflow the top.
            label_x = min(max(0, x1), max(0, width - text_w - 8))
            label_y = y1 - 6
            if label_y - text_h < 0:
                label_y = min(y1 + text_h + 8, height - 4)
            _draw(text, (label_x, label_y), box_scale, self._box_label_color(key))

        if self._label:
            _draw(self._label, (12, 12 + int(28 * scale)), scale)

        row_y = 12 + int(28 * scale)
        counter = "{}/{}".format(frame + 1, len(self))
        (counter_w, counter_h), counter_base = cv2.getTextSize(counter, font, scale, thickness)
        _draw(counter, (width - counter_w - 12, row_y), scale)

        # Running failure / crash tallies under the frame counter; red once non-zero.
        tally_y = row_y
        if self._failure_frames is not None:
            failures = sum(1 for f in self._failure_frames if f <= frame)
            tally = "failures: {}".format(failures)
            (tally_w, _), _ = cv2.getTextSize(tally, font, scale, thickness)
            tally_y = tally_y + counter_base + counter_h + 14
            _draw(tally, (width - tally_w - 12, tally_y), scale,
                  (255, 90, 90) if failures else (255, 255, 255))
        if self._crash_frames is not None:
            crashes = sum(1 for f in self._crash_frames if f <= frame)
            tally = "crashes: {}".format(crashes)
            (tally_w, tally_h), tally_base = cv2.getTextSize(tally, font, scale, thickness)
            tally_y = tally_y + tally_base + tally_h + 14
            _draw(tally, (width - tally_w - 12, tally_y), scale,
                  (255, 90, 90) if crashes else (255, 255, 255))
        if self._lost_frames is not None:
            lost = sum(1 for f in self._lost_frames if f <= frame)
            tally = "lost: {}".format(lost)
            (tally_w, tally_h), tally_base = cv2.getTextSize(tally, font, scale, thickness)
            tally_y = tally_y + tally_base + tally_h + 14
            _draw(tally, (width - tally_w - 12, tally_y), scale,
                  (255, 90, 90) if lost else (255, 255, 255))

        # "cached" badge for realtime frames where the previous status was replayed.
        if self._cached_frames is not None and frame in self._cached_frames:
            badge_scale = max(0.4, scale * 0.7)
            _draw("cached", (12, height - 12), badge_scale, (220, 180, 60))

        if self._legend and self._box_labels:
            if self._legend_strip is None or self._legend_strip.shape[1] != width:
                self._legend_strip = self._render_legend(width, box_scale, thickness)
            strip = self._legend_strip
            # The strip is RGB; frames may be grey or RGBA.
            if image.ndim == 2:
                strip = strip.mean(axis=2).astype(np.uint8)
            elif image.shape[2] == 4:
                strip = np.dstack([strip, np.full(strip.shape[:2], 255, dtype=np.uint8)])
            image = np.vstack([image, strip])
        return image

    def _render_legend(self, width: int, text_scale: float, thickness: int) -> npt.NDArray[np.uint8]:
        """Returns the legend strip: every labelled region next to a patch of its colour.

        Entries wrap to further rows. The height is kept even for the H.264 encoders."""
        import cv2

        font = getattr(cv2, "FONT_HERSHEY_SIMPLEX")
        sizes = {key: cv2.getTextSize(text, font, text_scale, thickness)[0]
                 for key, text in self._box_labels.items()}
        text_height = max(size[1] for size in sizes.values())
        patch, gap, margin = text_height, max(4, text_height // 2), 8
        row_height = text_height + 2 * gap

        positions: list[tuple[Any, int, int]] = []
        x, row = margin, 0
        for key, (text_width, _) in sizes.items():
            entry = patch + gap + text_width
            if x > margin and x + entry > width - margin:
                x, row = margin, row + 1
            positions.append((key, x, row))
            x += entry + 3 * gap

        height = (row + 1) * row_height
        height += height % 2
        strip = np.full((height, width, 3), 24, dtype=np.uint8)
        for key, x, row in positions:
            top = row * row_height + gap
            color = self._box_label_color(key)
            cv2.rectangle(strip, (x, top), (x + patch, top + patch), color, -1)
            cv2.putText(strip, self._box_labels[key], (x + patch + gap, top + text_height), font,
                        text_scale, (235, 235, 235), thickness, getattr(cv2, "LINE_AA"))
        return strip

# ``skvideo`` is optional and imported lazily in ``VideoWriterScikitH264``.

# Writer classes that raised in this process; they are not retried for the remaining videos.
_RUNTIME_BROKEN_WRITERS: "set[type]" = set()


class VideoWriter:
    """Abstract interface for writing a stream of rendered frames."""

    def __init__(self, filename: str, fps: int = 30) -> None:
        """Initialize writer target and frame rate."""
        self._filename = filename
        self._fps = fps

    def __call__(self, frame: npt.NDArray[np.uint8]) -> None:
        """Append a frame to the output stream."""
        raise NotImplementedError()

    def close(self) -> None:
        """Finalize and close underlying resources."""
        raise NotImplementedError()


class VideoWriterFFmpeg(VideoWriter):
    """H.264 writer that pipes the frames to the ``ffmpeg`` program.

    First choice for ``.mp4``: plays in every browser and has a constant frame rate,
    which the interactive previews rely on. The program is taken from the search path
    or from the ``imageio-ffmpeg`` package.
    """

    DEFAULT_CRF = 23

    def __init__(self, filename: str, fps: int = 30, crf: int | None = None) -> None:
        """Initialize the writer.

        :param filename: Path to the output file.
        :param fps: Frames per second of the output stream.
        :param crf: Constant rate factor, 0 to 51 (lower is better quality); the encoder
            default if ``None``.
        """
        super().__init__(filename, fps)
        self._crf = self.DEFAULT_CRF if crf is None else crf
        self._process: Any = None
        self._shape: tuple[int, ...] | None = None

    @staticmethod
    def program() -> str | None:
        """Returns the path of the ``ffmpeg`` program, or ``None`` if there is none."""
        import shutil
        found = shutil.which("ffmpeg")
        if found is not None:
            return found
        try:
            import imageio_ffmpeg  # type: ignore[import-not-found]
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def __call__(self, frame: npt.NDArray[np.uint8]) -> None:
        """Append one frame (grey, RGB or RGBA) to the stream."""
        import subprocess

        if self._process is None:
            program = self.program()
            if program is None:
                raise RuntimeError("The ffmpeg program was not found")
            self._shape = frame.shape
            height, width = frame.shape[:2]
            layout = {1: "gray", 3: "rgb24", 4: "rgba"}[1 if frame.ndim == 2 else frame.shape[2]]
            self._process = subprocess.Popen(
                [program, "-loglevel", "error", "-y",
                 "-f", "rawvideo", "-pix_fmt", layout, "-s", "{}x{}".format(width, height),
                 "-r", str(self._fps), "-i", "-",
                 # The encoder needs even sides: pad at the bottom and right, so coordinates stay.
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-c:v", "libx264", "-crf", str(self._crf), "-pix_fmt", "yuv420p",
                 # A key frame every two seconds keeps seeking quick.
                 "-g", str(max(1, int(round(2 * self._fps)))),
                 "-movflags", "+faststart", self._filename],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if frame.shape != self._shape:
            raise ValueError("Frames of a video must have the same size")
        assert self._process.stdin is not None
        try:
            self._process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            # ffmpeg has exited; close() reports its stderr.
            self.close()

    def close(self) -> None:
        """Finish the file and report an ffmpeg error, if any."""
        if self._process is None:
            return
        process, self._process = self._process, None
        _, errors = process.communicate()
        if process.returncode != 0:
            raise RuntimeError("ffmpeg failed: {}".format(errors.decode("utf-8", "replace").strip()))


class VideoWriterScikitH264(VideoWriter):
    """FFmpeg-backed H.264 writer implemented via scikit-video."""

    def __init__(self, filename: str, fps: int = 30) -> None:
        super().__init__(filename, fps)
        # ``Any``: ``skvideo`` has no type stubs.
        self._writer: Any = None

    def _handle(self) -> Any:
        """Create or return the underlying FFmpeg writer handle."""
        try:
            import skvideo.io  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError("The scikit-video package is required for video export.")
        if self._writer is None:
            self._writer = skvideo.io.FFmpegWriter(
                self._filename,
                inputdict={'-r': str(self._fps), '-vcodec': 'libx264'},
            )
        return self._writer

    def __call__(self, frame: npt.NDArray[np.uint8]) -> None:
        """Write a single RGB frame to the H.264 stream."""
        self._handle().writeFrame(frame)

    def close(self) -> None:
        """Close the FFmpeg writer if it was initialized."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class VideoWriterOpenCV(VideoWriter):
    """Video writer that uses OpenCV codecs.

    For ``.mp4`` it prefers ``avc1`` (H.264), which browsers play, and falls back to
    ``mp4v`` if the OpenCV build has no H.264 encoder.
    """

    DEFAULT_CODECS = {
        ".mp4": ("avc1", "mp4v"),
        ".m4v": ("avc1", "mp4v"),
        ".avi": ("xvid", "mjpg"),
        ".mov": ("avc1", "mp4v"),
    }

    def __init__(self, filename: str, fps: int = 30, codec: str | None = None) -> None:
        """Initialize OpenCV writer.

        :param filename: Path to the output file.
        :param fps: Frames per second of the output stream.
        :param codec: Explicit fourcc codec to use. When omitted, codec preference is inferred from the file extension via :data:`DEFAULT_CODECS` and a fallback list is tried in order until ``VideoWriter`` reports the file was opened.
        """
        super().__init__(filename, fps)
        if codec is not None:
            self._codecs: tuple[str, ...] = (codec,)
        else:
            ext = os.path.splitext(filename)[1].lower()
            self._codecs = self.DEFAULT_CODECS.get(ext, ("mp4v",))
        # ``Any``: the cv2 stubs do not type the writer.
        self._writer: Any = None
        self._width: int = 0
        self._height: int = 0

    def __call__(self, frame: npt.NDArray[np.uint8]) -> None:
        """Append one RGB frame to the OpenCV stream."""
        try:
            import cv2
        except ImportError:
            raise ImportError("The OpenCV package is required for video export.")
        if self._writer is None:
            self._height, self._width = frame.shape[:2]
            # ``VideoWriter_fourcc`` is missing from the cv2 stubs.
            fourcc_factory = getattr(cv2, "VideoWriter_fourcc")
            last_codec = None
            for candidate in self._codecs:
                fourcc = fourcc_factory(*candidate.lower())
                writer = cv2.VideoWriter(self._filename, fourcc, self._fps, (self._width, self._height))
                last_codec = candidate
                if writer.isOpened():
                    self._writer = writer
                    break
                writer.release()
            if self._writer is None:
                raise RuntimeError(
                    "OpenCV could not open a VideoWriter for {} with any of {} "
                    "(last tried: {})".format(self._filename, ", ".join(self._codecs), last_codec)
                )
        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        """Release the OpenCV writer if it was initialized."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

class VideoWriterGif(VideoWriter):
    """Pillow-backed writer for animated GIF output."""

    def __init__(self, filename: str, fps: int = 30) -> None:
        super().__init__(filename, fps)
        # ``Any`` because Pillow is imported lazily in ``__call__``.
        self._frames: list[Any] = []

    def __call__(self, frame: npt.NDArray[np.uint8]) -> None:
        """Append one RGB frame to the GIF."""
        from PIL import Image

        self._frames.append(Image.fromarray(frame).convert("RGB"))

    def close(self) -> None:
        """Write all accumulated frames to the animated GIF."""
        if not self._frames:
            return

        self._frames[0].save(
            self._filename,
            format="GIF",
            save_all=True,
            append_images=self._frames[1:],
            duration=max(1, round(1000 / self._fps)),
            loop=0,
            disposal=2,
            optimize=False,
        )
        self._frames = []

class PreviewVideos(SeparableReport):
    """A report that generates video previews for the tracker results."""

    groundtruth = Boolean(default=False, description="If set, the groundtruth is shown with the tracker output.")
    separate = Boolean(default=False, description="If set, each tracker is shown in a separate video.")
    interactive = Boolean(default=False, description="If set, the HTML report stores one video of the plain frames per sequence and its page draws the regions over it, with a switch for every tracker.")
    legend = Boolean(default=True, description="If set, a video shared by several trackers names them in a strip under the frame; otherwise next to every box.")
    fill = Boolean(default=True, description="If set, regions are filled with their colour; unset it to draw outlines only, which keeps small targets visible.")
    crf = Integer(default=VideoWriterFFmpeg.DEFAULT_CRF, val_min=0, val_max=51, description="Constant rate factor of the H.264 encoder when the ffmpeg program writes the videos: a lower value keeps more detail in a larger file.")
    group = Integer(default=0, val_min=0, description="The largest number of trackers drawn in one video; 0 draws all of them in one.")
    interleave = Boolean(default=True, description="If set, the trackers are dealt out to the videos in turn, so that every video mixes trackers from the start and the end of the report order; otherwise every video takes the next trackers in that order.")
    groups = List(List(String()), default=[], description="Tracker identifiers for every video, in place of the split by size. Trackers that are not listed are left out.")

    def _groups(self, trackers: list[Tracker]) -> list[list[Tracker]]:
        """Splits the trackers (in report order) into the sets that share a video.

        ``groups`` lists the sets explicitly. Otherwise ``group`` caps the size of a set and
        the trackers are dealt out in turn (``interleave``) or taken as consecutive runs."""
        if len(self.groups) > 0:
            known: dict[str, Tracker] = {}
            for tracker in trackers:
                known.setdefault(tracker.identifier, tracker)
                known.setdefault(tracker.reference, tracker)
            listed = [[known[name] for name in names if name in known] for names in self.groups]
            return [members for members in listed if members]
        if self.group <= 0 or len(trackers) <= self.group:
            return [list(trackers)]
        count = -(-len(trackers) // self.group)
        if self.interleave:
            return [list(trackers[first::count]) for first in range(count)]
        return [list(trackers[first:first + self.group]) for first in range(0, len(trackers), self.group)]

    def _runs(self, experiment: Experiment, sequence: Sequence) -> list[_PreviewRun]:
        """Return one :class:`_PreviewRun` per preview video for the sequence: one per anchor
        for a multistart experiment (anchor runs overlap and cannot share a video), a single
        full-length run otherwise."""
        if not isinstance(experiment, MultiStartExperiment):
            return [_PreviewRun(suffix="", label=None, frames=None, index=None)]

        forward, backward = find_anchors(sequence, experiment.anchor)
        last = len(sequence) - 1
        runs: list[_PreviewRun] = []
        # Same order as MultiStartExperiment.gather (forward anchors, then backward).
        for anchor in forward:
            # Forward run: plays anchor -> end.
            runs.append(_PreviewRun(
                suffix="_anchor{:08d}_forward".format(anchor),
                label="forward from anchor {}".format(anchor),
                frames=tuple(range(anchor, last + 1)),
                index=len(runs),
            ))
        for anchor in backward:
            # Backward run: plays anchor -> 0, the direction the tracker ran.
            runs.append(_PreviewRun(
                suffix="_anchor{:08d}_backward".format(anchor),
                label="backward from anchor {}".format(anchor),
                frames=tuple(range(anchor, -1, -1)),
                index=len(runs),
            ))
        return runs

    def _populate_video(
        self,
        video: "_LabeledObjectVideo",
        experiment: Experiment,
        trackers: list[Tracker],
        sequence: Sequence,
        run_index: int | None = None,
        abs_frames: list[int] | None = None,
        gather_cache: dict | None = None,
    ) -> None:
        """Draw trajectories for all requested trackers and objects into a video.

        With several trackers in one video each region is labelled with its tracker name;
        a single-tracker video shows running failure and crash counts instead.

        ``run_index`` selects one gathered trajectory (a multistart anchor run); ``None``
        draws all of them. ``abs_frames`` maps video frames to sequence frames.
        ``gather_cache`` memoizes ``experiment.gather`` across the videos of a sequence.
        """

        label_boxes = not self.separate
        frame_count = len(video)
        if abs_frames is None:
            abs_frames = list(range(frame_count))

        # Styles go by position within a video (groundtruth first, then the trackers), so
        # colours are distinct within a video and do not depend on other videos.
        objects = list(sequence.objects())
        if label_boxes:
            for number, obj in enumerate(objects):
                video.style("_groundtruth_" + obj, number)
            number = len(objects)
            for tracker in trackers:
                for obj in objects:
                    video.style(obj + "_" + tracker.identifier, number)
                    number += 1

        if self.groundtruth:
            # Per object: ``Sequence.groundtruth`` raises on multi-object sequences.
            for obj in objects:
                drawn = False
                for frame in range(frame_count):
                    region = sequence.object(obj, abs_frames[frame])
                    if region is None or is_special(region):
                        continue
                    video(frame, "_groundtruth_" + obj, region)
                    drawn = True
                if drawn and label_boxes:
                    video.set_box_label("_groundtruth_" + obj, "groundtruth")

        # ``compatible`` restricts the report to experiments with ``gather``.
        if not isinstance(experiment, _VIDEO_EXPERIMENTS):
            raise TypeError(
                "PreviewVideos requires a MultiRunExperiment or MultiStartExperiment "
                f"but received {type(experiment).__name__}"
            )

        # Single-tracker videos record failure and crash frames for the running tallies.
        failure_frames: set[int] = set()
        crash_frames: set[int] = set()
        lost_frames: set[int] = set()
        cached_frames: set[int] = set()
        is_realtime = getattr(experiment, "realtime", None) is not None

        for tracker in trackers:

            for obj in sequence.objects():
                # ``pad=True`` keeps the list aligned with the anchor order of ``_runs``.
                cache_key = (sequence.name, tracker.identifier, obj)
                if gather_cache is not None and cache_key in gather_cache:
                    trajectories = gather_cache[cache_key]
                else:
                    trajectories = experiment.gather(tracker, sequence, objects=[obj], pad=True)
                    if gather_cache is not None:
                        gather_cache[cache_key] = trajectories

                if len(trajectories) == 0:
                    continue

                if run_index is None:
                    selected = [t for t in trajectories if t is not None]
                elif run_index < len(trajectories) and trajectories[run_index] is not None:
                    selected = [trajectories[run_index]]
                else:
                    selected = []

                key = obj + "_" + tracker.identifier
                drawn = False
                for trajectory in selected:
                    assert isinstance(trajectory, Trajectory)
                    for frame in range(frame_count):
                        abs_idx = abs_frames[frame]
                        region = trajectory.region(abs_idx)
                        is_cached = False
                        if is_realtime:
                            properties = trajectory.properties(abs_idx)
                            time_value = properties.get("time") if isinstance(properties, dict) else None
                            try:
                                elapsed = float(time_value) if time_value is not None else 0.0
                            except (TypeError, ValueError):
                                elapsed = 0.0
                            if elapsed <= 0:
                                is_cached = True
                                cached_frames.add(frame)
                        if is_special(region):
                            if is_special(region, SpecialCode.FAILURE):
                                failure_frames.add(frame)
                            elif is_special(region, SpecialCode.CRASH):
                                crash_frames.add(frame)
                            continue
                        # Skip cached frames: the badge already marks them.
                        if is_cached:
                            continue
                        if isinstance(region, Mask) and (region.mask.size == 0 or int(region.mask.sum()) == 0):
                            lost_frames.add(frame)
                            continue
                        video(frame, key, region)
                        drawn = True

                if drawn and label_boxes:
                    video.set_box_label(key, tracker.identifier)

        if self.separate and failure_frames:
            video.set_failures(sorted(failure_frames))
        if self.separate and crash_frames:
            video.set_crashes(sorted(crash_frames))
        if self.separate and lost_frames:
            video.set_losses(sorted(lost_frames))
        if self.separate and cached_frames:
            video.set_cached_frames(sorted(cached_frames))

    async def generate_video(
        self,
        experiment: Experiment,
        trackers: list[Tracker],
        sequence: Sequence,
        identifier: str | None = None,
        label: str | None = None,
        run_index: int | None = None,
        frames: tuple[int, ...] | None = None,
        image_cache: MutableMapping | None = None,
        gather_cache: dict | None = None,
    ) -> ObjectVideo:
        """Build one preview video for a sequence and a set of trackers.

        :param label: Text overlaid on every frame (top-left). Defaults to the tracker identifier
            when only one tracker is rendered, or the sequence name when multiple trackers are
            stacked into the same video.
        :param run_index: Selects a single multistart anchor run; ``None`` draws all gathered
            trajectories together.
        :param frames: Absolute sequence frame indices to render, in play order; ``None``
            renders the whole sequence in natural order.
        :param image_cache: Shared decoded-frame cache passed to the video.
        :param gather_cache: Shared cache of ``experiment.gather`` results.
        """
        if frames is None:
            abs_frames = list(range(len(sequence)))
        else:
            abs_frames = list(frames)
        # A FrameMapSequence over ``abs_frames`` plays those frames in the given order.
        video_frames = FrameMapSequence(sequence, abs_frames)

        if label is None:
            label = trackers[0].identifier if len(trackers) == 1 else sequence.name
        # Play at the frame rate of the sequence, not the 10 fps default.
        fps_meta = sequence.metadata("fps", 30) or 30
        fps = int(fps_meta) if isinstance(fps_meta, (int, float, str)) else 30
        video = _LabeledObjectVideo(identifier or sequence.identifier, video_frames, fps=fps,
                                    label=label, abs_frames=abs_frames, image_cache=image_cache,
                                    cache_key=sequence.name, legend=self.legend and not self.separate,
                                    fill=None if self.fill else False)
        video.crf = self.crf
        self._populate_video(video, experiment, trackers, sequence,
                             run_index=run_index, abs_frames=abs_frames,
                             gather_cache=gather_cache)

        return video

    async def perexperiment(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence]) -> list[Video]:
        """Generate per-sequence videos, optionally split per tracker; for a multistart
        experiment one video per anchor run."""
        from cachetools import LRUCache

        if self.interactive:
            return [self._overlay_video(experiment, trackers, sequence) for sequence in sequences]

        videos: list[Video] = []
        groups = self._groups(trackers)
        # Shared frame cache, sized to the longest sequence, so that overlapping videos
        # decode each frame once.
        cache_frames = max((len(sequence) for sequence in sequences), default=0)
        image_cache: MutableMapping = LRUCache(maxsize=max(cache_frames, _IMAGE_CACHE_FRAMES))
        # Cache of ``experiment.gather`` results: trajectories are loaded once, not once per anchor.
        gather_cache: dict = {}

        for sequence in sequences:

            for run in self._runs(experiment, sequence):

                # Previews are stored under the experiment, so several compatible
                # experiments in a stack do not overwrite each other's files.
                exp_prefix = experiment.identifier + "/"
                if self.separate:
                    for tracker in trackers:
                        video = await self.generate_video(
                            experiment,
                            [tracker],
                            sequence,
                            identifier="{}{}{}_{}".format(exp_prefix, sequence.identifier, run.suffix, tracker.identifier),
                            label=tracker.identifier if run.label is None
                                else "{} - {}".format(tracker.identifier, run.label),
                            run_index=run.index,
                            frames=run.frames,
                            image_cache=image_cache,
                            gather_cache=gather_cache,
                        )
                        videos.append(video)
                else:
                    for position, members in enumerate(groups):
                        # A single video keeps its old name; several are numbered.
                        suffix = "_group{}".format(position + 1) if len(groups) > 1 else ""
                        video = await self.generate_video(
                            experiment,
                            members,
                            sequence,
                            identifier=exp_prefix + sequence.identifier + run.suffix + suffix,
                            label=None if run.label is None
                                else "{} - {}".format(sequence.name, run.label),
                            run_index=run.index,
                            frames=run.frames,
                            image_cache=image_cache,
                            gather_cache=gather_cache,
                        )
                        videos.append(video)

        return videos

    def _overlay_video(self, experiment: Experiment, trackers: list[Tracker], sequence: Sequence) -> OverlayVideo:
        """Builds the interactive preview of a sequence: its plain frames plus the groundtruth
        and the regions of every tracker in every run (repetitions, or the anchor runs of
        a multistart experiment)."""
        if not isinstance(experiment, _VIDEO_EXPERIMENTS):
            raise TypeError(
                "PreviewVideos requires a MultiRunExperiment or MultiStartExperiment "
                f"but received {type(experiment).__name__}"
            )

        length = len(sequence)
        objects = list(sequence.objects())
        gathered: dict[tuple[int, str], list[Trajectory | None]] = {}
        for position, tracker in enumerate(trackers):
            for obj in objects:
                gathered[(position, obj)] = list(experiment.gather(tracker, sequence, objects=[obj], pad=True))

        # Only offer runs that some tracker has a trajectory for.
        count = max((len(trajectories) for trajectories in gathered.values()), default=0)
        stored = [index for index in range(count)
                  if any(index < len(trajectories) and trajectories[index] is not None
                         for trajectories in gathered.values())]
        if isinstance(experiment, MultiStartExperiment):
            names = [run.label or "" for run in self._runs(experiment, sequence)]
        else:
            names = ["repetition {}".format(index + 1) for index in range(count)]

        # Experiments that do not transform their sequences share the video file.
        if len(experiment.transformers) == 0:
            source = "sequences/" + sequence.identifier
        else:
            source = experiment.identifier + "/" + sequence.identifier + "_frames"

        fps_meta = sequence.metadata("fps", 30) or 30
        fps = int(fps_meta) if isinstance(fps_meta, (int, float, str)) else 30
        video = OverlayVideo(experiment.identifier + "/" + sequence.identifier, sequence, source, fps=fps,
                             runs=[names[index] if index < len(names) else "run {}".format(index + 1)
                                   for index in stored],
                             fallback=not isinstance(experiment, MultiStartExperiment))
        video.crf = self.crf

        truth: dict[str, list[Region | None]] = {}
        for obj in objects:
            regions: list[Region | None] = []
            for frame in range(length):
                region = sequence.object(obj, frame)
                regions.append(None if region is None or is_special(region) else region)
            truth[obj] = regions
            video.track("groundtruth", "groundtruth" if len(objects) == 1 else "groundtruth " + obj,
                        _OVERLAY_GROUNDTRUTH, [regions], visible=self.groundtruth, groundtruth=True)
        size = sequence.size
        bounds = (int(size[0]), int(size[1])) if size is not None and len(size) == 2 else None

        colors = _overlay_colors(trackers, len(objects))
        for position, tracker in enumerate(trackers):
            for index, obj in enumerate(objects):
                trajectories = gathered[(position, obj)]
                runs: list[list[Region | None] | None] = []
                for run in stored:
                    trajectory = trajectories[run] if run < len(trajectories) else None
                    runs.append(None if trajectory is None
                                else [trajectory.region(frame) for frame in range(length)])
                label = tracker.label if len(objects) == 1 else "{} {}".format(tracker.label, obj)
                video.track(tracker.identifier, label, colors[position][index], runs,
                            reference=truth[obj], bounds=bounds)

        return video

    def compatible(self, experiment: Experiment) -> bool:
        """Restrict this report element to experiments that expose gathered trajectories."""
        return isinstance(experiment, _VIDEO_EXPERIMENTS)