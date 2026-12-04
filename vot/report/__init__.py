"""This module contains classes for generating reports and visualizations."""

import typing
import json
import inspect
import threading
import datetime
import collections
import types
import hashlib
from asyncio import Future, wait, ensure_future
from asyncio.futures import wrap_future

import numpy as np
import numpy.typing as npt
import yaml

from matplotlib.figure import Figure
from matplotlib.axes import Axes as PlotAxes
import matplotlib.colors as colors
from typing_extensions import NotRequired

from attributee import Attributee, Object, Nested, String, Callable, Integer, List
from attributee.io import Serializable

from vot import __version__ as version
from vot import get_logger
from vot.dataset import Sequence, FrameList
from vot.dataset.layout import DEFAULT_FPS
from vot.tracker import Tracker
from vot.utilities.draw import Color, ColorLike
from vot.utilities import class_fullname, arg_hash
from vot.utilities import Registry, ObjectResolver

if typing.TYPE_CHECKING:
    from vot.experiment import Experiment
    from vot.workspace import Workspace
    from vot.workspace.storage import Storage
    from vot.analysis import Analysis
    from vot.region import Region
    from vot.utilities.data import Grid

class Table(typing.NamedTuple):
    """A table of measures, one row per tracker."""

    header: list[list[typing.Any]]
    """Three rows of column headers: the experiments, the analyses and the measures."""

    data: dict[Tracker, list[typing.Any]]
    """The values of every tracker, one per column."""

    order: list[dict[Tracker, int | None] | None]
    """The rank of every tracker per column, or ``None`` for a column that is not ranked."""

AxisLimit = float | None
AxisLimits = tuple[AxisLimit, AxisLimit] | None
PlotOutput = str | typing.IO[typing.Any]
VideoOutput = str | typing.IO[bytes]
AxesRect = tuple[float, float, float, float]
Traits = str | list[str] | tuple[str, ...] | None

#: Id of the marks of a tracker in a plot, by its legend number; ``controls.js`` hides them.
TRACKER_GID = "vottracker_%d"


class Element(object):
    """Base class for all report elements."""

    def __init__(self, identifier: str, traits: Traits = None, kind: str | None = None) -> None:
        """Initializes the element.

        :param identifier: The identifier of the element.
        :type identifier: str
        :param traits: The traits of the element.
        :type traits: str, tuple, list
        :param kind: Human-readable analysis subtype, used to group/filter items in the report.
        """
        self._identifier = identifier
        self._kind = kind

        # Normalize trait to a tuple for consistent comparison
        if traits is None:
            self._traits: tuple[str, ...] = ()
        elif isinstance(traits, (list, tuple)):
            self._traits = tuple(traits)
        else:
            self._traits = (traits,)

    @property
    def identifier(self) -> str:
        """Returns the identifier of the element."""
        return self._identifier

    @property
    def kind(self) -> str | None:
        """Returns the analysis subtype used to group/filter the element in the report."""
        return self._kind

    def traits(self) -> tuple[str, ...]:
        """Returns the traits of the element."""
        return self._traits

    def has_trait(self, trait: str) -> bool:
        """Checks if the element has the specified trait."""
        return trait in self._traits

class Plot(Element):
    """Base class for all plots."""

    def __init__(self, identifier: str, xlabel: str | None, ylabel: str | None,
        xlimits: AxisLimits, ylimits: AxisLimits, traits: Traits = None,
        kind: str | None = None) -> None:
        """Initializes the plot.

        :param identifier: The identifier of the plot.
        :param xlabel: Optional label of the x axis (``None`` leaves the axis unlabeled).
        :param ylabel: Optional label of the y axis (``None`` leaves the axis unlabeled).
        :param xlimits: The limits of the x axis.
        :param ylimits: The limits of the y axis.
        :param traits: The traits of the plot.
        :param kind: Human-readable analysis subtype, used to group/filter items in the report.
        """

        super().__init__(identifier, traits, kind)
        self._xlimits = xlimits
        self._ylimits = ylimits

        self._manager = StyleManager.default()

        self._figure, self._axes = self._manager.make_figure(traits)

        if xlabel is not None:
            self._axes.xaxis.set_label_text(xlabel)
        if ylabel is not None:
            self._axes.yaxis.set_label_text(ylabel)

        self._apply_axis_limits()

    @staticmethod
    def _needs_autoscale(limits: AxisLimits) -> bool:
        """Returns true if at least one side of an axis should be auto-scaled."""
        return limits is None or limits[0] is None or limits[1] is None

    def _apply_axis_limit(self, axis: str, limits: AxisLimits) -> None:
        """Apply complete or partial axis limits to a Matplotlib axis."""
        if limits is None:
            return

        lower, upper = limits
        if lower is None and upper is None:
            return

        if axis == "x":
            current_lower, current_upper = self._axes.get_xlim()
            self._axes.set_xlim(
                left=current_lower if lower is None else lower,
                right=current_upper if upper is None else upper,
            )
            if lower is not None and upper is not None:
                self._axes.autoscale(False, axis="x")
        else:
            current_lower, current_upper = self._axes.get_ylim()
            self._axes.set_ylim(
                bottom=current_lower if lower is None else lower,
                top=current_upper if upper is None else upper,
            )
            if lower is not None and upper is not None:
                self._axes.autoscale(False, axis="y")

    def _apply_axis_limits(self) -> None:
        """Apply configured limits while preserving auto-scaling for open bounds."""
        autoscale_x = self._needs_autoscale(self._xlimits)
        autoscale_y = self._needs_autoscale(self._ylimits)

        if autoscale_x:
            self._axes.autoscale(enable=True, axis="x")
        if autoscale_y:
            self._axes.autoscale(enable=True, axis="y")
        if autoscale_x or autoscale_y:
            self._axes.autoscale_view(scalex=autoscale_x, scaley=autoscale_y)

        self._apply_axis_limit("x", self._xlimits)
        self._apply_axis_limit("y", self._ylimits)

    def __call__(self, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the plot."""
        self.draw(key, data)
        self._apply_axis_limits()

    def draw(self, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the plot."""
        raise NotImplementedError
    
    @property
    def axes(self) -> PlotAxes:
        """Returns the axes of the plot."""
        return self._axes

    def save(self, output: PlotOutput, fmt: str) -> None:
        """Saves the plot to a file.

        :param output: The output file.
        :type output: str
        :param fmt: The format of the output file.
        :type fmt: str
        """
        self._figure.savefig(output, format=fmt, bbox_inches='tight', transparent=True)

    def _tracker_style(self, key: typing.Any) -> tuple["PlotStyle", str]:
        """The style of a tracker and the id that ties its marks to its legend entry."""
        style = self._manager.plot_style(key)
        gid = TRACKER_GID % self._manager.legend(key).number(key)
        return style, gid

class Video(Element):
    """Base class for all videos."""

    def __init__(self, identifier: str, frames: FrameList, fps: int = DEFAULT_FPS, traits: Traits = None,
        kind: str | None = None) -> None:
        """Initializes the video object.

        :param identifier: The identifier of the video.
        :type identifier: str
        :param frames: The frames of the video.
        :type frames: FrameList
        :param fps: The frames per second of the video.
        :type fps: int
        :param traits: The traits of the video.
        :type traits: str
        :param kind: Human-readable analysis subtype, used to group/filter items in the report.
        """

        super().__init__(identifier, traits, kind)

        self._frames = frames
        self._fps = fps
        self._manager = StyleManager.default()
        # H.264 constant rate factor for the ffmpeg writer; None leaves it to the writer.
        self.crf: int | None = None

    def __call__(self, frame: int, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the frame."""
        self.draw(frame, key, data)

    def draw(self, frame: int, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the frame."""
        raise NotImplementedError

    def render(self, frame: int) -> npt.NDArray[np.uint8]:
        """Renders the frame and returns it as a NumPy array."""
        raise NotImplementedError

    def _load_image(self, frame: int) -> npt.NDArray[np.uint8]:
        """Loads the source image for the given frame index.

        Separated from :meth:`render` so subclasses can cache decoded frames."""
        image = self._frames.frame(frame).image()
        if image is None:
            raise ValueError(f"Frame {frame} has no image data")
        return image

    def save(self, output: VideoOutput, fmt: str) -> None:
        """Saves the video as mp4, avi or gif, with the first writer backend that works."""
        fmt = fmt.lower()
        import tempfile
        import shutil
        import os
        import importlib
        from .videowriter import VideoWriterFFmpeg, VideoWriterGif, VideoWriterScikitH264, VideoWriterOpenCV
        from . import videowriter as _video

        # Backends in order of preference: H.264 (ffmpeg, then scikit-video), then OpenCV
        # (mp4v). One that is missing or fails is skipped. A backend without a module is an
        # external program.
        supported_mappings: dict[str, list[tuple[type, str | None]]] = {
            "mp4": [
                (VideoWriterFFmpeg, None),
                (VideoWriterScikitH264, "skvideo.io"),
                (VideoWriterOpenCV, "cv2"),
            ],
            "avi": [
                (VideoWriterOpenCV, "cv2"),
            ],
            "gif": [
                (VideoWriterGif, "PIL"),
            ],
        }

        if not fmt in supported_mappings:
            raise ValueError("Unsupported video format: {}".format(fmt))

        candidates: list[type] = []
        missing: list[str] = []
        for candidate, module in supported_mappings[fmt]:
            # Skip backends that already failed in this process.
            if candidate in _video.RUNTIME_BROKEN_WRITERS:
                continue
            if module is None:
                if VideoWriterFFmpeg.program() is None:
                    missing.append("the ffmpeg program")
                    continue
                candidates.append(candidate)
                continue
            try:
                importlib.import_module(module)
            except ImportError:
                missing.append(module)
                continue
            candidates.append(candidate)

        if not candidates:
            raise ImportError(
                "No usable {} writer available. Install one of: {}.".format(
                    fmt, ", ".join(missing) or "a working video backend")
            )

        if isinstance(output, str):
            tempname = output
            output_handle = None
        else:
            fd, tempname = tempfile.mkstemp(prefix="video_", suffix=".{}".format(fmt))
            os.close(fd)
            output_handle = output

        last_error: BaseException | None = None
        try:
            failed_before_success: list[type] = []
            for writer_cls in candidates:
                # Remove a partial file left by an earlier attempt.
                if os.path.exists(tempname):
                    os.remove(tempname)
                if writer_cls is VideoWriterFFmpeg:
                    writer = VideoWriterFFmpeg(tempname, self._fps, crf=self.crf)
                else:
                    writer = writer_cls(tempname, self._fps)
                try:
                    try:
                        for i in range(0, len(self._frames)):
                            writer(self.render(i))
                    finally:
                        writer.close()
                except Exception as exc:
                    last_error = exc
                    failed_before_success.append(writer_cls)
                    get_logger().warning(
                        "Video writer %s failed (%s); trying next backend",
                        writer_cls.__name__, exc,
                    )
                    continue
                last_error = None
                # A backend replaced by a working fallback is broken here; skip it from now on.
                _video.RUNTIME_BROKEN_WRITERS.update(failed_before_success)
                break

            if last_error is not None:
                raise last_error

            if output_handle is None:
                return

            with open(tempname, 'rb') as source:
                shutil.copyfileobj(source, output_handle)
        finally:
            if output_handle is not None and os.path.exists(tempname):
                os.remove(tempname)

    def __len__(self) -> int:
        return len(self._frames)

class VegaSpec(Element):
    """A report item carrying a Vega-Lite specification (a plain ``dict``).

    The HTML backend embeds it live and writes ``<identifier>.vl.json`` next to the
    report. Other backends ignore it; pair it with an equivalent :class:`Plot` for them.
    """

    def __init__(self, identifier: str, spec: dict[str, typing.Any], kind: str | None = None) -> None:
        """:param identifier: Identifier of the item (also the spec file stem).
        :param spec: The Vega-Lite specification as a dictionary.
        :param kind: Human-readable analysis subtype, used to group/filter items in the report."""
        super().__init__(identifier, kind=kind)
        self._spec = spec

    @property
    def spec(self) -> dict[str, typing.Any]:
        """Returns the Vega-Lite specification dictionary."""
        return self._spec

class Coverage:
    """Marker recording which sequences a report drew for an experiment.

    Emitted by report items that narrow the selection of the experiment (e.g. by a name
    pattern), so the document header lists what was rendered. Removed by
    :func:`generate_document` before the report is written.
    """

    def __init__(self, experiment: str, sequences: list[str]) -> None:
        """:param experiment: Identifier of the experiment the sequences belong to.
        :param sequences: Names of the sequences the item actually used."""
        self.experiment = experiment
        self.sequences = list(sequences)

#: An item of a report section: a plot, a video, a table or a Vega-Lite spec, or a
#: :class:`Coverage` marker until :func:`generate_document` collects it.
ReportItem = Element | Table | Coverage

#: The items of one section of a report.
ReportSection = typing.Sequence[ReportItem]

#: The sections of a report by name.
ReportSections = typing.Mapping[str, ReportSection]

class ScatterPlot(Plot):
    """A scatter plot."""

    def draw(self, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the plot."""
        if data is None or len(data) != 2:
            return

        style, gid = self._tracker_style(key)
        self._axes.scatter(data[0], data[1], gid=gid, **style.point_style())

class LinePlot(Plot):
    """A line plot."""

    def draw(self, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the plot."""
        if data is None or len(data) < 1:
            return

        if isinstance(data[0], tuple):
            # Drawing curve
            if len(data[0]) != 2:
                return
            x, y = zip(*data)
        else:
            y = data
            x = range(len(data))

        style, gid = self._tracker_style(key)
        self._axes.plot(x, y, gid=gid, **style.line_style())

class ObjectVideo(Video):
    """A video that draws the region of every key (tracker or groundtruth) on its frames."""

    def __init__(self, identifier: str, frames: FrameList, fps: int = 10, traits: Traits = None) -> None:
        super().__init__(identifier, frames, fps=fps, traits=traits)
        # The region of every key in every frame, or None where it has none.
        self._regions: dict[typing.Hashable, list["Region | None"]] = {}
        # Styles pinned with :meth:`style`; other keys get the next free one.
        self._styles: dict[typing.Any, "PlotStyle"] = {}
        # None keeps the fill of the region style.
        self._fill: bool | None = None

    def style(self, key: typing.Any, number: int) -> None:
        """Pins the style with the given number to ``key``, instead of the next free one."""
        self._styles[key] = typing.cast(StyleFactory, self._manager.plots)(number)

    def _style(self, key: typing.Any) -> "PlotStyle":
        """Returns the style for ``key``."""
        style = self._styles.get(key)
        return style if style is not None else self._manager.plot_style(key)

    def draw(self, frame: int, key: typing.Any, data: typing.Any) -> None:
        """Draws the data on the frame."""
        from vot.region import Region
        assert isinstance(data, Region)

        if not key in self._regions:
            self._regions[key] = [None] * len(self)

        self._regions[key][frame] = data

    def render(self, frame: int) -> npt.NDArray[np.uint8]:
        """Renders the frame and returns it as an array."""
        from vot.utilities.draw import ImageDrawHandle

        assert frame >= 0 and frame < len(self)

        handle = ImageDrawHandle(self._load_image(frame))

        for key, regions in self._regions.items():
            region = regions[frame]
            if region is None:
                continue

            region_style = self._style(key).region_style().copy()
            if self._fill is not None:
                region_style["fill"] = self._fill

            handle.style(**region_style)
            region.draw(handle)

        return handle.array



def generate_serialized(trackers: list[Tracker], sequences: list[Sequence], results: typing.Mapping["Experiment", typing.Mapping[typing.Any, typing.Any]], storage: "Storage", serializer: str, name: str) -> None:
    """Generates a serialized report of the results."""

    from vot.utilities.io import JSONEncoder, YAMLEncoder

    doc: dict[str, typing.Any] = dict()
    doc["toolkit"] = version
    doc["timestamp"] = datetime.datetime.now().isoformat()
    doc["trackers"] = {t.reference : t.describe() for t in trackers}
    doc["sequences"] = {s.name : s.describe() for s in sequences}

    doc["results"] = dict()

    for experiment, analyses in results.items():
        exp: dict[str, typing.Any] = dict(parameters=experiment.dump(), type=class_fullname(experiment))
        # The sequences of the results, in their order: those the experiment selects, as
        # its transformers give them, not every sequence of the dataset.
        exp["sequences"] = [sequence.name for sequence in experiment.transform(experiment.select(sequences))]
        exp["results"] = list(analyses.values())
        doc["results"][experiment.identifier] = exp

    if serializer == "json":
        with storage.write(name + "." + serializer) as handle:
            json.dump(doc, handle, indent=2, cls=JSONEncoder)
    elif serializer == "yaml":
        with storage.write(name + "." + serializer) as handle:
            yaml.dump(doc, handle, Dumper=YAMLEncoder)
    else:
        raise RuntimeError("Unknown serializer")

def configure_axes(figure: Figure, rect: AxesRect | None = None, _: Traits = None) -> PlotAxes:
    """Configures the axes of the plot."""

    axes = PlotAxes(figure, (0.0, 0.0, 1.0, 1.0) if rect is None else rect)

    figure.add_axes(axes)

    return axes

def configure_figure(traits: Traits = None) -> Figure:
    """Configures the figure of the plot."""

    # Normalize traits to a list for consistent comparison
    if traits is None:
        traits = []
    elif isinstance(traits, (str, int)):
        traits = [traits]
    else:
        traits = list(traits)

    args: dict[str, typing.Any] = {}

    if ("ar" in traits):
        args["figsize"] = (5, 5)
    elif ("eao" in traits):
        args["figsize"] = (7, 5)
    elif ("attributes" in traits):
        args["figsize"] = (10, 5)

    return Figure(**args)

#: An ``(r, g, b, a)`` colour with channels from 0 to 1, as Matplotlib takes it.
RGBA = tuple[float, float, float, float]


class LineStyle(typing.TypedDict):
    """Keyword arguments of a line, for Matplotlib's ``plot``."""

    linewidth: float
    c: RGBA


class PointStyle(typing.TypedDict):
    """Keyword arguments of a point, for Matplotlib's ``scatter``."""

    marker: str
    c: list[RGBA]
    s: NotRequired[float]


class RegionStyle(typing.TypedDict):
    """Keyword arguments of a region, for :meth:`DrawHandle.style`."""

    color: ColorLike
    fill: bool


class PlotStyle(object):
    """A style for a plot."""

    def line_style(self, opacity: float = 1.0) -> LineStyle:
        """Returns the style for a line."""
        raise NotImplementedError

    def point_style(self) -> PointStyle:
        """Returns the style for a point."""
        raise NotImplementedError

    def region_style(self) -> RegionStyle:
        """Returns the style for a region, used with DrawHandle."""
        raise NotImplementedError

    def region_color(self) -> Color | None:
        """Returns the colour of the region style, or ``None`` if it is not a :class:`Color`."""
        color = self.region_style().get("color")
        return color if isinstance(color, Color) else None


StyleFactory = typing.Callable[[int], PlotStyle]
AxesFactory = typing.Callable[[Figure, AxesRect | None, Traits], PlotAxes]
FigureFactory = typing.Callable[[Traits], Figure]


def _get_default_colormap() -> colors.Colormap:
    from matplotlib import colormaps
    return colormaps["Set1"].resampled(9)

class DefaultStyle(PlotStyle):
    """The default style for a plot."""

    colormap = _get_default_colormap()
    markers = ["o", "v", "<", ">", "^", "8", "*"]

    def __init__(self, number: int) -> None:
        """Initializes the style.

        :param number: The number of the style.
        :type number: int
        """
        super().__init__()
        self._number = number

    def _color(self) -> Color:
        """Returns this style's colormap entry as a :class:`Color`."""
        return Color.resolve(self.colormap(self._number % self.colormap.N))

    def line_style(self, opacity: float = 1.0) -> LineStyle:
        """Returns the style for a line.

        :param opacity: The opacity of the line.
        :type opacity: float
        """
        color = self._color()
        if opacity < 1:
            color = color.with_alpha(opacity)
        return LineStyle(linewidth=1, c=color.rgba())

    def point_style(self) -> PointStyle:
        """Returns the style for a point."""
        marker = DefaultStyle.markers[self._number % len(DefaultStyle.markers)]
        return PointStyle(marker=marker, c=[self._color().rgba()])

    def region_style(self) -> RegionStyle:
        """Returns the style for a region, used with DrawHandle."""
        return RegionStyle(color=self._color(), fill=True)

class Legend(object):
    """A legend for a plot."""

    def __init__(self, style_factory: StyleFactory = DefaultStyle) -> None:
        """Initializes the legend.

        :param style_factory: The style factory.
        :type style_factory: PlotStyleFactory
        """
        self._mapping: collections.OrderedDict[typing.Hashable, int] = collections.OrderedDict()
        self._counter = 0
        self._style_factory = style_factory

    def _number(self, key: typing.Hashable) -> int:
        """Returns the number for a key."""
        if not key in self._mapping:
            self._mapping[key] = self._counter
            self._counter += 1
        return self._mapping[key]

    def number(self, key: typing.Hashable) -> int:
        """Returns the stable style index assigned to a key (assigning one on first use)."""
        return self._number(key)

    def __getitem__(self, key: typing.Hashable) -> PlotStyle:
        """Returns the style for a key."""
        number = self._number(key)
        return self._style_factory(number)

    def _style(self, number: int) -> PlotStyle:
        """Returns the style for a number."""
        raise NotImplementedError

    def keys(self) -> typing.KeysView[typing.Hashable]:
        """Returns the keys of the legend."""
        return self._mapping.keys()

    def figure(self, key: typing.Hashable) -> Figure:
        """Returns a figure for a key."""
        style = self[key]
        figure = Figure(figsize=(0.1, 0.1))  # TODO: hardcoded
        axes = PlotAxes(figure, (0.0, 0.0, 1.0, 1.0), yticks=[], xticks=[], frame_on=False)
        figure.add_axes(axes)
        axes.patch.set_visible(False)
        marker_style = style.point_style()
        marker_style["s"] = 40 # Reset size
        axes.scatter(0, 0, **marker_style)
        return figure

class StyleManager(Attributee):
    """A manager for styles."""

    plots = Callable(default=DefaultStyle)
    axes = Callable(default=configure_axes)
    figure = Callable(default=configure_figure)

    _context = threading.local()

    def __init__(self, **kwargs: typing.Any) -> None:
        """Initializes a new instance of the StyleManager class."""
        super().__init__(**kwargs)
        self._legends: dict[type, Legend] = dict()

    def __getitem__(self, key: typing.Hashable) -> PlotStyle:
        """Gets the style for the given key."""
        return self.plot_style(key)

    def legend(self, key: typing.Hashable) -> Legend:
        """Gets the legend for a given key."""
        if inspect.isclass(key):
            klass = key
        else:
            klass = type(key)

        if not klass in self._legends:
            self._legends[klass] = Legend(typing.cast(StyleFactory, self.plots))

        return self._legends[klass]

    def plot_style(self, key: typing.Hashable) -> PlotStyle:
        """Gets the plot style for a given key."""
        return self.legend(key)[key]

    def make_axes(self, figure: Figure, rect: AxesRect | None = None, trait: Traits = None) -> PlotAxes:
        """Makes the axes for a given figure."""
        axes_factory = typing.cast(AxesFactory, self.axes)
        return axes_factory(figure, rect, trait)

    def make_figure(self, trait: Traits = None) -> tuple[Figure, PlotAxes]:
        """Makes the figure for a given trait.

        :param trait: The trait for which to make the figure.
        :type trait: str

        :returns: A tuple containing the figure and the axes."""
        figure_factory = typing.cast(FigureFactory, self.figure)
        figure = figure_factory(trait)
        axes = self.make_axes(figure, trait=trait)

        return figure, axes

    def __enter__(self) -> "StyleManager":
        """Enters the context of the style manager."""

        manager = getattr(StyleManager._context, 'style_manager', None)

        if manager == self:
            return self

        StyleManager._context.style_manager = self

        return self

    def __exit__(self, exc_type: type, exc_value: Exception, traceback: types.TracebackType) -> None:
        """Exits the context of the style manager."""
        manager = getattr(StyleManager._context, 'style_manager', None)

        if manager == self:
            StyleManager._context.style_manager = None

    @staticmethod
    def default() -> "StyleManager":
        """Gets the default style manager."""

        manager = getattr(StyleManager._context, 'style_manager', None)
        if manager is None:
            get_logger().info("Creating new style manager", stack_info=True)
            manager = StyleManager()
            StyleManager._context.style_manager = manager

        return manager

class TrackerSorter(Attributee):
    """A sorter for trackers."""

    experiment = String(default=None)
    analysis = String(default=None)
    result = Integer(val_min=0, default=0)

    def __call__(self, experiments: list["Experiment"], trackers: list["Tracker"], sequences: list["Sequence"]) -> list[int]:
        """Sorts the trackers.

        :param experiments: The experiments.
        :type experiments: list[Experiment]
        :param trackers: The trackers.
        :type trackers: list[Tracker]
        :param sequences: The sequences.
        :type sequences: list[Sequence]

        :returns: A list of indices of the trackers in the sorted order."""
        from vot.analysis import AnalysisError

        if self.experiment is None or self.analysis is None:
            return list(range(len(trackers)))

        experiment = next(filter(lambda x: x.identifier == self.experiment, experiments), None)

        if experiment is None:
            raise RuntimeError(f"Experiment not found {self.experiment}")

        analysis = next(filter(lambda x: x.name == self.analysis, experiment.analyses), None)

        if analysis is None:
            raise RuntimeError(f"Analysis not found {self.analysis} in experiment {self.experiment}")

        try:
            sequences = experiment.transform(experiment.select(sequences))
            future = analysis.commit(experiment, trackers, sequences)
            result = future.result()
        except AnalysisError as e:
            raise RuntimeError("Unable to sort trackers", e)

        scores = [x[self.result] for x in result]
        indices = [i[0] for i in sorted(enumerate(scores), reverse=True, key=lambda x: x[1])]

        return indices

class Report(Attributee):
    """A report generator for various reports.

    Base class for all report generators.
    """

    def _unique_identifier(self) -> str:
        """Returns a unique identifier based on type of report and its attributes."""
        attributes = self.dump()
        data = class_fullname(self) + ":" + arg_hash(attributes)
        # Hash the data to generate a unique identifier for the report, return the first 8 characters of the hash

        return hashlib.sha256(data.encode("utf-8")).hexdigest()[:8]

    async def generate(self, experiments: list["Experiment"], trackers: list["Tracker"], sequences: list["Sequence"]) -> ReportSections:
        """Generates the report items of all experiments, grouped into sections."""
        raise NotImplementedError()

    async def process(self, analyses: list["Analysis"], experiment: "Experiment", trackers: list["Tracker"], sequences: list["Sequence"]) -> typing.Iterable[typing.Any]:
        """Select + transform the raw workspace ``sequences`` for ``experiment``, then
        commit the analyses. This is the entry point for callers that hold the raw
        dataset (a :class:`Report` that overrides :meth:`generate`, e.g. the table).

        :class:`SeparableReport` commits via :meth:`_commit` instead: its sequences are
        already selected and transformed.
        """
        sequences = experiment.transform(experiment.select(sequences))
        return await self._commit(analyses, experiment, trackers, sequences)

    async def _commit(self, analyses: list["Analysis"], experiment: "Experiment", trackers: list["Tracker"], sequences: list["Sequence"]) -> typing.Iterable[typing.Any]:
        """Commit analyses on sequences that are already selected and transformed.

        Separate from :meth:`process` so that :class:`SeparableReport` never applies the
        transformers twice.
        """
        futures: list[Future["Grid"]] = []

        for analysis in analyses:
            futures.append(wrap_future(analysis.commit(experiment, trackers, sequences)))

        if len(futures) == 0:
            return {}

        await wait(futures)

        return (future.result() for future in futures)

    async def _single_result(self, analysis: "Analysis", experiment: "Experiment", trackers: list["Tracker"], sequences: list["Sequence"]) -> typing.Any:
        """Run a single analysis and return its sole result, or ``None`` when there was
        nothing to compute. Expects selected and transformed sequences (see :meth:`_commit`).
        """
        analysis_result = await self._commit([analysis], experiment, trackers, sequences)
        if isinstance(analysis_result, dict):
            return None
        return next(iter(analysis_result))

class SeparableReport(Report):
    """A report generator that is separable across experiments.

    Base class for all separable report generators.
    """

    async def perexperiment(self, experiment: "Experiment", trackers: list["Tracker"], sequences: list["Sequence"]) -> ReportSection:
        """Generates the report items of one experiment, given its selected and transformed
        sequences."""
        raise NotImplementedError()

    def compatible(self, experiment: "Experiment") -> bool:
        """Whether the report can be generated for the experiment."""
        raise NotImplementedError()

    async def generate(self, experiments: list["Experiment"], trackers: list["Tracker"], sequences: list["Sequence"]) -> ReportSections:

        futures: list[Future[ReportSection]] = []
        texperiments: list["Experiment"] = []

        for experiment in experiments:

            tsequences = experiment.transform(experiment.select(sequences))

            if self.compatible(experiment):
                futures.append(ensure_future(self.perexperiment(experiment, trackers, tsequences)))
                texperiments.append(experiment)
            else:
                continue

        if len(futures) == 0:
            return {}

        await wait(futures)

        items: dict[str, ReportSection] = dict()

        for experiment, future in zip(texperiments, futures):
            items[experiment.identifier] = future.result()

        return items

report_registry = Registry("report")

class ReportConfiguration(Attributee, Serializable):
    """A configuration for reports."""

    title = String(default="VOT Report", description="The title of the report.")
    style = Nested(StyleManager)
    sort = Nested(TrackerSorter)
    index = List(Object(ObjectResolver(report_registry), subclass=Report), default=[], description="The reports to include.")

def generate_document(workspace: "Workspace", trackers: list[Tracker], format: str, name: str, select_sequences: list[str] | None = None, select_experiments: list[str] | None = None, report: "ReportConfiguration | None" = None) -> None:
    """Generate a report for a one or multiple trackers on an experiment stack and a set
    of sequences.

    :param workspace: The workspace to use for the report.
    :type workspace: Workspace
    :param trackers: The trackers to include in the report.
    :param format: The format of the report.
    :param name: The name of the report.
    """
    import asyncio
    from asyncio import wait

    from vot.analysis import AnalysisProcessor
    from vot.analysis.processor import create_cache, create_executor
    from vot.utilities import Progress
    from vot import config
    from vot.report.common import StackAnalysesTable, StackAnalysesPlots, SequenceSpeedPlots

    def merge_tree(src: ReportSections, dest: dict[str, list[ReportItem]]) -> None:

        for key, value in src.items():
            if not key in dest:        
                dest[key] = list()
            dest[key] += value

    logger = get_logger()

    logger.debug("Worker pool size: %d", config.worker_pool_size)

    cache = create_cache(workspace)

    if report is None:
        report = workspace.report
    
    assert isinstance(report, ReportConfiguration)
        
    index = report.index

    if len(index) == 0:
        # Default report content
        index = [StackAnalysesTable(), StackAnalysesPlots(), SequenceSpeedPlots()]
        
    with report.style:

        stack = workspace.stack
        stack_experiments = stack.experiments
        experiments: list["Experiment"] = list(stack)
        sequences = list(workspace.dataset)
        
        if not select_experiments is None:
            assert isinstance(select_experiments, list)
            experiments = [experiment for name, experiment in stack_experiments.items() if name in select_experiments]
        if not select_sequences is None:
            assert isinstance(select_sequences, list)
            sequences = [sequence for sequence in sequences if sequence.name in select_sequences]

        if len(experiments) == 0:
            logger.warning("No experiments selected")

        if len(sequences) == 0:
            logger.warning("No sequences selected")

        # Fail early, naming what is missing.
        from vot.analysis import require_results, with_sequences
        selection = with_sequences([(experiment, experiment.transform(experiment.select(sequences)))
                                    for experiment in experiments])
        experiments = [experiment for experiment, _ in selection]
        require_results(selection, trackers)

        # Only now, so that the ``finally`` block below shuts it down: the debug executor
        # runs a thread that would keep the process alive after an error.
        executor = create_executor(config.debug_mode)

        # ``asyncio.get_event_loop()`` is deprecated without a running loop: make one for
        # the report and close it in the ``finally`` block.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:

            with AnalysisProcessor(executor, cache) as processor:

                order = report.sort(experiments, trackers, sequences)

                trackers = [trackers[i] for i in order]

                # Query styles so that the order is consistent across all reports
                for tracker in trackers:
                    report.style.plot_style(tracker)

                # Schedule on the loop created above.
                futures = [
                    loop.create_task(r.generate(experiments, trackers, sequences))
                    for r in index
                ]

                progress = Progress("Processing", processor.total)

                def update() -> None:
                    progress.total(processor.total)
                    progress.absolute(processor.total - processor.pending)
                    loop.call_later(1, update)

                update()

                if len(futures) > 0:
                    loop.run_until_complete(wait(futures))

                progress.close()

                reports: dict[str, list[ReportItem]] = dict()

                for future in futures:
                    if future.exception() is not None:
                        # Print stack trace of the exception to the logger
                        logger.error("Error while generating report: %s", future.exception())
                        logger.error("Stack trace:", exc_info=future.exception())
                        raise RuntimeError("Error while generating report: %s" % future.exception())
                    merge_tree(future.result(), reports)

        finally:

            executor.shutdown(wait=True)
            try:
                loop.close()
            finally:
                asyncio.set_event_loop(None)

        report_storage = workspace.storage.substorage("reports").substorage(name)

        def only_plots(reports: ReportSections, storage: "Storage") -> None:
            """Saves the plots of the report, and its videos for formats other than HTML.

            :param reports: The reports to filter.
            """
            for key, section in reports.items():
                for item in section:
                    if isinstance(item, Plot):
                        logger.debug("Saving plot %s", item.identifier)
                        with storage.write(key + "_" + item.identifier + '.pdf', binary=True) as out:
                            item.save(out, "PDF")
                        with storage.write(key + "_" + item.identifier + '.png', binary=True) as out:
                            item.save(out, "PNG")
                    if isinstance(item, Video):
                        # The HTML document embeds its videos; standalone files are only for the
                        # other formats.
                        if format == "html":
                            continue
                        # Overlay previews have no regions drawn in: useless as standalone files.
                        if item.has_trait("overlay"):
                            continue
                        logger.debug("Saving video %s", item.identifier)
                        with storage.write(key + "_" + item.identifier + '.avi', binary=True) as out:
                            item.save(out, "avi")
                        with storage.write(key + "_" + item.identifier + '.gif', binary=True) as out:
                            item.save(out, "gif")

        # Sequence listing in the header: what each experiment contributed. Coverage markers
        # (from items that narrow the selection) are collected and removed here.
        coverage: dict[str, list[str]] = {}
        for section in reports.values():
            kept: list[ReportItem] = []
            for item in section:
                if isinstance(item, Coverage):
                    names = coverage.setdefault(item.experiment, [])
                    names.extend(name for name in item.sequences if name not in names)
                else:
                    kept.append(item)
            section[:] = kept

        # A non-separable report (e.g. the overview table) covers the full selection:
        # no narrowing then.
        has_global_report = any(not isinstance(r, SeparableReport) for r in index)

        def covered_names(experiment: "Experiment") -> list[str] | None:
            """Sequence names this experiment contributed to the report, or None if none."""
            if not has_global_report and experiment.identifier in coverage:
                return coverage[experiment.identifier]
            if has_global_report or experiment.identifier in reports:
                return [sequence.name for sequence in experiment.select(sequences)]
            return None

        sequence_groups: list[str] = []
        sequence_union: list[str] = []
        for experiment in experiments:
            names = covered_names(experiment)
            if not names:
                continue
            sequence_union.extend(name for name in names if name not in sequence_union)
            shown = ", ".join(names) if len(names) <= 3 else "{} … {}".format(names[0], names[-1])
            sequence_groups.append("{}: {} ({})".format(experiment.identifier, len(names), shown))

        metadata = {"stack": stack.title, "title": report.title, "timestamp": datetime.datetime.now().isoformat(), "toolkit": version}
        if sequence_groups:
            metadata["Sequences"] = "{} sequences — {}".format(len(sequence_union), "; ".join(sequence_groups))

        # Prune empty sections
        reports = {key: section for key, section in reports.items() if len(section) > 0}

        if format == "html":
            from .html import generate_html_document
            generate_html_document(trackers, sequences, reports, report_storage, metadata=metadata)
        elif format == "latex":
            from .latex import generate_latex_document
            generate_latex_document(trackers, sequences, reports, report_storage, metadata=metadata)
        elif format == "plots":
            only_plots(reports, report_storage)
        else:
            raise ValueError("Unknown report format %s" % format)
        
from vot.report import common as common
