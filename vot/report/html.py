"""HTML report generation.

:class:`HtmlReport` builds the page of a report and writes it, with the files it refers
to, into a storage. The page is put together from small parts: the styles and scripts
(:class:`Resources`), the media files (:class:`Media`), the filter panel
(:class:`ControlPanel`), the overview tables (:class:`OverviewTable`) and the boxes
around plots and videos (:class:`ItemBox`).
"""

import datetime
import io
import json
import os
from typing import Any, Iterator

import dominate
from dominate.tags import (h1, h2, table, thead, tbody, tr, th, td, div, li, ol, ul, span, style, link,
                           script, video, canvas, a, button, label, input_, meta)
from dominate.util import raw, text
from matplotlib.figure import Figure

from vot import toolkit_version, check_debug, get_logger
from vot.dataset import Sequence
from vot.report import Legend, StyleManager, Table, Plot, Video, VegaSpec
from vot.report.common import format_value, read_resource, merge_repeats
from vot.report.overlay import OverlayVideo
from vot.tracker import Tracker
from vot.utilities import Progress
from vot.utilities.data import Grid
from vot.workspace import Storage

logger = get_logger()

#: A report item that is shown in a box of its own.
Item = Plot | Video | VegaSpec

ORDER_CLASSES = {1: "first", 2: "second", 3: "third"}

REPORT_FILE = "report.html"
TOOLKIT_URL = "https://github.com/votchallenge/toolkit"

STYLES = ("pure.css", "report.css", "controls.css")
SCRIPTS = ("jquery.js", "table.js", "report.js", "controls.js")
OVERLAY_STYLE = "overlay.css"
OVERLAY_SCRIPT = "overlay.js"

#: Vega-Lite is loaded from a CDN (needs network when the report is viewed); the
#: matplotlib twin of a spec is the offline fallback.
VEGA_SCRIPTS = (
    "https://cdn.jsdelivr.net/npm/vega@5",
    "https://cdn.jsdelivr.net/npm/vega-lite@5",
    "https://cdn.jsdelivr.net/npm/vega-embed@6",
)

NO_VIDEO_SUPPORT = "Your browser does not support the video tag."
TABLE_CLASSES = "overview-table pure-table pure-table-horizontal pure-table-striped"


def insert_cell(value: object, order: int | None) -> None:
    """Inserts a cell into the data table."""
    attributes: dict[str, Any] = dict(data_sort_value=order, data_value=value)

    if order in ORDER_CLASSES:
        attributes["cls"] = ORDER_CLASSES[order]

    td(format_value(value), **attributes)


def table_cell(value: object) -> str:
    """Returns the text of a header cell of the data table."""
    if isinstance(value, str):
        return value
    if isinstance(value, Tracker):
        return value.label
    if isinstance(value, Sequence):
        return value.name
    return format_value(value)


def grid_table(data: Grid, rows: list[str], columns: list[str]) -> table:
    """Generates a table from a grid object."""
    assert data.dimensions == 2
    assert data.size(0) == len(rows) and data.size(1) == len(columns)

    with table() as element:
        with thead():
            with tr():
                th()
                for column in columns:
                    th(table_cell(column))

        with tbody():
            for index, row in enumerate(rows):
                with tr():
                    th(table_cell(row))
                    for value in data.row(index):
                        single = isinstance(value, tuple) and len(value) == 1
                        insert_cell(value[0] if single else value, None)

    return element


def insert_svg(figure: Figure) -> None:
    """Inserts a matplotlib figure into the document as inline SVG."""
    buffer = io.StringIO()
    figure.savefig(buffer, format="SVG", bbox_inches="tight", pad_inches=0.01, dpi=200)
    raw(buffer.getvalue())


class Resources:
    """Styles and scripts of the page: inlined, or linked to the files of the package
    when debugging, so that they can be edited without writing the report again."""

    def __init__(self, linked: bool) -> None:
        self._linked = linked

    @staticmethod
    def _url(name: str) -> str:
        return "file://" + os.path.join(os.path.dirname(__file__), name)

    def style(self, name: str) -> None:
        """Adds a style sheet of the package."""
        if self._linked:
            link(rel="stylesheet", href=self._url(name))
            return

        # Raw: escaping would break quotes and ``>`` combinators in the CSS.
        style(raw(read_resource(name)))

    def script(self, name: str) -> None:
        """Adds a script of the package."""
        if self._linked:
            script(type="text/javascript", src=self._url(name))
            return

        with script(type="text/javascript"):
            raw("//<![CDATA[\n" + read_resource(name) + "\n//]]>")

    @staticmethod
    def external(url: str) -> None:
        """Adds a script that the browser loads from the network."""
        script(type="text/javascript", src=url)


class Contents:
    """The sections of a report, and what the page has to know about their items."""

    def __init__(self, sections: dict[str, list[Any]]) -> None:
        self.sections = sections

    def __iter__(self) -> Iterator[Any]:
        for section in self.sections.values():
            yield from section

    def count(self, kind: type) -> int:
        """Number of items of a type."""
        return sum(1 for item in self if isinstance(item, kind))

    def has(self, kind: type) -> bool:
        return self.count(kind) > 0

    @staticmethod
    def kind(item: Item) -> str:
        """The analysis subtype by which the panel groups and filters an item."""
        if item.kind:
            return item.kind
        return "Preview" if isinstance(item, Video) else "Other"

    def kinds(self) -> list[str]:
        """The kinds of the boxed items, in the order of their first appearance."""
        kinds: list[str] = []

        for item in self:
            if isinstance(item, Table):
                continue
            kind = self.kind(item)
            if kind not in kinds:
                kinds.append(kind)

        return kinds

    def static_twins(self) -> set[str]:
        """Identifiers of the plots that share a section with a Vega spec of the same
        identifier. The page shows the live spec and hides the plot by default."""
        twins: set[str] = set()

        for section in self.sections.values():
            live = {item.identifier for item in section if isinstance(item, VegaSpec)}
            twins.update(item.identifier for item in section
                         if isinstance(item, Plot) and item.identifier in live)

        return twins


class Media:
    """Writes the files of plots and videos next to the report and inserts the elements
    that show them."""

    def __init__(self, storage: Storage, videos: int) -> None:
        self._storage = storage
        # Encoding the videos is the slow part of a report.
        self._progress = Progress("Exporting videos", videos) if videos else None
        # Frame videos already written; previews of the same sequence share one file.
        self._written: set[str] = set()

    def insert(self, item: Item) -> None:
        """Inserts a plot, a video or a Vega spec."""
        if isinstance(item, OverlayVideo):
            self._overlay(item)
        elif isinstance(item, Video):
            self._video(item)
        elif isinstance(item, VegaSpec):
            self._vega(item)
        else:
            self._figure(item)

    def close(self) -> None:
        if self._progress is not None:
            self._progress.close()

    def _video_done(self) -> None:
        if self._progress is not None:
            self._progress.relative(1)

    def _save_video(self, item: Video, name: str, fmt: str) -> None:
        with self._storage.write(name, binary=True) as handle:
            item.save(handle, fmt)

    def _video(self, item: Video) -> None:
        fmt = "gif" if item.has_trait("gif") else "mp4"
        name = "%s.%s" % (item.identifier, fmt)

        self._save_video(item, name, fmt)
        self._video_done()

        with video(src=name, controls=True, preload="auto", autoplay=False, loop=False, width="100%", height="100%"):
            raw(NO_VIDEO_SUPPORT)

    def _overlay(self, item: OverlayVideo) -> None:
        """An interactive preview: the frame video, a canvas over it and the script with
        the regions that the page draws."""
        frames = item.source + ".mp4"
        regions = item.identifier + ".overlay.js"

        if frames not in self._written:
            self._save_video(item, frames, "mp4")
            self._written.add(frames)

        # A script, not JSON: a page opened from disk cannot fetch files.
        identifier = json.dumps(item.identifier)
        data = json.dumps(item.overlay(), separators=(",", ":"))
        with self._storage.write(regions) as handle:
            handle.write("votOverlayData(%s, %s);\n" % (identifier, data))

        self._video_done()

        with div(cls="overlay-player", data_overlay=item.identifier, data_source=regions):
            with div(cls="overlay-stage"):
                # No native controls: browser fullscreen would lose the canvas.
                with video(src=frames, preload="none", muted=True, playsinline=True):
                    raw(NO_VIDEO_SUPPORT)
                canvas()
            div(cls="overlay-controls")

    def _vega(self, item: VegaSpec) -> None:
        """Embeds a Vega-Lite spec live and writes it next to the report."""
        spec = json.dumps(item.spec)
        target = "vega_" + item.identifier

        with self._storage.write(item.identifier + ".vl.json") as handle:
            handle.write(spec)

        div(id=target)
        with script(type="text/javascript"):
            raw("vegaEmbed('#%s', %s, {actions: true}).catch(console.error);" % (target, spec))

    @staticmethod
    def _figure(item: Plot) -> None:
        buffer = io.StringIO()
        item.save(buffer, "SVG")
        raw(buffer.getvalue())


class ControlPanel:
    """A sticky panel that doubles as the tracker legend and the visibility filter."""

    def __init__(self, trackers: list[Tracker], legend: Legend, contents: Contents) -> None:
        self._trackers = trackers
        self._legend = legend
        self._kinds = contents.kinds()
        self._has_twins = len(contents.static_twins()) > 0

    def render(self) -> None:
        with div(id="control-panel"):
            with div(cls="cp-bar"):
                span("Filters", cls="cp-title")
                button("»", id="cp-collapse", type="button", title="Collapse the panel")

            with div(cls="cp-content"):
                self._tracker_section()
                self._kind_section()
                if self._has_twins:
                    self._twin_switch()

    @staticmethod
    def _section_head(title: str, group: str) -> None:
        """The title of a section and the links that switch all of its entries."""
        with div(cls="cp-section-head"):
            span(title)
            with span(cls="cp-actions"):
                a("all", data_act="all", data_group=group)
                text(" · ")
                a("none", data_act="none", data_group=group)

    def _tracker_section(self) -> None:
        with div(cls="cp-section"):
            self._section_head("Trackers", "tracker")

            with ul(cls="cp-list cp-trackers"):
                for tracker in self._trackers:
                    with li(data_tracker=self._legend.number(tracker)):
                        with span(cls="cp-swatch"):
                            insert_svg(self._legend.figure(tracker))
                        span(tracker.label, cls="cp-label")

    def _kind_section(self) -> None:
        with div(cls="cp-section"):
            self._section_head("Analyses", "kind")

            with ul(cls="cp-list cp-kinds"):
                for kind in self._kinds:
                    with li(data_kind=kind):
                        span(kind, cls="cp-label")

    @staticmethod
    def _twin_switch() -> None:
        with label(cls="cp-check"):
            input_(type="checkbox", id="cp-mpl-dup")
            text(" Static heatmap duplicates")


class OverviewTable:
    """The table of measures, with a tracker per row."""

    def __init__(self, legend: Legend) -> None:
        self._legend = legend

    def render(self, data: Table) -> None:
        experiments, analyses, measures = data.header

        if len(measures) == 0:
            logger.debug("No measures found, skipping table")
            return

        with table(cls=TABLE_CLASSES):
            with thead():
                with tr():
                    th()
                    for experiment, width in merge_repeats(experiments):
                        th(experiment.identifier, colspan=width)

                with tr():
                    th()
                    for analysis, width in merge_repeats(analyses):
                        th(analysis.title, colspan=width)

                with tr():
                    th("Trackers")
                    for measure, order in zip(measures, data.order):
                        th(measure.abbreviation, data_sort="int" if order else "")

            with tbody():
                for tracker, row in data.data.items():
                    self._row(tracker, row, data.order)

    def _row(self, tracker: Tracker, row: list, orders: list) -> None:
        with tr(data_tracker=tracker.reference):
            with td():
                insert_svg(self._legend.figure(tracker))
                span(tracker.label)

            for value, order in zip(row, orders):
                insert_cell(value, order[tracker] if order is not None else None)


class ItemBox:
    """The collapsible, filterable box around a plot, a video or a spec."""

    def __init__(self, media: Media, contents: Contents) -> None:
        self._media = media
        self._contents = contents
        self._twins = contents.static_twins()

    def _classes(self, item: Item) -> str:
        classes = ["report-item", "video" if isinstance(item, Video) else "plot"]

        if isinstance(item, Plot) and item.identifier in self._twins:
            classes.append("mpl-duplicate")

        return " ".join(classes)

    def render(self, item: Item) -> None:
        with div(cls=self._classes(item), data_kind=self._contents.kind(item), data_identifier=item.identifier):
            with div(cls="item-head"):
                button("×", cls="item-collapse", type="button", title="Hide or show this item")
                span(item.identifier, cls="item-title")

            with div(cls="item-body"):
                self._media.insert(item)


class HtmlReport:
    """Builds the HTML page of a report and writes it, with its media files, to a storage."""

    def __init__(self, trackers: list[Tracker], sequences: list[Sequence], reports: dict[str, list[Any]],
                 storage: Storage, metadata: dict | None = None) -> None:
        self._storage = storage
        self._contents = Contents(reports)
        self._metadata = self._describe(metadata or {}, trackers, sequences)

        legend = StyleManager.default().legend(Tracker)
        media = Media(storage, self._contents.count(Video))

        self._media = media
        self._resources = Resources(linked=check_debug())
        self._panel = ControlPanel(trackers, legend, self._contents)
        self._table = OverviewTable(legend)
        self._box = ItemBox(media, self._contents)

    @staticmethod
    def _describe(metadata: dict, trackers: list[Tracker], sequences: list[Sequence]) -> dict:
        """The metadata listed at the top of the page."""
        metadata["Version"] = toolkit_version()
        metadata["Created"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        metadata["Trackers"] = ", ".join(tracker.label for tracker in trackers)
        metadata.setdefault("Sequences", ", ".join(sequence.name for sequence in sequences))
        return metadata

    def write(self) -> None:
        """Writes the page and the files it refers to."""
        document = dominate.document(title="VOT report")

        with document.head:
            self._head()

        with document:
            self._panel.render()
            with div(id="wrapper"):
                self._title()
                self._index()
                for name, section in self._contents.sections.items():
                    self._section(name, section)
                self._footer()

        self._media.close()

        with self._storage.write(REPORT_FILE) as handle:
            handle.write(document.render())

    def _head(self) -> None:
        resources = self._resources

        meta(charset="utf-8")

        for name in STYLES:
            resources.style(name)
        for name in SCRIPTS:
            resources.script(name)

        if self._contents.has(OverlayVideo):
            resources.style(OVERLAY_STYLE)
            resources.script(OVERLAY_SCRIPT)

        if self._contents.has(VegaSpec):
            for url in VEGA_SCRIPTS:
                resources.external(url)

    def _title(self) -> None:
        h1(self._metadata.get("title", "VOT Report"), cls="title")

        with ul(id="metadata"):
            for key, value in self._metadata.items():
                with li():
                    span(key)
                    text(": " + value)

    def _index(self) -> None:
        with div(id="index"):
            h2("Index")
            with ol():
                for name in self._contents.sections:
                    li(a(name, href="#" + name))

    def _section(self, name: str, items: list[Any]) -> None:
        a(name=name)
        h2(name, cls="section")

        for item in items:
            if isinstance(item, Table):
                self._table.render(item)
            elif isinstance(item, (Plot, Video, VegaSpec)):
                self._box.render(item)
            else:
                logger.warning("Unsupported report item type %s", item)

    @staticmethod
    def _footer() -> None:
        with div(id="footer"):
            text("Generated by ")
            a("VOT toolkit", href=TOOLKIT_URL)
            text(" version %s" % toolkit_version())


def generate_html_document(trackers: list[Tracker], sequences: list[Sequence], reports: dict[str, list[Any]],
                           storage: Storage, metadata: dict | None = None) -> None:
    """Generates an HTML document from the results of the experiments.

    :param trackers: List of trackers.
    :param sequences: List of sequences.
    :param reports: Mapping from section name to a list of report items (Table / Plot / Video).
    :param storage: Storage the document and its files are written to.
    :param metadata: Entries listed at the top of the page.
    """
    HtmlReport(trackers, sequences, reports, storage, metadata).write()
