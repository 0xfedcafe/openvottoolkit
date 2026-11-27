"""Failure heatmaps for supervised experiments: a row per tracker, grouped into category
bands, and a number in every cell.

:class:`FailureHeatmap` is for sequences that sweep one variable, e.g. a size study or a
temporal sub-sampling experiment: a column per sweep value and the mean failure count in
each cell. :class:`FailureRateHeatmap` is for ordinary benchmark sequences: failures per
1000 frames by the size and the motion of the target.

Tracker categories come from the ``meta_category`` field in the tracker registry
(``category`` metadata key); trackers without one fall into an "Other" band. Every
heatmap is emitted twice under one identifier: as a live Vega-Lite spec
(:class:`vot.report.VegaSpec`, also written to ``<id>.vl.json``) and as a static
matplotlib figure (:class:`vot.report.Plot`, for the LaTeX/PDF report). Both are drawn by
:mod:`vot.report.heatgrid`.
"""

import math
import re
from typing import Any

import numpy as np

from attributee import String, Integer, Boolean, Float, List
from matplotlib.figure import Figure

from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.region import Rectangle
from vot.report import SeparableReport, Plot as ReportPlot, PlotOutput, VegaSpec, Coverage
from vot.report.failurerates import Bins, Categories, RateCharts, RateRules, TrackerCounts
from vot.report.heatgrid import Chart, Panel, Scale, figure, vega_spec
from vot.tracker import Tracker

#: Per-tracker heatmap rows, keyed by tracker reference.
HeatmapGrid = dict[str, list[float]]

#: DPI of the heatmap figures in raster formats.
RASTER_DPI = 300

UNCATEGORISED = "Other"


def _region_diagonal(region: Any) -> float | None:
    """Bounding-box diagonal (px) of a region, or None for special/empty regions."""
    if isinstance(region, Rectangle):
        # bounds() rounds to whole pixels: too coarse for tiny objects.
        width, height = float(region.width), float(region.height)
    else:
        try:
            left, top, right, bottom = region.bounds()
        except Exception:
            return None
        width, height = float(right - left), float(bottom - top)

    if width <= 0 and height <= 0:
        return None

    return math.hypot(width, height)


class _FigurePlot(ReportPlot):
    """A :class:`vot.report.Plot` wrapping a pre-built matplotlib figure."""

    def __init__(self, identifier: str, figure: Figure, kind: str | None = None) -> None:
        self._identifier = identifier
        self._kind = kind
        self._figure = figure

    def save(self, output: PlotOutput, fmt: str) -> None:
        """Saves the wrapped figure, keeping the white background (not transparent)."""
        self._figure.savefig(output, format=fmt, bbox_inches="tight", pad_inches=0.05,
                             facecolor="white", dpi=RASTER_DPI)


class _TrackerHeatmap(SeparableReport):
    """What the heatmap reports share: tracker categories, the choice of experiments and
    sequences, and the two forms every heatmap is emitted in."""

    category = String(default="category", description="Tracker metadata key to group rows by.")
    category_order = String(default="", description="Comma-separated category band order; "
                            "categories not listed are appended in first-seen order.")
    sequences = String(default="", description="Regex; only matching sequence names are included.")
    experiments = String(default="", description="Regex; only matching experiment ids are processed.")
    scheme = String(default="viridis", description="Colour scheme for the cells; a name both matplotlib "
                    "and Vega know.")

    def compatible(self, experiment: Experiment) -> bool:
        """Compatible with supervised experiments whose id matches ``experiments``."""
        from vot.experiment.multirun import SupervisedExperiment

        if not isinstance(experiment, SupervisedExperiment):
            return False

        return not self.experiments or re.search(self.experiments, experiment.identifier) is not None

    def _ordered_categories(self, trackers: list[Tracker]) -> Categories:
        """Trackers grouped by category: those named in ``category_order`` first, then
        the rest as first seen. Trackers without a category fall into 'Other'."""
        groups: dict[str, list[Tracker]] = {}
        for tracker in trackers:
            category = str(tracker.metadata(self.category) or UNCATEGORISED)
            groups.setdefault(category, []).append(tracker)

        preferred = [name.strip() for name in self.category_order.split(",") if name.strip()]
        listed = [name for name in preferred if name in groups]
        others = [name for name in groups if name not in preferred]

        return [(name, groups[name]) for name in listed + others]

    def _evaluated(self, experiment: Any, trackers: list[Tracker], sequences: list[Sequence]) -> list[Sequence]:
        """The sequences that match ``sequences`` and that the experiment was run on."""
        pattern = re.compile(self.sequences) if self.sequences else None

        def wanted(sequence: Sequence) -> bool:
            return pattern is None or pattern.search(sequence.name) is not None

        def has_results(sequence: Sequence) -> bool:
            return any(experiment.gather(tracker, sequence) for tracker in trackers)

        return [sequence for sequence in sequences if wanted(sequence) and has_results(sequence)]

    def _pair(self, identifier: str, kind: str, chart: Chart) -> list:
        """A heatmap as its Vega-Lite spec and its matplotlib twin."""
        live = VegaSpec(identifier, vega_spec(chart, self.scheme), kind=kind)
        static = _FigurePlot(identifier, figure(chart, self.scheme), kind=kind)
        return [live, static]


class FailureHeatmap(_TrackerHeatmap):
    """Mean failure and crash counts per sweep value.

    The column of a sequence is derived in one of two ways (``axis``):

    * ``size``: the groundtruth bounding-box diagonal in pixels, e.g. for a size study;
    * ``name``: a number captured from the sequence name with ``pattern``, e.g.
      ``_speedup_(\\d+)x_`` for a temporal sub-sampling experiment.

    Sequences with the same column value are averaged. An experiment yields a failures
    heatmap and, when any tracker crashed, also a crashes heatmap and a robustness
    heatmap (their cell-wise sum).
    """

    axis = String(default="size", description="How to derive the column value of a "
                  "sequence: 'size' (groundtruth diagonal) or 'name' (regex capture).")
    diagonal = String(default="mean", description="Which groundtruth diagonal to use "
                      "when axis='size': mean, init, min or max.")
    pattern = String(default="", description="Regex with one capture group used to read "
                     "the column value from the sequence name when axis='name'.")
    numeric = Boolean(default=True, description="Treat the column value as a number "
                      "(numeric sort and rounded label) rather than a string.")
    axis_title = String(default="", description="X-axis title; defaults from 'axis'.")
    decimals = Integer(default=0, description="Decimal places for the displayed cell value.")

    FAILURES = "Failures (track loss)"
    CRASHES = "Crashes (process)"
    ROBUSTNESS = "Robustness (failures + crashes)"

    def _swept_value(self, sequence: Sequence) -> float | str | None:
        """The value of the swept variable for a sequence, or None if it has none."""
        if self.axis == "name":
            match = re.search(self.pattern, sequence.name) if self.pattern else None
            return match.group(1) if match is not None else None

        diagonals = [_region_diagonal(region) for region in sequence.groundtruth() or []]
        known = [diagonal for diagonal in diagonals if diagonal is not None]
        if not known:
            return None

        if self.diagonal == "init":
            return known[0]
        if self.diagonal == "min":
            return min(known)
        if self.diagonal == "max":
            return max(known)
        return sum(known) / len(known)

    def _column_value(self, sequence: Sequence) -> tuple[float | str, str] | None:
        """Return the (sortkey, label) for a sequence, or None to drop it."""
        raw = self._swept_value(sequence)
        if raw is None:
            return None

        if not self.numeric:
            return str(raw), str(raw)

        # Rounded to the displayed precision: values that print the same share a column.
        value = round(float(raw), self.decimals)
        if self.decimals <= 0:
            return int(value), "%d" % value

        return value, "%.*f" % (self.decimals, value)

    async def perexperiment(self, experiment: Experiment, trackers: list[Tracker],
                            sequences: list[Sequence]) -> list:
        from vot.analysis.failures import CrashCount, FailureCount
        from vot.experiment.multirun import SupervisedExperiment

        assert isinstance(experiment, SupervisedExperiment)

        placed = [(sequence, value) for sequence in self._evaluated(experiment, trackers, sequences)
                  if (value := self._column_value(sequence)) is not None]
        if not placed:
            return []

        kept = [sequence for sequence, _ in placed]
        labels = dict(sorted({key: label for _, (key, label) in placed}.items()))
        keys = list(labels)
        columns = [keys.index(key) for _, (key, _) in placed]

        async def mean_counts(analysis: Any) -> HeatmapGrid | None:
            results = await self._single_result(analysis, experiment, trackers, kept)
            if results is None:
                return None
            return self._column_means(results, trackers, columns, len(keys))

        failures = await mean_counts(FailureCount())
        crashes = await mean_counts(CrashCount())

        # A crash heatmap of zeros would only clutter the report, and robustness would
        # then repeat the failures heatmap.
        if crashes is not None and not any(value for row in crashes.values() for value in row):
            crashes = None

        heatmaps: list[tuple[str, str, HeatmapGrid]] = []
        if failures is not None and crashes is not None:
            robustness = {reference: [failed + crashed for failed, crashed in zip(row, crashes[reference])]
                          for reference, row in failures.items()}
            heatmaps.append(("robustness", self.ROBUSTNESS, robustness))
        if failures is not None:
            heatmaps.append(("failures", self.FAILURES, failures))
        if crashes is not None:
            heatmaps.append(("crashes", self.CRASHES, crashes))

        if not heatmaps:
            return []

        categories = self._ordered_categories(trackers)
        items: list = []
        for metric, label, grid in heatmaps:
            identifier = "%s_heatmap_%s" % (metric, experiment.identifier)
            chart = self._chart(label, categories, list(labels.values()), grid)
            items += self._pair(identifier, "%s heatmap" % label, chart)

        return items + [Coverage(experiment.identifier, [sequence.name for sequence in kept])]

    @staticmethod
    def _column_means(results: Any, trackers: list[Tracker], columns: list[int], count: int) -> HeatmapGrid:
        """Mean count per tracker and column. Columns are averaged, not summed: they
        merge different numbers of sequences."""
        sums = np.zeros((len(trackers), count))

        for row in range(len(trackers)):
            for index, column in enumerate(columns):
                cell = results[row, index]
                if cell is not None:
                    sums[row, column] += float(cell[0])

        population = np.maximum(np.bincount(columns, minlength=count), 1)
        means = sums / population

        return {tracker.reference: means[row].tolist() for row, tracker in enumerate(trackers)}

    def _chart(self, label: str, categories: Categories, columns: list[str], grid: HeatmapGrid) -> Chart:
        """The heatmap of one count, with a band per category."""
        decimals = max(self.decimals, 0)

        panels = []
        for category, members in categories:
            rows = [[round(value, decimals) for value in grid[tracker.reference]] for tracker in members]
            panels.append(Panel(category, [tracker.label for tracker in members], np.array(rows, dtype=float)))

        highest = max([1.0] + [float(panel.values.max()) for panel in panels if panel.values.size])

        if self.axis_title:
            xlabel = self.axis_title
        else:
            xlabel = "Object size - diagonal (px)" if self.axis == "size" else "Sequence value"

        return Chart(
            title="Tracker %s" % label,
            subtitle="Mean count per sequence (darker is better / more stable)",
            columns=columns,
            panels=panels,
            xlabel=xlabel,
            measure=label,
            scale=Scale(0, highest),
            fmt=lambda value: "%.*f" % (decimals, value))


class FailureRateHeatmap(_TrackerHeatmap):
    """Failure rates of a supervised experiment by the size and the motion of the target.

    Unlike :class:`FailureHeatmap` this needs no sweep sequences: every failure is
    attributed to the state of the target in the frame where it happened
    (:class:`vot.analysis.failures.FailureStates`) and shown as failures per 1000
    evaluated frames (tracked + failed) in that state.

    Up to four heatmaps per experiment, one row per tracker in category bands:

    * failure rate by target size (diagonal of the groundtruth box, pixels);
    * failure rate by target motion (largest shift of the box centre per frame over the
      last ``window`` frames, as a fraction of the diagonal);
    * failure rate by size and motion, one panel per tracker category (``joint``);
    * the share of start attempts that crashed, by target size (only if some cell is
      above zero).

    Cells without a rate:

    * *cannot start*: at least ``cannot_start`` of the start attempts at this size
      crashed. In a category panel such a tracker is left out of the row, and the row
      is marked if no tracker is left.
    * *too little data*: fewer than ``minimum`` evaluated frames per tracker.

    Leading and trailing columns (or rows) with less than ``filled`` of their cells
    filled are not drawn. Failures with the target out of view are left out; the
    subtitle gives their share. The charts are built by
    :class:`vot.report.failurerates.RateCharts`.
    """

    size_bins = List(Float(val_min=0), default=[4, 6, 8, 10, 12, 16, 20, 28, 40, 60],
                     description="Edges of the size bins: diagonal of the target in pixels, ascending.")
    motion_bins = List(Float(val_min=0), default=[0.02, 0.05, 0.1, 0.2, 0.4, 0.8], description="Edges of the "
                       "motion bins: shift per frame as a fraction of the diagonal, ascending.")
    window = Integer(default=5, val_min=1, description="Frames over which the largest shift is taken.")
    joint = Boolean(default=True, description="Also draw the failure rate by size and motion per tracker category.")
    joint_size_bins = List(Float(val_min=0), default=[6, 8, 12, 20, 40], description="Edges of the size rows of the "
                           "size-by-motion heatmap; each has to be one of size_bins.")
    minimum = Integer(default=1000, val_min=1, description="Evaluated frames (per tracker) a cell needs to show "
                      "a rate.")
    attempts = Integer(default=30, val_min=1, description="Start attempts a cell needs to show a crash share, "
                       "and to mark a tracker as unable to start.")
    cannot_start = Float(default=0.9, val_min=0, val_max=1, description="Share of crashed start attempts from which "
                         "a tracker counts as unable to start at a size.")
    filled = Float(default=0.25, val_min=0, val_max=1, description="Share of its cells a column or row needs to hold "
                   "something to be drawn.")

    RATES = "Failure rate heatmap"
    CRASHES = "Crash rate heatmap"

    def _bins(self) -> Bins:
        return Bins(size=[float(edge) for edge in self.size_bins],
                    motion=[float(edge) for edge in self.motion_bins],
                    joint_size=[float(edge) for edge in self.joint_size_bins])

    def _rules(self) -> RateRules:
        return RateRules(minimum=self.minimum, attempts=self.attempts, cannot_start=self.cannot_start)

    async def perexperiment(self, experiment: Experiment, trackers: list[Tracker],
                            sequences: list[Sequence]) -> list:
        from vot.analysis.failures import FailureStates
        from vot.experiment.multirun import SupervisedExperiment

        assert isinstance(experiment, SupervisedExperiment)

        kept = self._evaluated(experiment, trackers, sequences)
        if not kept:
            return []

        bins = self._bins()
        analysis = FailureStates(size_bins=bins.size, motion_bins=bins.motion, window=self.window)
        results = await self._single_result(analysis, experiment, trackers, kept)
        if results is None:
            return []

        sizes, motions = len(bins.size) + 1, len(bins.motion) + 1
        counts = {}
        for row, tracker in enumerate(trackers):
            per_sequence = [results[row, column] for column in range(len(kept))]
            counts[tracker.reference] = TrackerCounts.summed(per_sequence, sizes, motions)

        items = self._items(experiment.identifier, self._ordered_categories(trackers), counts, len(kept))
        coverage = Coverage(experiment.identifier, [sequence.name for sequence in kept])
        return items + [coverage]

    def _items(self, experiment: str, categories: Categories, counts: dict[str, TrackerCounts],
               sequences: int) -> list:
        """All heatmaps of an experiment, each as a Vega-Lite spec plus its matplotlib twin."""
        charts = RateCharts(categories, counts, self._bins(), self._rules(), self.filled, self.window, sequences)

        heatmaps = [("failure_rate_size", self.RATES, charts.by_size()),
                    ("failure_rate_motion", self.RATES, charts.by_motion())]
        if self.joint:
            heatmaps.append(("failure_rate_size_motion", self.RATES, charts.by_size_and_motion()))

        crashes = charts.crashes()
        if crashes is not None:
            heatmaps.append(("crash_rate_size", self.CRASHES, crashes))

        items: list = []
        for name, kind, chart in heatmaps:
            items += self._pair("%s_%s" % (name, experiment), kind, chart)
        return items
