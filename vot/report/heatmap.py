"""Failure / crash heatmaps for supervised experiments.

Lays the raw per-(tracker, sequence) failure and crash counts out as a heatmap: one
row per tracker (grouped into category bands), one column per sweep value and the
count in each cell, where the AR table only gives a mean over sequences.

The column axis is derived per sequence in one of two ways (``axis`` option):

  * ``size`` -- the groundtruth bounding-box diagonal (pixels), e.g. the size study,
  * ``name`` -- a number captured from the sequence name with ``pattern``, e.g.
    ``_speedup_(\\d+)x_`` for the temporal sub-sampling experiment.

Sequences mapping to the same column value are averaged. Tracker categories come from
the ``meta_category`` field in the tracker registry (``category`` metadata key);
trackers without one fall into an "Other" band.

Each compatible experiment yields a failures heatmap and, when any tracker crashed,
also a crashes heatmap and a robustness heatmap (their cell-wise sum). Every heatmap
is emitted twice: as a live Vega-Lite spec (:class:`vot.report.VegaSpec`, also written
to ``<id>.vl.json``) and as a static matplotlib figure (:class:`vot.report.Plot`, for
the LaTeX/PDF report).

:class:`FailureRateHeatmap` is the counterpart for ordinary benchmark sequences (no
sweep needed): failures per 1000 frames by target size and motion, see
:class:`vot.analysis.failures.FailureStates`.
"""

import json
import os
import re
import math
from typing import Any, Callable, NamedTuple

import numpy as np
import numpy.typing as npt

from attributee import String, Integer, Boolean, Float, List

from vot.experiment import Experiment
from vot.dataset import Sequence
from matplotlib.figure import Figure

from vot.region import Rectangle
from vot.tracker import Tracker
from vot.report import SeparableReport, Plot as ReportPlot, PlotOutput, VegaSpec, Coverage

#: Trackers grouped into ordered category bands: ``(category, trackers)``.
Categories = list[tuple[str, list[Tracker]]]
#: Per-tracker heatmap rows, keyed by tracker reference.
HeatmapGrid = dict[str, list[float]]


# Metric name -> (analysis class import path attribute, human label, vega title noun)
_METRICS = [
    ("failures", "FailureCount", "Failures (track loss)"),
    ("crashes", "CrashCount", "Crashes (process)"),
]

_ROBUSTNESS_LABEL = "Robustness (failures + crashes)"


def _region_diagonal(region: Any) -> float | None:
    """Bounding-box diagonal (px) of a region, or None for special/empty regions."""
    if isinstance(region, Rectangle):
        # bounds() rounds to whole pixels: too coarse for tiny objects.
        w, h = float(region.width), float(region.height)
    else:
        try:
            x1, y1, x2, y2 = region.bounds()
        except Exception:
            return None
        w, h = float(x2 - x1), float(y2 - y1)
    if w <= 0 and h <= 0:
        return None
    return math.hypot(w, h)


def _ordered_categories(trackers: list["Tracker"], key: str, preferred_order: str) -> Categories:
    """Group trackers by metadata ``key`` into ``(category, [trackers])``: categories in
    ``preferred_order`` (comma-separated) first, then the rest as first seen."""
    order: list[str] = []
    groups: dict[str, list[Tracker]] = {}
    for tracker in trackers:
        cat = str(tracker.metadata(key) or "Other")
        if cat not in groups:
            groups[cat] = []
            order.append(cat)
        groups[cat].append(tracker)

    if preferred_order:
        preferred = [c.strip() for c in preferred_order.split(",") if c.strip()]
        order = [c for c in preferred if c in groups] + [c for c in order if c not in preferred]
    return [(cat, groups[cat]) for cat in order]


class FailureHeatmap(SeparableReport):
    """Per-(tracker, sweep-value) failure and crash heatmaps, grouped by category."""

    axis = String(default="size", description="How to derive the column value of a "
                  "sequence: 'size' (groundtruth diagonal) or 'name' (regex capture).")
    diagonal = String(default="mean", description="Which groundtruth diagonal to use "
                      "when axis='size': mean, init, min or max.")
    pattern = String(default="", description="Regex with one capture group used to read "
                     "the column value from the sequence name when axis='name'.")
    numeric = Boolean(default=True, description="Treat the column value as a number "
                      "(numeric sort and rounded label) rather than a string.")
    axis_title = String(default="", description="X-axis title; defaults from 'axis'.")
    category = String(default="category", description="Tracker metadata key to group rows by.")
    category_order = String(default="", description="Comma-separated category band order; "
                            "categories not listed are appended in first-seen order.")
    sequences = String(default="", description="Regex; only matching sequence names are included.")
    experiments = String(default="", description="Regex; only matching experiment ids are processed.")
    decimals = Integer(default=0, description="Decimal places for the displayed cell value.")
    scheme = String(default="viridis", description="Vega-Lite colour scheme for the cells.")

    def compatible(self, experiment: Experiment) -> bool:
        """Compatible with supervised experiments whose id matches ``experiments``."""
        from vot.experiment.multirun import SupervisedExperiment
        if not isinstance(experiment, SupervisedExperiment):
            return False
        if self.experiments and not re.search(self.experiments, experiment.identifier):
            return False
        return True

    # -- column-value derivation ------------------------------------------------

    def _column_value(self, sequence: "Sequence") -> tuple[float | str, str] | None:
        """Return the (sortkey, label) for a sequence, or None to drop it."""
        if self.axis == "name":
            if not self.pattern:
                return None
            m = re.search(self.pattern, sequence.name)
            if not m:
                return None
            raw = m.group(1)
        else:  # size
            groundtruth = sequence.groundtruth()
            if groundtruth is None:
                # Cannot happen for a supervised experiment; the accessor is typed as optional.
                return None
            diags = [d for d in (_region_diagonal(r) for r in groundtruth) if d is not None]
            if not diags:
                return None
            if self.diagonal == "init":
                raw = diags[0]
            elif self.diagonal == "min":
                raw = min(diags)
            elif self.diagonal == "max":
                raw = max(diags)
            else:
                raw = sum(diags) / len(diags)

        if self.numeric:
            # Rounded to the displayed precision: values that print the same share a column.
            value = round(float(raw), self.decimals)
            if self.decimals <= 0:
                value = int(value)
                label = "%d" % value
            else:
                label = "%.*f" % (self.decimals, value)
            return value, label
        return str(raw), str(raw)

    # -- grid assembly ----------------------------------------------------------

    def _ordered_categories(self, trackers: list["Tracker"]) -> Categories:
        """List of (category, [trackers]); honours ``category_order`` then first-seen.

        Uncategorised trackers fall into 'Other'.
        """
        return _ordered_categories(trackers, self.category, self.category_order)

    async def perexperiment(self, experiment: "Experiment", trackers: list["Tracker"],
                            sequences: list["Sequence"]) -> list:
        from vot.analysis import failures as failures_module
        from vot.experiment.multirun import SupervisedExperiment

        # ``compatible`` admits supervised experiments only.
        assert isinstance(experiment, SupervisedExperiment)

        # Restrict and map sequences to column values.
        seq_pattern = re.compile(self.sequences) if self.sequences else None
        columns: dict[Any, str] = {}          # sortkey -> label
        seq_column: dict[str, Any] = {}        # sequence name -> sortkey
        kept_sequences: list[Sequence] = []
        for sequence in sequences:
            if seq_pattern is not None and not seq_pattern.search(sequence.name):
                continue
            # Skip sequences this experiment was not evaluated on.
            if not any(experiment.gather(tracker, sequence) for tracker in trackers):
                continue
            cv = self._column_value(sequence)
            if cv is None:
                continue
            sortkey, label = cv
            columns[sortkey] = label
            seq_column[sequence.name] = sortkey
            kept_sequences.append(sequence)

        if not kept_sequences or not columns:
            return []

        column_keys = sorted(columns.keys())
        column_labels = [columns[k] for k in column_keys]
        col_index = {k: i for i, k in enumerate(column_keys)}
        # Averaged, not summed: columns merge different numbers of sequences.
        col_population = [0] * len(column_keys)
        for sequence in kept_sequences:
            col_population[col_index[seq_column[sequence.name]]] += 1
        categories = self._ordered_categories(trackers)

        grids: dict[str, HeatmapGrid] = {}
        labels: dict[str, str] = {}
        for metric, analysis_name, metric_label in _METRICS:
            analysis = getattr(failures_module, analysis_name)()
            results = await self._single_result(analysis, experiment, trackers, kept_sequences)
            if results is None:
                continue

            # tracker reference -> [per-column mean count]
            grid: HeatmapGrid = {
                t.reference: [0.0] * len(column_keys) for t in trackers
            }
            for ti, tracker in enumerate(trackers):
                row = grid[tracker.reference]
                for si, sequence in enumerate(kept_sequences):
                    cell = results[ti, si]
                    if cell is None:
                        continue
                    row[col_index[seq_column[sequence.name]]] += float(cell[0])
                for ci, population in enumerate(col_population):
                    if population > 1:
                        row[ci] /= population

            grids[metric] = grid
            labels[metric] = metric_label

        failures = grids.get("failures")
        crashes = grids.get("crashes")
        # An all-zero crash heatmap would only clutter the report, and robustness
        # would then repeat the failures heatmap.
        has_crashes = crashes is not None and any(value for row in crashes.values() for value in row)

        layout: list[tuple[str, str, HeatmapGrid]] = []
        if failures is not None and crashes is not None and has_crashes:
            # Both grids average the same sequences per column, so they add cell by cell.
            robustness = {reference: [f + c for f, c in zip(failures[reference], crashes[reference])]
                          for reference in failures}
            layout.append(("robustness", _ROBUSTNESS_LABEL, robustness))
        if failures is not None:
            layout.append(("failures", labels["failures"], failures))
        if crashes is not None and has_crashes:
            layout.append(("crashes", labels["crashes"], crashes))

        items: list = []
        for metric, metric_label, grid in layout:
            identifier = "%s_heatmap_%s" % (metric, experiment.identifier)
            kind = "%s heatmap" % metric_label
            items.append(VegaSpec(identifier, self._vega_spec(
                identifier, metric_label, categories, column_labels, grid), kind=kind))
            items.append(self._mpl_plot(
                identifier, metric_label, categories, column_labels, grid, kind=kind))

        if items:
            items.append(Coverage(experiment.identifier, [s.name for s in kept_sequences]))
        return items

    def _axis_title(self) -> str:
        if self.axis_title:
            return self.axis_title
        return "Object size - diagonal (px)" if self.axis == "size" else "Sequence value"

    def _round(self, value: float) -> float:
        return round(value, self.decimals) if self.decimals > 0 else float(round(value))

    # -- Vega-Lite --------------------------------------------------------------

    def _vega_spec(self, identifier: str, metric_label: str, categories: Categories,
                   column_labels: list[str], grid: HeatmapGrid) -> dict:
        """Build a category-banded Vega-Lite heatmap matching the paper figures."""
        values = []
        vmax = 0.0
        for cat, trackers in categories:
            for tracker in trackers:
                row = grid[tracker.reference]
                for label, raw in zip(column_labels, row):
                    v = self._round(raw)
                    vmax = max(vmax, v)
                    values.append({"Category": cat, "Tracker": tracker.label,
                                   "Column": label, "Value": v})

        bands = []
        last = len(categories) - 1
        for i, (cat, band_trackers) in enumerate(categories):
            x_axis = None
            if i == last:
                x_axis = {"labelAngle": 0, "title": self._axis_title(),
                          "titlePadding": 16, "titleFontSize": 15, "labelFontSize": 12}
            color_legend = None
            if i == last:
                color_legend = {"title": metric_label, "orient": "bottom",
                                "direction": "horizontal", "gradientLength": 200}
            text_threshold = vmax * 0.65
            bands.append({
                "title": {"text": cat.upper(), "fontSize": 12, "color": "#333",
                          "anchor": "start", "offset": 8, "fontWeight": 600},
                "transform": [{"filter": "datum.Category == '%s'" % cat.replace("'", "\\'")}],
                "width": {"step": 35}, "height": {"step": 30},
                "encoding": {
                    # Explicit orders: Vega sorts ordinal values as text otherwise.
                    "x": {"field": "Column", "type": "ordinal", "sort": list(column_labels),
                          "axis": x_axis},
                    "y": {"field": "Tracker", "type": "nominal",
                          "sort": [t.label for t in band_trackers],
                          "axis": {"title": None, "minExtent": 100, "maxExtent": 100}},
                },
                "layer": [
                    {"mark": {"type": "rect", "cornerRadius": 2, "stroke": "white", "strokeWidth": 2},
                     "encoding": {"color": {"field": "Value", "type": "quantitative",
                                            "scale": {"scheme": self.scheme, "domain": [0, max(vmax, 1)]},
                                            "legend": color_legend}}},
                    {"mark": "text",
                     "encoding": {"text": {"field": "Value", "type": "quantitative",
                                           "format": ".%df" % self.decimals},
                                  "color": {"condition": {"test": "datum['Value'] > %g" % text_threshold,
                                                          "value": "black"}, "value": "white"}}},
                ],
            })

        return {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "background": "white",
            "title": {"text": "Tracker %s" % metric_label,
                      "subtitle": "Mean count per sequence (darker is better / more stable)",
                      "fontSize": 18, "anchor": "start", "subtitleColor": "#666", "offset": 16},
            "config": {"axis": {"domain": False, "ticks": False, "labelFontSize": 11,
                                "labelColor": "#555", "titleColor": "#888"},
                       "view": {"stroke": "transparent"},
                       "text": {"fontWeight": "bold"}},
            "data": {"values": values},
            "vconcat": bands,
            "spacing": 10,
        }

    # -- matplotlib -------------------------------------------------------------

    def _mpl_plot(self, identifier: str, metric_label: str, categories: Categories,
                  column_labels: list[str], grid: HeatmapGrid, kind: str | None = None) -> "ReportPlot":
        """Static matplotlib equivalent of the Vega heatmap, for LaTeX/PDF output."""
        import numpy as np
        import matplotlib
        from matplotlib.figure import Figure

        ncols = len(column_labels)
        vmax = max(1.0, max(self._round(v) for r in grid.values() for v in r))
        cmap = matplotlib.colormaps[self.scheme]

        nrows_total = sum(len(ts) for _c, ts in categories)
        fig = Figure(figsize=(max(4.0, 0.55 * ncols + 2.2), 0.42 * nrows_total + 0.9 * len(categories) + 1.0))
        fig.patch.set_facecolor("white")
        height_ratios = [len(ts) for _c, ts in categories]
        gs = fig.add_gridspec(len(categories), 1, height_ratios=height_ratios, hspace=0.65)

        for gi, (cat, trackers) in enumerate(categories):
            ax = fig.add_subplot(gs[gi])
            data = np.array([[self._round(v) for v in grid[t.reference]] for t in trackers], dtype=float)
            ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
            ax.set_title(cat.upper(), loc="left", fontsize=9, fontweight="bold", color="#333", pad=4)
            ax.set_yticks(range(len(trackers)))
            ax.set_yticklabels([t.label for t in trackers], fontsize=8)
            ax.set_xticks(range(ncols))
            if gi == len(categories) - 1:
                ax.set_xticklabels(column_labels, fontsize=9)
                ax.set_xlabel(self._axis_title(), fontsize=11, labelpad=8)
            else:
                ax.set_xticklabels([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0)
            thr = vmax * 0.65
            fmt = "%.{}f".format(self.decimals)
            for r in range(data.shape[0]):
                for c in range(data.shape[1]):
                    ax.text(c, r, fmt % data[r, c], ha="center", va="center", fontsize=8,
                            color="black" if data[r, c] > thr else "white")

        fig.suptitle("Tracker %s" % metric_label, x=0.02, ha="left", fontsize=13, fontweight="bold")
        return _FigurePlot(identifier, fig, kind=kind)


#: DPI of the heatmap figures in raster formats.
_RASTER_DPI = 300


class _FigurePlot(ReportPlot):
    """A :class:`vot.report.Plot` wrapping a pre-built matplotlib figure.

    Bypasses the base figure machinery so we can lay out a multi-panel heatmap
    ourselves while still being rendered by every backend's ``Plot`` branch.
    """

    def __init__(self, identifier: str, figure: Figure, kind: str | None = None) -> None:
        self._identifier = identifier
        self._kind = kind
        self._figure = figure

    def save(self, output: PlotOutput, fmt: str) -> None:
        """Saves the wrapped figure, keeping the white background (not transparent)."""
        self._figure.savefig(output, format=fmt, bbox_inches="tight", pad_inches=0.05,
                             facecolor="white", dpi=_RASTER_DPI)


# -- failure rate heatmaps ------------------------------------------------------------

#: Cells without a rate. Vermillion (Okabe-Ito) stays apart from viridis for colour-blind
#: readers and marks "cannot start" together with a cross; light grey is too little data.
_NO_START = "#D55E00"
_NO_DATA = "#f1f1f1"

#: Limits of the log colour scale (failures per 1000 frames); fixed so that figures of
#: different datasets compare.
_SIZE_SCALE = (3.0, 300.0)
_MOTION_SCALE = (0.3, 1000.0)


class _Counts(NamedTuple):
    """Counts of :class:`vot.analysis.failures.FailureStates` for one tracker, summed
    over sequences."""
    tracked_size: npt.NDArray[np.float64]
    failed_size: npt.NDArray[np.float64]
    started_size: npt.NDArray[np.float64]
    crashed_size: npt.NDArray[np.float64]
    tracked_motion: npt.NDArray[np.float64]
    failed_motion: npt.NDArray[np.float64]
    tracked_both: npt.NDArray[np.float64]
    failed_both: npt.NDArray[np.float64]
    totals: npt.NDArray[np.float64]


def _bin_labels(edges: list[float]) -> list[str]:
    """Labels of the bins cut at ``edges``: ``<a``, ``a-b``, ..., ``z+``."""
    names = ["%g" % edge for edge in edges]
    if not names:
        return ["all"]
    return ["<" + names[0]] + ["%s-%s" % pair for pair in zip(names, names[1:])] + [names[-1] + "+"]


def _span(filled: npt.NDArray[np.bool_], share: float) -> list[int]:
    """Columns from the first to the last one with at least ``share`` of its cells filled
    (all columns if none qualifies). Columns are the last axis of ``filled``."""
    columns = filled.shape[-1]
    used = np.flatnonzero(filled.reshape(-1, columns).mean(axis=0) >= share) if filled.size else np.array([], dtype=int)
    return list(range(int(used[0]), int(used[-1]) + 1)) if len(used) else list(range(columns))


def _rate_text(value: float) -> str:
    return "%.0f" % value if value >= 9.95 else "%.1f" % value


class FailureRateHeatmap(SeparableReport):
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
    subtitle gives their share. Every heatmap is emitted as a Vega-Lite spec for the
    HTML report and as a matplotlib figure for LaTeX and plot files, under one
    identifier.
    """

    size_bins = List(Float(val_min=0), default=[4, 6, 8, 10, 12, 16, 20, 28, 40, 60],
                     description="Edges of the size bins: diagonal of the target in pixels, ascending.")
    motion_bins = List(Float(val_min=0), default=[0.02, 0.05, 0.1, 0.2, 0.4, 0.8],
                       description="Edges of the motion bins: shift per frame as a fraction of the diagonal, ascending.")
    window = Integer(default=5, val_min=1, description="Frames over which the largest shift is taken.")
    joint = Boolean(default=True, description="Also draw the failure rate by size and motion per tracker category.")
    joint_size_bins = List(Float(val_min=0), default=[6, 8, 12, 20, 40],
                           description="Edges of the size rows of the size-by-motion heatmap; each has to be one of size_bins.")
    minimum = Integer(default=1000, val_min=1, description="Evaluated frames (per tracker) a cell needs to show a rate.")
    attempts = Integer(default=30, val_min=1, description="Start attempts a cell needs to show a crash share, "
                       "and to mark a tracker as unable to start.")
    cannot_start = Float(default=0.9, val_min=0, val_max=1, description="Share of crashed start attempts from which "
                         "a tracker counts as unable to start at a size.")
    filled = Float(default=0.25, val_min=0, val_max=1, description="Share of its cells a column or row needs to hold "
                   "something to be drawn.")
    category = String(default="category", description="Tracker metadata key to group rows by.")
    category_order = String(default="", description="Comma-separated category band order; "
                            "categories not listed are appended in first-seen order.")
    sequences = String(default="", description="Regex; only matching sequence names are included.")
    experiments = String(default="", description="Regex; only matching experiment ids are processed.")
    scheme = String(default="viridis", description="Colour scheme for the cells; a name both matplotlib and Vega know.")

    def compatible(self, experiment: Experiment) -> bool:
        """Compatible with supervised experiments whose id matches ``experiments``."""
        from vot.experiment.multirun import SupervisedExperiment
        if not isinstance(experiment, SupervisedExperiment):
            return False
        if self.experiments and not re.search(self.experiments, experiment.identifier):
            return False
        return True

    async def perexperiment(self, experiment: "Experiment", trackers: list["Tracker"],
                            sequences: list["Sequence"]) -> list:
        from vot.analysis.failures import FailureStates
        from vot.experiment.multirun import SupervisedExperiment

        assert isinstance(experiment, SupervisedExperiment)

        pattern = re.compile(self.sequences) if self.sequences else None
        # Skip sequences this experiment was not evaluated on.
        kept = [sequence for sequence in sequences
                if (pattern is None or pattern.search(sequence.name))
                and any(experiment.gather(tracker, sequence) for tracker in trackers)]
        if not kept:
            return []

        analysis = FailureStates(size_bins=list(self.size_bins), motion_bins=list(self.motion_bins), window=self.window)
        results = await self._single_result(analysis, experiment, trackers, kept)
        if results is None:
            return []

        categories = _ordered_categories(trackers, self.category, self.category_order)
        counts = {tracker.reference: self._sum([results[index, column] for column in range(len(kept))])
                  for index, tracker in enumerate(trackers)}
        return self._items(experiment.identifier, categories, counts, len(kept)) + \
            [Coverage(experiment.identifier, [sequence.name for sequence in kept])]

    def _sum(self, cells: list[Any]) -> _Counts:
        """Sums the analysis results of one tracker over sequences (``None`` adds nothing)."""
        sizes, motions = len(self.size_bins) + 1, len(self.motion_bins) + 1
        total = [np.zeros(sizes), np.zeros(sizes), np.zeros(sizes), np.zeros(sizes), np.zeros(motions),
                 np.zeros(motions), np.zeros((sizes, motions)), np.zeros((sizes, motions)), np.zeros(5)]
        for cell in cells:
            if cell is None:
                continue
            total = [have + np.asarray(part, dtype=float) for have, part in zip(total, cell[:len(total)])]
        return _Counts(*total)

    def _blocked(self, crashed: Any, started: Any) -> Any:
        """True where nearly every start attempt crashed."""
        attempts = crashed + started
        return (attempts >= self.attempts) & (attempts > 0) & (crashed >= self.cannot_start * attempts)

    def _rates(self, failed: npt.NDArray[np.float64], tracked: npt.NDArray[np.float64],
               trackers: int = 1) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
        """Failures per 1000 evaluated frames, and a mask of the cells with enough frames."""
        exposure = failed + tracked
        return failed / np.maximum(exposure, 1e-9) * 1000, exposure >= self.minimum * trackers

    def _joint_rows(self) -> tuple[list[str], list[list[int]]]:
        """Row labels of the size-by-motion heatmap and the size bins each row merges.
        Edges that are not in ``size_bins`` are ignored."""
        fine = [float(edge) for edge in self.size_bins]
        edges = sorted(float(edge) for edge in self.joint_size_bins if float(edge) in fine)
        groups: list[list[int]] = [[] for _ in range(len(edges) + 1)]
        for index in range(len(fine) + 1):
            lower = -math.inf if index == 0 else fine[index - 1]
            groups[sum(1 for edge in edges if edge <= lower)].append(index)
        return _bin_labels(edges), groups

    def _items(self, experiment: str, categories: Categories, counts: dict[str, _Counts], sequences: int) -> list:
        """Builds all heatmaps, each as a Vega-Lite spec plus its matplotlib twin."""
        ordered = [tracker for _category, members in categories for tracker in members]
        have = [counts[tracker.reference] for tracker in ordered]
        failures = sum(float(c.totals[0]) for c in have)
        unseen = sum(float(c.totals[1]) for c in have)
        note = "failures per 1000 evaluated frames, %d sequence%s (darker is more stable)" % (sequences, "" if sequences == 1 else "s")
        if unseen > 0 and failures > 0:
            share = 100 * unseen / failures
            note += "\n%s of all failures happened with the target out of view and are left out" % (
                "under 1%" if share < 1 else "%.0f%%" % share)
        kind = "Failure rate heatmap"
        grey = "fewer than %d frames" % self.minimum
        cannot = "cannot start at this size: at least %.0f%% of the start attempts crash" % (100 * self.cannot_start)
        size_labels = _bin_labels([float(edge) for edge in self.size_bins])

        blocked = np.array([self._blocked(c.crashed_size, c.started_size) for c in have])
        size = [self._rates(c.failed_size, c.tracked_size) for c in have]
        motion = [self._rates(c.failed_motion, c.tracked_motion) for c in have]

        items: list = []
        items += self._pair(_Heatmap(
            "failure_rate_size_%s" % experiment, kind, "Track loss by target size", note, "Object size - diagonal (px)",
            size_labels, np.array([values for values, _ in size]), np.array([shown for _, shown in size]) & ~blocked,
            blocked, _SIZE_SCALE, _rate_text, cannot, grey, "Failures per 1000 frames",
            np.array([c.failed_size for c in have]), np.array([c.failed_size + c.tracked_size for c in have]),
            "Failures", "Evaluated frames"), categories)
        items += self._pair(_Heatmap(
            "failure_rate_motion_%s" % experiment, kind, "Track loss by target motion", note,
            "Largest shift per frame over %d frames (fraction of diagonal)" % self.window,
            _bin_labels([float(edge) for edge in self.motion_bins]),
            np.array([values for values, _ in motion]), np.array([shown for _, shown in motion]),
            np.zeros((len(have), len(self.motion_bins) + 1), dtype=bool), _MOTION_SCALE, _rate_text, cannot, grey,
            "Failures per 1000 frames",
            np.array([c.failed_motion for c in have]), np.array([c.failed_motion + c.tracked_motion for c in have]),
            "Failures", "Evaluated frames"), categories)
        if self.joint:
            identifier = "failure_rate_size_motion_%s" % experiment
            panels = self._joint_panels(categories, counts)
            items.append(VegaSpec(identifier, self._joint_spec(panels, note), kind=kind))
            items.append(self._joint(identifier, kind, panels, note))
        crashed = np.array([c.crashed_size for c in have])
        attempts = np.array([c.crashed_size + c.started_size for c in have])
        share = crashed / np.maximum(attempts, 1e-9) * 100
        # Skip the crash heatmap if it would show nothing but zeros.
        if np.any((attempts >= self.attempts) & (share >= 0.5)):
            items += self._pair(_Heatmap(
                "crash_rate_size_%s" % experiment, "Crash rate heatmap", "Crashes when starting",
                "share of start attempts that crashed, %%, by target size (%d sequence%s)" % (sequences, "" if sequences == 1 else "s"),
                "Object size - diagonal (px)", size_labels, share,
                attempts >= self.attempts, np.zeros_like(crashed, dtype=bool), None, lambda value: "%.0f" % value, cannot,
                "fewer than %d start attempts" % self.attempts, "Crashed start attempts (%)",
                crashed, attempts, "Crashed start attempts", "Start attempts"), categories)
        return items

    def _pair(self, heatmap: "_Heatmap", categories: Categories) -> list:
        """Per-tracker heatmap as a Vega-Lite spec and its matplotlib twin."""
        columns = _span(heatmap.shown | heatmap.blocked, self.filled)
        return [VegaSpec(heatmap.identifier, self._single_spec(heatmap, categories, columns), kind=heatmap.kind),
                self._single(heatmap, categories, columns)]

    def _joint_panels(self, categories: Categories, counts: dict[str, _Counts]) -> "_Panels":
        """Failure rate by size (rows) and motion (columns) per category. Trackers that
        cannot start at a size are left out of that row; it is blocked if none is left."""
        labels, groups = self._joint_rows()
        motions = _bin_labels([float(edge) for edge in self.motion_bins])
        panels = []
        for category, members in categories:
            values = np.zeros((len(groups), len(motions)))
            shown = np.zeros((len(groups), len(motions)), dtype=bool)
            failures, frames = np.zeros((len(groups), len(motions))), np.zeros((len(groups), len(motions)))
            blocked = np.zeros(len(groups), dtype=bool)
            for row, bins in enumerate(groups):
                able = [counts[tracker.reference] for tracker in members
                        if not self._blocked(float(counts[tracker.reference].crashed_size[bins].sum()),
                                             float(counts[tracker.reference].started_size[bins].sum()))]
                if not able:
                    blocked[row] = True
                    continue
                failures[row] = np.sum([c.failed_both[bins].sum(axis=0) for c in able], axis=0)
                frames[row] = failures[row] + np.sum([c.tracked_both[bins].sum(axis=0) for c in able], axis=0)
                values[row], shown[row] = self._rates(failures[row], frames[row] - failures[row], trackers=len(able))
            panels.append(_Panel(category, [tracker.label for tracker in members], values, shown, blocked, failures, frames))

        filled = np.array([panel.shown | panel.blocked[:, None] for panel in panels])   # panels x rows x motions
        return _Panels(panels, labels, motions, _span(filled.transpose(0, 2, 1), self.filled), _span(filled, self.filled),
                       "no tracker of the category can start at this size (one that cannot is left out of the row)",
                       "fewer than %d frames per tracker" % self.minimum)

    def _level(self, value: float, scale: tuple[float, float] | None) -> float:
        """Position of a value on the colour scale: log within ``scale``, linear 0-100 without."""
        if scale is None:
            return min(1.0, max(0.0, value / 100.0))
        low, high = scale
        return min(1.0, max(0.0, math.log(max(value, low) / low) / math.log(high / low)))

    # -- Vega-Lite ----------------------------------------------------------------

    def _vega_cell(self, value: float, shown: bool, blocked: bool, scale: tuple[float, float] | None,
                   fmt: Callable[[float], str], count: float, total: float, blocked_text: str, grey_text: str) -> dict:
        """Spec data for one cell. ``Shade`` is the value clamped to the colour scale, as
        zero has no place on a log scale."""
        cell: dict[str, Any] = {"Count": round(float(count), 2), "Total": round(float(total), 2)}
        if blocked:
            cell.update(State="blocked", Note=blocked_text, Text="×")
        elif not shown:
            cell.update(State="nodata", Note=grey_text, Text="")
        else:
            low, high = scale if scale is not None else (0.0, 100.0)
            cell.update(State="value", Note="", Text=fmt(value), Shade=round(min(high, max(low, float(value))), 4),
                        Light=self._level(value, scale) >= 0.7)
        return cell

    def _vega_layers(self, scale: tuple[float, float] | None, measure: str, notes: list[tuple[str, str]],
                     legends: bool, tooltip: list[dict]) -> dict:
        """Layers of one band or panel: rate cells, cells without a rate and the cell texts.
        ``notes`` are the ``(explanation, colour)`` of the special cells present;
        ``legends`` turns the legends on (one band shows them for all)."""
        colour_scale: dict[str, Any] = {"scheme": self.scheme, "clamp": True}
        # Ordinary cells have no note to show in the tooltip.
        plain = [field for field in tooltip if field.get("field") != "Note"]
        if scale is None:
            colour_scale.update(domain=[0, 100])
        else:
            colour_scale.update(type="log", domain=[scale[0], scale[1]])
        layers: list[dict] = [{
            "transform": [{"filter": "datum.State == 'value'"}],
            "mark": {"type": "rect", "cornerRadius": 3, "stroke": "white", "strokeWidth": 2},
            "encoding": {"tooltip": plain,
                         "color": {"field": "Shade", "type": "quantitative", "scale": colour_scale,
                                   "legend": {"title": measure, "orient": "bottom", "direction": "horizontal",
                                              "gradientLength": 200} if legends else None}},
        }]
        if notes:
            layers.append({
                "transform": [{"filter": "datum.State != 'value'"}],
                "mark": {"type": "rect", "cornerRadius": 3, "stroke": "white", "strokeWidth": 2},
                "encoding": {"tooltip": tooltip,
                             "color": {"field": "Note", "type": "nominal",
                                       "scale": {"domain": [text for text, _ in notes], "range": [colour for _, colour in notes]},
                                       "legend": {"title": None, "orient": "bottom", "direction": "vertical",
                                                  "symbolType": "square", "labelLimit": 600} if legends else None}},
            })
        layers.append({
            "transform": [{"filter": "datum.State == 'value'"}],
            "mark": {"type": "text", "fontSize": 10},
            "encoding": {"text": {"field": "Text", "type": "nominal"}, "tooltip": plain,
                         "color": {"condition": {"test": "datum.Light", "value": "black"}, "value": "white"}},
        })
        layers.append({
            "transform": [{"filter": "datum.State == 'blocked'"}],
            "mark": {"type": "text", "fontSize": 15},
            "encoding": {"text": {"field": "Text", "type": "nominal"}, "tooltip": tooltip, "color": {"value": "white"}},
        })
        return {"layer": layers, "resolve": {"scale": {"color": "independent"}, "legend": {"color": "independent"}}}

    @staticmethod
    def _vega_notes(cells: list[dict], blocked_text: str, grey_text: str) -> list[tuple[str, str]]:
        """Kinds of special cells among ``cells``, with their colours."""
        states = {cell["State"] for cell in cells}
        return ([(blocked_text, _NO_START)] if "blocked" in states else []) + \
            ([(grey_text, _NO_DATA)] if "nodata" in states else [])

    @staticmethod
    def _vega_document(title: str, subtitle: str, values: list[dict]) -> dict:
        return {
            "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
            "background": "white",
            "title": {"text": title, "subtitle": subtitle.split("\n"), "fontSize": 18, "anchor": "start",
                      "subtitleColor": "#666", "offset": 16},
            "config": {"axis": {"domain": False, "ticks": False, "grid": False, "labelFontSize": 11,
                                "labelColor": "#555", "titleColor": "#888"},
                       "view": {"stroke": "transparent"},
                       "text": {"fontWeight": "bold"}},
            "data": {"values": values},
        }

    def _single_spec(self, heatmap: "_Heatmap", categories: Categories, columns: list[int]) -> dict:
        """Category-banded Vega-Lite heatmap; the tooltip shows the counts behind a cell."""
        labels = [heatmap.labels[column] for column in columns]
        values = []
        index = 0
        for category, members in categories:
            for tracker in members:
                for column in columns:
                    cell = self._vega_cell(float(heatmap.values[index, column]), bool(heatmap.shown[index, column]),
                                           bool(heatmap.blocked[index, column]), heatmap.scale, heatmap.fmt,
                                           float(heatmap.counts[index, column]), float(heatmap.totals[index, column]),
                                           heatmap.blocked_text, heatmap.grey_text)
                    cell.update(Category=category, Tracker=tracker.label, Column=heatmap.labels[column])
                    values.append(cell)
                index += 1

        notes = self._vega_notes(values, heatmap.blocked_text, heatmap.grey_text)
        tooltip = [{"field": "Tracker", "type": "nominal"},
                   {"field": "Column", "type": "nominal", "title": heatmap.xlabel},
                   {"field": "Text", "type": "nominal", "title": heatmap.measure},
                   {"field": "Count", "type": "quantitative", "title": heatmap.count_title},
                   {"field": "Total", "type": "quantitative", "title": heatmap.total_title},
                   {"field": "Note", "type": "nominal"}]
        bands = []
        last = len(categories) - 1
        for place, (category, members) in enumerate(categories):
            band = self._vega_layers(heatmap.scale, heatmap.measure, notes, place == last, tooltip)
            band.update({
                "title": {"text": category.upper(), "fontSize": 12, "color": "#333", "anchor": "start",
                          "offset": 8, "fontWeight": 600},
                "transform": [{"filter": "datum.Category == %s" % json.dumps(category)}],
                "width": {"step": 46}, "height": {"step": 30},
                "encoding": {
                    # Explicit orders: Vega sorts ordinal values as text otherwise.
                    "x": {"field": "Column", "type": "ordinal", "sort": labels,
                          "axis": {"labelAngle": 0, "title": heatmap.xlabel, "titlePadding": 16, "titleFontSize": 15,
                                   "labelFontSize": 12} if place == last else None},
                    "y": {"field": "Tracker", "type": "nominal", "sort": [tracker.label for tracker in members],
                          "axis": {"title": None, "minExtent": 100, "maxExtent": 100}},
                },
            })
            bands.append(band)

        spec = self._vega_document(heatmap.title, heatmap.subtitle, values)
        spec.update(vconcat=bands, spacing=10)
        return spec

    def _joint_spec(self, panels: "_Panels", subtitle: str) -> dict:
        """The size-by-motion heatmap as Vega-Lite: one panel per category."""
        rows = [panels.rows[row] for row in panels.kept_rows]
        columns = [panels.columns[column] for column in panels.kept_columns]
        values = []
        for panel in panels.panels:
            for row in panels.kept_rows:
                for column in panels.kept_columns:
                    cell = self._vega_cell(float(panel.values[row, column]), bool(panel.shown[row, column]),
                                           bool(panel.blocked[row]), _MOTION_SCALE, _rate_text,
                                           float(panel.failures[row, column]), float(panel.frames[row, column]),
                                           panels.blocked_text, panels.grey_text)
                    cell.update(Category=panel.category, Row=panels.rows[row], Column=panels.columns[column])
                    values.append(cell)

        notes = self._vega_notes(values, panels.blocked_text, panels.grey_text)
        tooltip = [{"field": "Category", "type": "nominal"},
                   {"field": "Row", "type": "nominal", "title": "Diagonal (px)"},
                   {"field": "Column", "type": "nominal", "title": "Shift per frame"},
                   {"field": "Text", "type": "nominal", "title": "Failures per 1000 frames"},
                   {"field": "Count", "type": "quantitative", "title": "Failures"},
                   {"field": "Total", "type": "quantitative", "title": "Evaluated frames"},
                   {"field": "Note", "type": "nominal"}]
        # Keep narrow panels wide enough for their titles.
        step = max(46, int(math.ceil(250 / max(1, len(columns)))))
        views = []
        for place, panel in enumerate(panels.panels):
            view = self._vega_layers(_MOTION_SCALE, "Failures per 1000 frames", notes, place == len(panels.panels) - 1, tooltip)
            view.update({
                "title": {"text": panel.category, "subtitle": ", ".join(panel.members), "fontSize": 13, "anchor": "start",
                          "subtitleColor": "#666", "offset": 8},
                "transform": [{"filter": "datum.Category == %s" % json.dumps(panel.category)}],
                "width": {"step": step}, "height": {"step": 30},
                "encoding": {
                    "x": {"field": "Column", "type": "ordinal", "sort": columns,
                          "axis": {"labelAngle": -35 if step < 60 else 0, "title": "Largest shift per frame (fraction of diagonal)",
                                   "titlePadding": 10, "labelFontSize": 11}},
                    "y": {"field": "Row", "type": "ordinal", "sort": rows,
                          "axis": {"title": "Diagonal (px)", "labelFontSize": 11}},
                },
            })
            views.append(view)

        spec = self._vega_document("Track loss by target size and motion", subtitle, values)
        spec.update(concat=views, columns=3, spacing=24)
        return spec

    # -- matplotlib ---------------------------------------------------------------

    def _cell(self, axis: Any, column: float, row: float, colour: Any, text: str = "", dark: bool = True,
              cross: bool = False) -> None:
        from matplotlib.patches import FancyBboxPatch
        axis.add_patch(FancyBboxPatch((column - 0.44, row - 0.4), 0.88, 0.8, boxstyle="round,pad=0,rounding_size=0.08",
                                      facecolor=colour, edgecolor="none"))
        if cross:
            axis.text(column, row, "×", ha="center", va="center", fontsize=10, fontweight="bold", color="white")
        elif text:
            axis.text(column, row, text, ha="center", va="center", fontsize=6.3, fontweight="bold",
                      color="white" if dark else "black")

    def _value_cell(self, axis: Any, column: float, row: float, value: float, scale: tuple[float, float] | None,
                    fmt: Callable[[float], str]) -> None:
        import matplotlib
        level = self._level(value, scale)
        self._cell(axis, column, row, matplotlib.colormaps[self.scheme](level), fmt(value), dark=level < 0.7)

    def _frame(self, axis: Any, columns: list[str]) -> None:
        axis.set_xlim(-0.6, len(columns) - 0.4)
        axis.set_xticks(range(len(columns)))
        axis.set_xticklabels(columns, fontsize=6.5)
        axis.tick_params(length=0)
        for side in axis.spines.values():
            side.set_visible(False)

    def _heading(self, axis: Any, title: str, subtitle: str, size: float = 9.5) -> None:
        """Title with smaller subtitle lines, above an axis."""
        lines = subtitle.count("\n") + 1 if subtitle else 0
        axis.set_title(title, fontsize=size, fontweight="bold", loc="left", pad=6 + 9.5 * lines)
        if subtitle:
            axis.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                          va="bottom", fontsize=6.8, color="#666", linespacing=1.25)

    def _legend(self, figure: Figure, has_blocked: bool, has_grey: bool, blocked_text: str, grey_text: str) -> None:
        """Legend for the special cells present, under the panels."""
        from matplotlib.patches import Patch
        handles = []
        if has_blocked:
            handles.append(Patch(facecolor=_NO_START, edgecolor="none", label="×  " + blocked_text))
        if has_grey:
            handles.append(Patch(facecolor=_NO_DATA, edgecolor="#c8c8c8", label=grey_text))
        if handles:
            figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.008, 0.0), ncol=len(handles),
                          frameon=False, fontsize=7, handlelength=1.5, handleheight=1.1, columnspacing=2.5)

    def _single(self, heatmap: "_Heatmap", categories: Categories, columns: list[int]) -> "ReportPlot":
        """Per-tracker heatmap in category bands, for the given ``columns``."""
        from matplotlib.figure import Figure

        trackers = sum(len(members) for _category, members in categories)
        figure = Figure(figsize=(max(5.6, 1.9 + 0.62 * len(columns)), 1.6 + 0.37 * trackers + 0.4 * len(categories)))
        figure.patch.set_facecolor("white")
        axis = figure.subplots()

        has_blocked = has_grey = False
        row, index = 0.0, 0
        ticks, names = [], []
        for category, members in categories:
            axis.text(-0.6, row - 0.15, category.upper(), fontsize=6.5, fontweight="bold", color="#555", va="center")
            row += 0.7
            for tracker in members:
                for place, column in enumerate(columns):
                    if heatmap.blocked[index, column]:
                        has_blocked = True
                        self._cell(axis, place, row, _NO_START, cross=True)
                    elif not heatmap.shown[index, column]:
                        has_grey = True
                        self._cell(axis, place, row, _NO_DATA)
                    else:
                        self._value_cell(axis, place, row, float(heatmap.values[index, column]), heatmap.scale, heatmap.fmt)
                ticks.append(row)
                names.append(tracker.label)
                row += 1
                index += 1
            row += 0.35
        self._frame(axis, [heatmap.labels[column] for column in columns])
        axis.set_ylim(row - 0.6, -1.0)
        axis.set_yticks(ticks)
        axis.set_yticklabels(names, fontsize=7)
        axis.set_xlabel(heatmap.xlabel, fontsize=8, fontweight="bold", color="#555")
        self._heading(axis, heatmap.title, heatmap.subtitle)
        figure.tight_layout(rect=(0, 0.3 / figure.get_figheight(), 1, 1))
        self._legend(figure, has_blocked, has_grey, heatmap.blocked_text, heatmap.grey_text)
        return _FigurePlot(heatmap.identifier, figure, kind=heatmap.kind)

    def _joint(self, identifier: str, kind: str, panels: "_Panels", subtitle: str) -> "ReportPlot":
        """Failure rate by size (rows) and motion (columns), one panel per category."""
        from matplotlib.figure import Figure

        rows, columns = panels.kept_rows, panels.kept_columns
        across = min(3, len(panels.panels))
        down = int(math.ceil(len(panels.panels) / across))
        figure = Figure(figsize=(1.0 + 4.0 * across, 1.2 + down * (1.15 + 0.4 * len(rows))))
        figure.patch.set_facecolor("white")
        axes = np.atleast_2d(figure.subplots(down, across, squeeze=False))
        has_blocked = has_grey = False
        for place, axis in enumerate(axes.flat):
            if place >= len(panels.panels):
                axis.set_visible(False)
                continue
            panel = panels.panels[place]
            for y, row in enumerate(rows):
                for x, column in enumerate(columns):
                    if panel.blocked[row]:
                        has_blocked = True
                        self._cell(axis, x, y, _NO_START, cross=True)
                    elif not panel.shown[row, column]:
                        has_grey = True
                        self._cell(axis, x, y, _NO_DATA)
                    else:
                        self._value_cell(axis, x, y, float(panel.values[row, column]), _MOTION_SCALE, _rate_text)
            self._frame(axis, [panels.columns[column] for column in columns])
            axis.set_ylim(len(rows) - 0.4, -0.6)
            axis.set_yticks(range(len(rows)))
            axis.set_yticklabels([panels.rows[row] for row in rows], fontsize=7)
            self._heading(axis, panel.category, ", ".join(panel.members), size=8.5)
            if place % across == 0:
                axis.set_ylabel("Diagonal (px)", fontsize=7.5, fontweight="bold", color="#555")
            if place + across >= len(panels.panels):
                axis.set_xlabel("Largest shift per frame (fraction of diagonal)", fontsize=7.5, fontweight="bold", color="#555")
        # Heading at fixed offsets (inches) from the top, whatever the figure height.
        height = figure.get_figheight()
        figure.suptitle("Track loss by target size and motion", fontsize=9.5, fontweight="bold", x=0.01, ha="left",
                        va="top", y=1 - 0.05 / height)
        figure.text(0.01, 1 - 0.25 / height, subtitle, fontsize=6.8, color="#666", va="top", linespacing=1.25)
        lines = subtitle.count("\n") + 1
        figure.tight_layout(rect=(0, 0.3 / height, 1, 1 - (0.3 + 0.13 * lines) / height))
        self._legend(figure, has_blocked, has_grey, panels.blocked_text, panels.grey_text)
        return _FigurePlot(identifier, figure, kind=kind)


class _Heatmap(NamedTuple):
    """One per-tracker heatmap: rows in category-band order, one column per bin."""
    identifier: str
    kind: str
    title: str
    subtitle: str
    xlabel: str
    labels: list[str]                       # column labels
    values: npt.NDArray[np.float64]         # cell values
    shown: npt.NDArray[np.bool_]            # enough data to show the value
    blocked: npt.NDArray[np.bool_]          # tracker cannot start here
    scale: tuple[float, float] | None       # colour scale limits; None for a percentage
    fmt: Callable[[float], str]
    blocked_text: str
    grey_text: str
    measure: str                            # name of the value
    counts: npt.NDArray[np.float64]         # numerator behind each cell
    totals: npt.NDArray[np.float64]         # denominator behind each cell
    count_title: str
    total_title: str


class _Panel(NamedTuple):
    """The size-by-motion rates of one category of trackers."""
    category: str
    members: list[str]
    values: npt.NDArray[np.float64]
    shown: npt.NDArray[np.bool_]
    blocked: npt.NDArray[np.bool_]          # per size row
    failures: npt.NDArray[np.float64]
    frames: npt.NDArray[np.float64]


class _Panels(NamedTuple):
    """Panels of the size-by-motion heatmap and the rows and columns to draw."""
    panels: list[_Panel]
    rows: list[str]
    columns: list[str]
    kept_rows: list[int]
    kept_columns: list[int]
    blocked_text: str
    grey_text: str
