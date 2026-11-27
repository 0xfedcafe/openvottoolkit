"""Failure rates by the size and the motion of the target: from the counts of
:class:`vot.analysis.failures.FailureStates` to the charts that
:class:`vot.report.heatmap.FailureRateHeatmap` shows.

:class:`TrackerCounts` holds the counts of a tracker, :class:`RateRules` decides which
cells have enough data, :class:`Bins` names the cells and :class:`RateCharts` builds the
charts.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import numpy.typing as npt

from vot.report.heatgrid import Chart, Layout, Panel, Scale
from vot.tracker import Tracker

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

#: Trackers grouped into ordered category bands: ``(category, trackers)``.
Categories = list[tuple[str, list[Tracker]]]

RATE = "Failures per 1000 frames"
PER_FRAMES = 1000

#: The colour scales are the same in every report, so that figures of different datasets
#: compare. Rates are failures per 1000 frames.
SIZE_SCALE = Scale(3.0, 300.0, log=True)
MOTION_SCALE = Scale(0.3, 1000.0, log=True)
PERCENT_SCALE = Scale(0, 100)

SIZE_AXIS = "Object size - diagonal (px)"
JOINT_SIZE_AXIS = "Diagonal (px)"
JOINT_MOTION_AXIS = "Largest shift per frame (fraction of diagonal)"

#: A crash chart is only worth showing if some cell rounds to at least one percent.
SMALLEST_SHARE = 0.5


def bin_labels(edges: list[float]) -> list[str]:
    """Labels of the bins cut at ``edges``: ``<a``, ``a-b``, ..., ``z+``."""
    names = ["%g" % edge for edge in edges]
    if not names:
        return ["all"]

    inner = ["%s-%s" % pair for pair in zip(names, names[1:])]
    return ["<" + names[0]] + inner + [names[-1] + "+"]


def span(filled: Mask, share: float) -> list[int]:
    """Columns from the first to the last one with at least ``share`` of its cells filled
    (all columns if none qualifies). Columns are the last axis of ``filled``."""
    columns = filled.shape[-1]
    everything = list(range(columns))
    if not filled.size:
        return everything

    filled_share = filled.reshape(-1, columns).mean(axis=0)
    used = np.flatnonzero(filled_share >= share)
    if not len(used):
        return everything

    return list(range(int(used[0]), int(used[-1]) + 1))


def rate_text(value: float) -> str:
    """A rate with one decimal below ten and none above."""
    return "%.0f" % value if value >= 9.95 else "%.1f" % value


def percent_text(value: float) -> str:
    return "%.0f" % value


def plural(count: int, noun: str) -> str:
    return "%d %s%s" % (count, noun, "" if count == 1 else "s")


@dataclass(frozen=True)
class TrackerCounts:
    """Counts of :class:`vot.analysis.failures.FailureStates` for one tracker, summed
    over sequences. The fields are the first nine outputs of the analysis, in its order."""

    tracked_size: Array
    failed_size: Array
    started_size: Array
    crashed_size: Array
    tracked_motion: Array
    failed_motion: Array
    tracked_both: Array
    failed_both: Array
    totals: Array

    @classmethod
    def summed(cls, results: Iterable[Any], sizes: int, motions: int) -> "TrackerCounts":
        """Adds up the results of the analysis for the sequences of a tracker; a sequence
        without results (``None``) adds nothing."""
        shapes: list[tuple[int, ...]] = [(sizes,)] * 4 + [(motions,)] * 2 + [(sizes, motions)] * 2 + [(5,)]
        total = [np.zeros(shape) for shape in shapes]

        for result in results:
            if result is None:
                continue
            total = [have + np.asarray(part, dtype=float) for have, part in zip(total, result)]

        return cls(*total)

    @property
    def failures(self) -> float:
        """All failures, including those with the target out of view."""
        return float(self.totals[0])

    @property
    def unseen_failures(self) -> float:
        """Failures with the target out of view, which have no size or motion."""
        return float(self.totals[1])

    @property
    def start_attempts(self) -> Array:
        """Start attempts by size: those that crashed and those that did not."""
        return self.crashed_size + self.started_size


@dataclass(frozen=True)
class RateRules:
    """When a cell has enough data to show a number."""

    minimum: int
    """Evaluated frames (per tracker) a cell needs to show a rate."""

    attempts: int
    """Start attempts a cell needs to show a crash share or to mark a tracker."""

    cannot_start: float
    """Share of crashed start attempts from which a tracker counts as unable to start."""

    def rates(self, failed: Array, tracked: Array, trackers: int = 1) -> tuple[Array, Mask]:
        """Failures per 1000 evaluated frames, and a mask of the cells with enough frames."""
        evaluated = failed + tracked
        rate = failed / np.maximum(evaluated, 1e-9) * PER_FRAMES
        enough = evaluated >= self.minimum * trackers
        return rate, enough

    def unable_to_start(self, crashed: Any, started: Any) -> Any:
        """True where nearly every start attempt crashed (arrays or single numbers)."""
        attempts = crashed + started
        counted = (attempts >= self.attempts) & (attempts > 0)
        return counted & (crashed >= self.cannot_start * attempts)

    def crash_share(self, counts: TrackerCounts) -> tuple[Array, Mask]:
        """Share of start attempts that crashed, in percent, and a mask of the cells with
        enough attempts."""
        attempts = counts.start_attempts
        share = counts.crashed_size / np.maximum(attempts, 1e-9) * 100
        return share, attempts >= self.attempts


@dataclass(frozen=True)
class Bins:
    """The edges that cut size and motion into the cells of the charts."""

    size: list[float]
    motion: list[float]
    joint_size: list[float]
    """Edges of the size rows of the size-by-motion chart; a subset of ``size``."""

    @property
    def size_labels(self) -> list[str]:
        return bin_labels(self.size)

    @property
    def motion_labels(self) -> list[str]:
        return bin_labels(self.motion)

    def joint_rows(self) -> tuple[list[str], list[list[int]]]:
        """Row labels of the size-by-motion chart and the size bins each row merges.
        Edges that are not in ``size`` are ignored."""
        edges = sorted(edge for edge in self.joint_size if edge in self.size)
        groups: list[list[int]] = [[] for _ in range(len(edges) + 1)]

        for index in range(len(self.size) + 1):
            lower = -math.inf if index == 0 else self.size[index - 1]
            row = sum(1 for edge in edges if edge <= lower)
            groups[row].append(index)

        return bin_labels(edges), groups


@dataclass
class Row:
    """The cells of one tracker in a chart with a row per tracker."""

    values: Array
    shown: Mask
    counts: Array
    totals: Array
    blocked: Mask | None = None


class RateCharts:
    """Builds the charts of the failure rate report for one experiment."""

    def __init__(self, categories: Categories, counts: dict[str, TrackerCounts], bins: Bins, rules: RateRules,
                 filled: float, window: int, sequences: int) -> None:
        """
        :param categories: The trackers, in the bands they are shown in.
        :param counts: Counts of every tracker, by tracker reference.
        :param filled: Share of its cells a column or row needs to hold something to be drawn.
        :param window: Frames over which the motion of the target is taken.
        :param sequences: Number of sequences behind the counts.
        """
        self._categories = categories
        self._counts = counts
        self._bins = bins
        self._rules = rules
        self._filled = filled
        self._window = window
        self._sequences = sequences

    # -- the charts ----------------------------------------------------------------------

    def by_size(self) -> Chart:
        """Failure rate of every tracker by target size."""
        rules = self._rules

        def row(counts: TrackerCounts) -> Row:
            rate, enough = rules.rates(counts.failed_size, counts.tracked_size)
            unable = rules.unable_to_start(counts.crashed_size, counts.started_size)
            evaluated = counts.failed_size + counts.tracked_size
            return Row(rate, enough & ~unable, counts.failed_size, evaluated, blocked=unable)

        cannot_start = "cannot start at this size: at least %.0f%% of the start attempts crash" % (
            100 * rules.cannot_start)

        chart = self._rate_chart(
            title="Track loss by target size",
            panels=self._tracker_panels(row),
            columns=self._bins.size_labels,
            xlabel=SIZE_AXIS,
            scale=SIZE_SCALE,
            blocked_note=cannot_start)
        return self._trimmed(chart)

    def by_motion(self) -> Chart:
        """Failure rate of every tracker by target motion."""
        rules = self._rules

        def row(counts: TrackerCounts) -> Row:
            rate, enough = rules.rates(counts.failed_motion, counts.tracked_motion)
            evaluated = counts.failed_motion + counts.tracked_motion
            return Row(rate, enough, counts.failed_motion, evaluated)

        chart = self._rate_chart(
            title="Track loss by target motion",
            panels=self._tracker_panels(row),
            columns=self._bins.motion_labels,
            xlabel="Largest shift per frame over %d frames (fraction of diagonal)" % self._window,
            scale=MOTION_SCALE)
        return self._trimmed(chart)

    def by_size_and_motion(self) -> Chart:
        """Failure rate by size (rows) and motion (columns), a panel per category."""
        labels, groups = self._bins.joint_rows()
        panels = [self._category_panel(category, members, labels, groups) for category, members in self._categories]

        chart = self._rate_chart(
            title="Track loss by target size and motion",
            panels=panels,
            columns=self._bins.motion_labels,
            xlabel=JOINT_MOTION_AXIS,
            scale=MOTION_SCALE,
            layout=Layout.GRID,
            ylabel=JOINT_SIZE_AXIS,
            blocked_note="no tracker of the category can start at this size "
                         "(one that cannot is left out of the row)",
            nodata_note="fewer than %d frames per tracker" % self._rules.minimum)
        return self._trimmed(chart, rows=True)

    def crashes(self) -> Chart | None:
        """Share of start attempts that crashed, by target size; ``None`` if every cell
        would show zero."""
        rules = self._rules

        def row(counts: TrackerCounts) -> Row:
            share, enough = rules.crash_share(counts)
            return Row(share, enough, counts.crashed_size, counts.start_attempts)

        panels = self._tracker_panels(row)
        if not any(np.any(panel.filled & (panel.values >= SMALLEST_SHARE)) for panel in panels):
            return None

        chart = Chart(
            title="Crashes when starting",
            subtitle="share of start attempts that crashed, %%, by target size (%s)" % self._sequence_count(),
            columns=self._bins.size_labels,
            panels=panels,
            xlabel=SIZE_AXIS,
            measure="Crashed start attempts (%)",
            scale=PERCENT_SCALE,
            fmt=percent_text,
            count_title="Crashed start attempts",
            total_title="Start attempts",
            nodata_note="fewer than %d start attempts" % rules.attempts)
        return self._trimmed(chart)

    # -- parts ---------------------------------------------------------------------------

    def _sequence_count(self) -> str:
        return plural(self._sequences, "sequence")

    def _note(self) -> str:
        """Subtitle of the rate charts: the unit, and the share of the failures that
        happened with the target out of view and are therefore left out."""
        note = "failures per %d evaluated frames, %s (darker is more stable)" % (PER_FRAMES, self._sequence_count())

        failures = sum(counts.failures for counts in self._counts.values())
        unseen = sum(counts.unseen_failures for counts in self._counts.values())
        if unseen <= 0 or failures <= 0:
            return note

        share = 100 * unseen / failures
        shown_share = "under 1%" if share < 1 else "%.0f%%" % share
        return note + "\n%s of all failures happened with the target out of view and are left out" % shown_share

    def _rate_chart(self, **fields: Any) -> Chart:
        """A chart of failure rates; ``fields`` are the :class:`Chart` fields that differ."""
        fields.setdefault("nodata_note", "fewer than %d frames" % self._rules.minimum)

        return Chart(subtitle=self._note(), measure=RATE, fmt=rate_text,
                     count_title="Failures", total_title="Evaluated frames", **fields)

    def _tracker_panels(self, row: Callable[[TrackerCounts], Row]) -> list[Panel]:
        """A panel per category with a row per tracker."""
        panels = []

        for category, members in self._categories:
            rows = [row(self._counts[tracker.reference]) for tracker in members]
            blocked = None if rows[0].blocked is None else np.array([cells.blocked for cells in rows])

            panels.append(Panel(
                title=category,
                rows=[tracker.label for tracker in members],
                values=np.array([cells.values for cells in rows]),
                shown=np.array([cells.shown for cells in rows]),
                blocked=blocked,
                counts=np.array([cells.counts for cells in rows]),
                totals=np.array([cells.totals for cells in rows])))

        return panels

    def _category_panel(self, category: str, members: list[Tracker], labels: list[str],
                        groups: list[list[int]]) -> Panel:
        """The size-by-motion rates of a category. A tracker that cannot start at a size
        is left out of that row; the row is blocked if no tracker is left."""
        rules = self._rules
        shape = (len(groups), len(self._bins.motion) + 1)
        failures, tracked, rate = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        shown, blocked = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)

        for row, bins in enumerate(groups):
            able = []
            for tracker in members:
                counts = self._counts[tracker.reference]
                crashed = float(counts.crashed_size[bins].sum())
                started = float(counts.started_size[bins].sum())
                if not rules.unable_to_start(crashed, started):
                    able.append(counts)

            if not able:
                blocked[row] = True
                continue

            failures[row] = np.sum([counts.failed_both[bins].sum(axis=0) for counts in able], axis=0)
            tracked[row] = np.sum([counts.tracked_both[bins].sum(axis=0) for counts in able], axis=0)
            rate[row], shown[row] = rules.rates(failures[row], tracked[row], trackers=len(able))

        return Panel(title=category, rows=labels, values=rate, shown=shown, blocked=blocked, counts=failures,
                     totals=failures + tracked, subtitle=", ".join(tracker.label for tracker in members))

    def _trimmed(self, chart: Chart, rows: bool = False) -> Chart:
        """The chart without the leading and trailing columns (and rows of a grid) that
        hardly hold anything."""
        filled = [panel.filled for panel in chart.panels]
        columns = span(np.concatenate(filled), self._filled)
        if not rows:
            return chart.take(columns)

        by_row = np.array(filled).transpose(0, 2, 1)     # panels x columns x rows
        return chart.take(columns, span(by_row, self._filled))
