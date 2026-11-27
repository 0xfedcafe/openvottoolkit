"""Failure- and crash-count analyses for supervised experiments.

``FailureCount`` reports tracking failures (low-overlap loss); ``CrashCount`` reports
tracker process failures (exceptions / timeouts that the runtime recovered from).
Their sum is the robustness of :class:`vot.analysis.supervised.AccuracyRobustness`:
either kind interrupts a run and forces a reset. ``SequenceFailureCurve`` reports the
running cumulative robustness / failure / crash counts per frame. ``FailureStates`` bins
failures, crashes and tracked frames by target size and motion, so failure *rates*
can be compared. All consume the FAILURE / CRASH
:class:`vot.region.Special` markers written by
:class:`vot.experiment.multirun.SupervisedExperiment`, via the
:class:`vot.tracker.results.Trajectory` marker metrics.
"""

import math
from typing import Sequence as TSequence, Any

import numpy as np

from attributee import Float, Include, Integer, List

from vot.analysis import (Analysis, Measure, Plot, Result,
                          MissingResultsException,
                          SequenceAggregator, Sorting,
                          SeparableAnalysis)
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import (SupervisedExperiment)
from vot.region import Region, Special, SpecialCode
from vot.region.shapes import Rectangle, Shape
from vot.tracker import Tracker
from vot.utilities.data import Grid


class FailureCount(SeparableAnalysis):
    """Count the number of failures in a sequence.

    A failure is a region annotated with ``SpecialCode.FAILURE`` by the experiment.
    """

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of failures"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Failures", "F", 0, None, Sorting.ASCENDING),

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single sequence."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        objects_failures: float = 0.0

        for o in objects:
            trajectories = experiment.gather(tracker, sequence, objects=[o])
            if len(trajectories) == 0:
                raise MissingResultsException()

            failures = 0
            for trajectory in trajectories:
                failures = failures + len(trajectory.failures())
            objects_failures += failures / len(trajectories)

        return objects_failures / len(objects), len(sequence)

class CumulativeFailureCount(SequenceAggregator):
    """Count the number of failures over all sequences.

    A failure is a region annotated with ``SpecialCode.FAILURE`` by the experiment.
    """

    analysis = Include(FailureCount)

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.analysis,)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of failures"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Failures", "F", 0, None, Sorting.ASCENDING),

    def aggregate(self, tracker: Tracker, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the analysis for a list of sequences. The aggregation is done by
        summing the number of failures for each sequence.

        :param tracker: The tracker the results belong to.
        :type tracker: Tracker
        :param sequences: The list of sequences to aggregate.
        :type sequences: list[Sequence]
        :param results: The results of the analysis for each sequence.
        :type results: Grid

        :returns: The aggregated failure count.
        :rtype: tuple[Any, ...]"""

        return self._sum_column(results, 0),


class CrashCount(SeparableAnalysis):
    """Count the number of tracker process crashes in a sequence.

    A crash is a region annotated with ``SpecialCode.CRASH`` by
    :class:`vot.experiment.multirun.SupervisedExperiment` when ``runtime``
    raised a :class:`TrackerException` during ``initialize`` or ``update``.
    """

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of crashes"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Crashes", "C", 0, None, Sorting.ASCENDING),

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single sequence."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        objects_crashes: float = 0.0

        for o in objects:
            trajectories = experiment.gather(tracker, sequence, objects=[o])
            if len(trajectories) == 0:
                raise MissingResultsException()

            crashes = 0
            for trajectory in trajectories:
                crashes = crashes + len(trajectory.crashes())
            objects_crashes += crashes / len(trajectories)

        return objects_crashes / len(objects), len(sequence)


class CumulativeCrashCount(SequenceAggregator):
    """Count the number of crashes over all sequences.

    A crash is a region annotated with ``SpecialCode.CRASH`` by the experiment.
    """

    analysis = Include(CrashCount)

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.analysis,)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of crashes"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Crashes", "C", 0, None, Sorting.ASCENDING),

    def aggregate(self, tracker: Tracker, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Sum the per-sequence crash counts.

        :returns: ``(total_crashes,)``."""

        return self._sum_column(results, 0),


class SequenceFailureCurve(SeparableAnalysis):
    """Per-frame cumulative robustness / failure / crash curves for a sequence.

    Three curves per (tracker, sequence), indexed by frame: the running count of tracking
    failures ``F(t)``, of crashes ``C(t)`` and of all interruptions ``R(t) = F(t) + C(t)``.
    The endpoints match :class:`FailureCount`, :class:`CrashCount` and the per-sequence
    robustness; averaged over repetitions and objects like :class:`FailureCount`.
    """

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Cumulative failure curves"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Plot("Cumulative robustness", "R", wrt="frame", minimal=0), \
            Plot("Cumulative failures", "F", wrt="frame", minimal=0), \
            Plot("Cumulative crashes", "C", wrt="frame", minimal=0), \
            None

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the cumulative curves for a single sequence.

        :returns: ``(robustness, failures, crashes, frames)``, the first three as
            per-frame lists with ``robustness[t] == failures[t] + crashes[t]``."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        length = len(sequence)
        failure_increments = np.zeros(length, dtype=float)
        crash_increments = np.zeros(length, dtype=float)

        for o in objects:
            trajectories = experiment.gather(tracker, sequence, objects=[o])
            if len(trajectories) == 0:
                raise MissingResultsException()

            object_failures = np.zeros(length, dtype=float)
            object_crashes = np.zeros(length, dtype=float)
            for trajectory in trajectories:
                for frame in trajectory.failures():
                    if frame < length:
                        object_failures[frame] += 1
                for frame in trajectory.crashes():
                    if frame < length:
                        object_crashes[frame] += 1
            failure_increments += object_failures / len(trajectories)
            crash_increments += object_crashes / len(trajectories)

        failure_increments /= len(objects)
        crash_increments /= len(objects)

        cumulative_failures = np.cumsum(failure_increments)
        cumulative_crashes = np.cumsum(crash_increments)
        cumulative_robustness = cumulative_failures + cumulative_crashes

        return cumulative_robustness.tolist(), cumulative_failures.tolist(), cumulative_crashes.tolist(), length


#: Default bin edges of :class:`FailureStates`: box diagonals in pixels, and shifts per
#: frame as a fraction of the diagonal, taken over the last ``MOTION_WINDOW`` frames.
SIZE_BINS = (4, 6, 8, 10, 12, 16, 20, 28, 40, 60)
MOTION_BINS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
MOTION_WINDOW = 5


def region_extent(region: Region | None) -> tuple[float, float, float] | None:
    """Centre and diagonal ``(x, y, diagonal)`` of the bounding box of a region,
    or ``None`` if the region has no shape."""
    if not isinstance(region, Shape):
        return None
    if isinstance(region, Rectangle):
        # bounds() rounds to whole pixels: too coarse for tiny targets.
        x, y, w, h = float(region.x), float(region.y), float(region.width), float(region.height)
    else:
        try:
            x1, y1, x2, y2 = region.bounds()
        except Exception:
            return None
        x, y, w, h = float(x1), float(y1), float(x2 - x1), float(y2 - y1)
    if w <= 0 and h <= 0:
        return None
    return x + w / 2, y + h / 2, math.hypot(w, h)


def target_state(groundtruth: TSequence[Region | None], window: int) -> tuple[np.ndarray, np.ndarray]:
    """Size and motion of the target in every frame.

    :param groundtruth: Region of the target per frame.
    :param window: Number of frames over which the largest shift is taken.

    :returns: ``(diagonal, motion)``: the box diagonal in pixels, and the largest centre
        shift between consecutive frames within the last ``window`` frames, as a
        fraction of the diagonal. NaN where undefined (target not in view)."""
    frames = len(groundtruth)
    diagonal = np.full(frames, np.nan)
    centre = np.full((frames, 2), np.nan)
    for frame, region in enumerate(groundtruth):
        extent = region_extent(region)
        if extent is not None:
            centre[frame] = extent[:2]
            diagonal[frame] = extent[2]
    shift = np.full(frames, np.nan)
    if frames > 1:
        shift[1:] = np.hypot(centre[1:, 0] - centre[:-1, 0], centre[1:, 1] - centre[:-1, 1]) / diagonal[:-1]
    motion = np.full(frames, np.nan)
    for frame in range(frames):
        recent = shift[max(0, frame - window + 1):frame + 1]
        known = recent[~np.isnan(recent)]
        if known.size:
            motion[frame] = known.max()
    return diagonal, motion


class FailureStates(SeparableAnalysis):
    """Count failures, crashes and tracked frames by the state of the target.

    Every failure of a supervised run is attributed to the size (box diagonal, pixels)
    and motion (see :func:`target_state`) of the target in the frame where it happened.
    Tracked frames are counted the same way, which gives failure rates per state.
    ``n`` bin edges give ``n + 1`` bins.

    Result per tracker and sequence, averaged over repetitions and objects:

    0. ``tracked_size``: tracked frames with the target in view, per size bin;
    1. ``failed_size``: failures with the target in view, per size bin;
    2. ``started_size``: successful (re)initializations, per size bin;
    3. ``crashed_size``: crashes outside a tracking run, per size bin;
    4. ``tracked_motion`` and
    5. ``failed_motion``: as 0 and 1, per motion bin;
    6. ``tracked_both`` and
    7. ``failed_both``: as 0 and 1, size bin by motion bin;
    8. ``totals``: ``[failures, failures with the target out of view, crashes, crashes
       during tracking, tracked frames]``;
    9. the length of the sequence.

    The totals agree with :class:`FailureCount` and :class:`CrashCount`. Failures with
    the target out of view are in the totals only.
    """

    size_bins = List(Float(val_min=0), default=list(SIZE_BINS),
                     description="Edges of the size bins: diagonal of the target, in pixels, ascending.")
    motion_bins = List(Float(val_min=0), default=list(MOTION_BINS),
                       description="Edges of the motion bins: shift per frame as a fraction of the diagonal, ascending.")
    window = Integer(default=MOTION_WINDOW, val_min=1, description="Frames over which the largest shift is taken.")

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Failures by target state"

    def describe(self) -> tuple[Result | None, ...]:
        """Histograms for the heatmap report only: nothing to show in a table or a plot."""
        return (None,) * 10

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the counts for a single sequence."""

        assert isinstance(experiment, SupervisedExperiment)

        sizes, motions = len(self.size_bins) + 1, len(self.motion_bins) + 1
        tracked_size, failed_size = np.zeros(sizes), np.zeros(sizes)
        started_size, crashed_size = np.zeros(sizes), np.zeros(sizes)
        tracked_motion, failed_motion = np.zeros(motions), np.zeros(motions)
        tracked_both, failed_both = np.zeros((sizes, motions)), np.zeros((sizes, motions))
        totals = np.zeros(5)

        objects = sequence.objects()
        length = len(sequence)

        for o in objects:
            trajectories = experiment.gather(tracker, sequence, objects=[o])
            if len(trajectories) == 0:
                raise MissingResultsException()

            diagonal, motion = target_state([sequence.object(o, frame) for frame in range(length)], self.window)
            visible = ~np.isnan(diagonal)
            moving = visible & ~np.isnan(motion)
            # NaN lands in bin 0; the masks keep it out of the counts.
            size_bin = np.digitize(np.nan_to_num(diagonal), list(self.size_bins))
            motion_bin = np.digitize(np.nan_to_num(motion), list(self.motion_bins))
            weight = 1.0 / (len(trajectories) * len(objects))

            for trajectory in trajectories:
                failures = set(trajectory.failures())
                running = False   # inside a tracking run
                for frame, region in enumerate(trajectory.regions()[:length]):
                    if isinstance(region, Special):
                        if region.code == SpecialCode.INITIALIZATION:
                            running = True
                            if visible[frame]:
                                started_size[size_bin[frame]] += weight
                        elif region.code == SpecialCode.CRASH:
                            totals[2] += weight
                            if running:
                                totals[3] += weight
                            elif visible[frame]:
                                crashed_size[size_bin[frame]] += weight
                            running = False
                        elif region.code == SpecialCode.FAILURE and frame in failures:
                            running = False
                            totals[0] += weight
                            if not visible[frame]:
                                totals[1] += weight
                                continue
                            failed_size[size_bin[frame]] += weight
                            if moving[frame]:
                                failed_motion[motion_bin[frame]] += weight
                                failed_both[size_bin[frame], motion_bin[frame]] += weight
                    elif isinstance(region, Shape) and visible[frame]:
                        totals[4] += weight
                        tracked_size[size_bin[frame]] += weight
                        if moving[frame]:
                            tracked_motion[motion_bin[frame]] += weight
                            tracked_both[size_bin[frame], motion_bin[frame]] += weight

        return (tracked_size.tolist(), failed_size.tolist(), started_size.tolist(), crashed_size.tolist(),
                tracked_motion.tolist(), failed_motion.tolist(), tracked_both.tolist(), failed_both.tolist(),
                totals.tolist(), length)
