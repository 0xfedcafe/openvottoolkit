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

import dataclasses
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple, Sequence as TSequence, Any

import numpy as np

from attributee import Float, Include, Integer, List

from vot.analysis import (Analysis, Measure, Plot, Result,
                          MissingResultsException,
                          SequenceAggregator, Sorting,
                          SeparableAnalysis)
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import (SupervisedExperiment)
from vot.region import Region, SpecialCode, is_special
from vot.region.shapes import Rectangle, Shape
from vot.tracker import Tracker
from vot.tracker.results import Trajectory
from vot.utilities.data import Grid


class _SupervisedRunAnalysis(SeparableAnalysis):
    """Base of the analyses that read the runs of a supervised experiment for one
    tracker and one sequence."""

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    @staticmethod
    def _object_trajectories(experiment: SupervisedExperiment, tracker: Tracker,
                             sequence: Sequence) -> Iterator[tuple[str, list[Trajectory]]]:
        """The trajectories of a tracker for every object of a sequence, one per repetition.

        :raises MissingResultsException: If an object has no trajectories.

        :returns: Pairs of an object and its trajectories."""
        for obj in sequence.objects():
            trajectories = experiment.gather(tracker, sequence, objects=[obj])
            if len(trajectories) == 0:
                raise MissingResultsException()

            yield obj, trajectories


class _MarkerCount(_SupervisedRunAnalysis):
    """Counts the frames of a sequence that carry a marker: the mean over repetitions
    and objects. Subclasses choose the marker."""

    def marked(self, trajectory: Trajectory) -> list[int]:
        """The frames of a trajectory that are counted."""
        raise NotImplementedError()

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single sequence."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        objects_count: float = 0.0

        for _, trajectories in self._object_trajectories(experiment, tracker, sequence):
            count = sum(len(self.marked(trajectory)) for trajectory in trajectories)
            objects_count += count / len(trajectories)

        return objects_count / len(objects), len(sequence)


class FailureCount(_MarkerCount):
    """Count the number of failures in a sequence.

    A failure is a region annotated with ``SpecialCode.FAILURE`` by the experiment.
    """

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of failures"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Failures", "F", 0, None, Sorting.ASCENDING),

    def marked(self, trajectory: Trajectory) -> list[int]:
        """The frames of the counted tracking failures."""
        return trajectory.failures()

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

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the analysis for a list of sequences. The aggregation is done by
        summing the number of failures for each sequence.

        :param sequences: The list of sequences to aggregate.
        :type sequences: list[Sequence]
        :param results: The results of the analysis for each sequence.
        :type results: Grid

        :returns: The aggregated failure count.
        :rtype: tuple[Any, ...]"""

        return self._sum_column(results, 0),


class CrashCount(_MarkerCount):
    """Count the number of tracker process crashes in a sequence.

    A crash is a region annotated with ``SpecialCode.CRASH`` by
    :class:`vot.experiment.multirun.SupervisedExperiment` when ``runtime``
    raised a :class:`TrackerException` during ``initialize`` or ``update``.
    """

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Number of crashes"

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return Measure("Crashes", "C", 0, None, Sorting.ASCENDING),

    def marked(self, trajectory: Trajectory) -> list[int]:
        """The frames of the crashes."""
        return trajectory.crashes()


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

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Sum the per-sequence crash counts.

        :returns: ``(total_crashes,)``."""

        return self._sum_column(results, 0),


class SequenceFailureCurve(_SupervisedRunAnalysis):
    """Per-frame cumulative robustness / failure / crash curves for a sequence.

    Three curves per (tracker, sequence), indexed by frame: the running count of tracking
    failures ``F(t)``, of crashes ``C(t)`` and of all interruptions ``R(t) = F(t) + C(t)``.
    The endpoints match :class:`FailureCount`, :class:`CrashCount` and the per-sequence
    robustness; averaged over repetitions and objects like :class:`FailureCount`.
    """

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

    @staticmethod
    def _marks_per_frame(marked: list[int], length: int) -> np.ndarray:
        """How many of the marked frames fall on each of the first ``length`` frames."""
        marks = np.zeros(length, dtype=float)
        for frame in marked:
            if frame < length:
                marks[frame] += 1
        return marks

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the cumulative curves for a single sequence.

        :returns: ``(robustness, failures, crashes, frames)``, the first three as
            per-frame lists with ``robustness[t] == failures[t] + crashes[t]``."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        length = len(sequence)
        failure_increments = np.zeros(length, dtype=float)
        crash_increments = np.zeros(length, dtype=float)

        for _, trajectories in self._object_trajectories(experiment, tracker, sequence):
            object_failures = np.zeros(length, dtype=float)
            object_crashes = np.zeros(length, dtype=float)

            for trajectory in trajectories:
                object_failures += self._marks_per_frame(trajectory.failures(), length)
                object_crashes += self._marks_per_frame(trajectory.crashes(), length)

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
        x1, y1, x2, y2 = region.bounds()
        x, y, w, h = float(x1), float(y1), float(x2 - x1), float(y2 - y1)

    if w <= 0 and h <= 0:
        return None

    return x + w / 2, y + h / 2, math.hypot(w, h)


class FrameState(NamedTuple):
    """The state of the target in one frame, as the bins it falls into."""

    visible: bool
    """The target is in view, so it has a size."""

    moving: bool
    """The target is in view and its motion is known."""

    size: int
    """Bin of the diagonal; of no meaning unless ``visible``."""

    motion: int
    """Bin of the motion; of no meaning unless ``moving``."""


@dataclass(frozen=True)
class TargetState:
    """Size and motion of the target in every frame of a sequence."""

    diagonal: np.ndarray
    """Diagonal of the box in pixels; NaN where the target is not in view."""

    motion: np.ndarray
    """Largest shift of the box centre between consecutive frames within the last
    frames, as a fraction of the diagonal; NaN where it is not known."""

    @classmethod
    def of(cls, groundtruth: TSequence[Region | None], window: int) -> "TargetState":
        """The state of a target from its region in every frame.

        :param groundtruth: Region of the target per frame.
        :param window: Number of frames over which the largest shift is taken."""
        frames = len(groundtruth)
        diagonal = np.full(frames, np.nan)
        centre = np.full((frames, 2), np.nan)

        for frame, region in enumerate(groundtruth):
            extent = region_extent(region)
            if extent is not None:
                centre[frame] = extent[:2]
                diagonal[frame] = extent[2]

        shift = cls._shifts(centre, diagonal)
        return cls(diagonal, cls._largest_recent(shift, window))

    @staticmethod
    def _shifts(centre: np.ndarray, diagonal: np.ndarray) -> np.ndarray:
        """Shift of the centre from the previous frame, as a fraction of the diagonal
        there; NaN if the target is missing in either frame."""
        shift = np.full(len(diagonal), np.nan)

        if len(diagonal) > 1:
            step = centre[1:] - centre[:-1]
            shift[1:] = np.hypot(step[:, 0], step[:, 1]) / diagonal[:-1]

        return shift

    @staticmethod
    def _largest_recent(shift: np.ndarray, window: int) -> np.ndarray:
        """The largest known shift within the last ``window`` frames, per frame."""
        largest = np.full(len(shift), np.nan)

        for frame in range(len(shift)):
            recent = shift[max(0, frame - window + 1):frame + 1]
            known = recent[~np.isnan(recent)]
            if known.size:
                largest[frame] = known.max()

        return largest

    def binned(self, size_edges: list[float], motion_edges: list[float]) -> list[FrameState]:
        """The state of every frame as bins; ``n`` edges cut ``n + 1`` bins."""
        visible = ~np.isnan(self.diagonal)
        moving = visible & ~np.isnan(self.motion)

        # An unknown value lands in bin 0; ``visible`` and ``moving`` tell it apart.
        size = np.digitize(np.nan_to_num(self.diagonal), size_edges)
        motion = np.digitize(np.nan_to_num(self.motion), motion_edges)

        return [FrameState(bool(visible[frame]), bool(moving[frame]), int(size[frame]), int(motion[frame]))
                for frame in range(len(self.diagonal))]


@dataclass
class StateCounts:
    """What :class:`FailureStates` counts for a tracker on a sequence. Every count is
    added with a weight, which averages over repetitions and objects. Counts of several
    sequences add up."""

    tracked_size: np.ndarray
    failed_size: np.ndarray
    started_size: np.ndarray
    crashed_size: np.ndarray
    tracked_motion: np.ndarray
    failed_motion: np.ndarray
    tracked_both: np.ndarray
    failed_both: np.ndarray

    failures: float = 0.0
    unseen_failures: float = 0.0        # with the target out of view
    crashes: float = 0.0
    tracking_crashes: float = 0.0       # during a tracking run, not while starting
    tracked: float = 0.0

    @classmethod
    def empty(cls, sizes: int, motions: int) -> "StateCounts":
        """Counts of nothing, for the given numbers of size and motion bins."""
        return cls(tracked_size=np.zeros(sizes), failed_size=np.zeros(sizes),
                   started_size=np.zeros(sizes), crashed_size=np.zeros(sizes),
                   tracked_motion=np.zeros(motions), failed_motion=np.zeros(motions),
                   tracked_both=np.zeros((sizes, motions)), failed_both=np.zeros((sizes, motions)))

    @classmethod
    def from_result(cls, result: tuple[Any, ...]) -> "StateCounts":
        """The counts from a result of :class:`FailureStates`: the reverse of :meth:`result`."""
        (tracked_size, failed_size, started_size, crashed_size, tracked_motion, failed_motion,
         tracked_both, failed_both, totals, _) = result
        failures, unseen_failures, crashes, tracking_crashes, tracked = totals

        def array(values: Any) -> np.ndarray:
            return np.asarray(values, dtype=float)

        return cls(tracked_size=array(tracked_size), failed_size=array(failed_size),
                   started_size=array(started_size), crashed_size=array(crashed_size),
                   tracked_motion=array(tracked_motion), failed_motion=array(failed_motion),
                   tracked_both=array(tracked_both), failed_both=array(failed_both),
                   failures=failures, unseen_failures=unseen_failures, crashes=crashes,
                   tracking_crashes=tracking_crashes, tracked=tracked)

    @classmethod
    def summed(cls, results: Iterable[tuple[Any, ...] | None], sizes: int, motions: int) -> "StateCounts":
        """Adds up results of :class:`FailureStates`, e.g. of the sequences of a tracker;
        a missing result (``None``) adds nothing."""
        total = cls.empty(sizes, motions)

        for result in results:
            if result is not None:
                total = total + cls.from_result(result)

        return total

    def __add__(self, other: "StateCounts") -> "StateCounts":
        names = [field.name for field in dataclasses.fields(self)]
        return StateCounts(*(getattr(self, name) + getattr(other, name) for name in names))

    @property
    def start_attempts(self) -> np.ndarray:
        """Start attempts by size: those that crashed and those that did not."""
        return self.crashed_size + self.started_size

    def started(self, target: FrameState, weight: float) -> None:
        """The tracker was (re)initialized."""
        if target.visible:
            self.started_size[target.size] += weight

    def crashed(self, target: FrameState, weight: float, tracking: bool) -> None:
        """The tracker crashed, during a tracking run or while starting."""
        self.crashes += weight

        if tracking:
            self.tracking_crashes += weight
        elif target.visible:
            self.crashed_size[target.size] += weight

    def failed(self, target: FrameState, weight: float) -> None:
        """The tracker lost the target."""
        self.failures += weight

        if not target.visible:
            self.unseen_failures += weight
            return

        self.failed_size[target.size] += weight
        if target.moving:
            self.failed_motion[target.motion] += weight
            self.failed_both[target.size, target.motion] += weight

    def tracked_frame(self, target: FrameState, weight: float) -> None:
        """The tracker reported a region."""
        if not target.visible:
            return

        self.tracked += weight
        self.tracked_size[target.size] += weight
        if target.moving:
            self.tracked_motion[target.motion] += weight
            self.tracked_both[target.size, target.motion] += weight

    def result(self, length: int) -> tuple[Any, ...]:
        """The counts in the order that :class:`FailureStates` documents."""
        totals = [self.failures, self.unseen_failures, self.crashes, self.tracking_crashes, self.tracked]

        return (self.tracked_size.tolist(), self.failed_size.tolist(), self.started_size.tolist(),
                self.crashed_size.tolist(), self.tracked_motion.tolist(), self.failed_motion.tolist(),
                self.tracked_both.tolist(), self.failed_both.tolist(), totals, length)


class FailureStates(_SupervisedRunAnalysis):
    """Count failures, crashes and tracked frames by the state of the target.

    Every failure of a supervised run is attributed to the size (box diagonal, pixels)
    and motion (see :class:`TargetState`) of the target in the frame where it happened.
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

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return "Failures by target state"

    def describe(self) -> tuple[Result | None, ...]:
        """Histograms for the heatmap report only: nothing to show in a table or a plot."""
        return (None,) * 10

    @staticmethod
    def _count_run(counts: StateCounts, trajectory: Trajectory, targets: list[FrameState], weight: float) -> None:
        """Adds what happened in every frame of one run to the counts."""
        failures = set(trajectory.failures())
        running = False   # inside a tracking run

        for frame, (region, target) in enumerate(zip(trajectory.regions(), targets)):
            if is_special(region, SpecialCode.INITIALIZATION):
                running = True
                counts.started(target, weight)

            elif is_special(region, SpecialCode.CRASH):
                counts.crashed(target, weight, tracking=running)
                running = False

            elif is_special(region, SpecialCode.FAILURE) and frame in failures:
                running = False
                counts.failed(target, weight)

            elif isinstance(region, Shape):
                counts.tracked_frame(target, weight)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the counts for a single sequence."""

        assert isinstance(experiment, SupervisedExperiment)

        objects = sequence.objects()
        length = len(sequence)
        counts = StateCounts.empty(len(self.size_bins) + 1, len(self.motion_bins) + 1)

        for obj, trajectories in self._object_trajectories(experiment, tracker, sequence):
            groundtruth = [sequence.object(obj, frame) for frame in range(length)]
            state = TargetState.of(groundtruth, self.window)
            targets = state.binned(list(self.size_bins), list(self.motion_bins))
            weight = 1.0 / (len(trajectories) * len(objects))

            for trajectory in trajectories:
                self._count_run(counts, trajectory, targets, weight)

        return counts.result(length)
