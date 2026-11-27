"""Failures by the state of the target, for supervised experiments.

:class:`FailureStates` bins the failures, crashes and tracked frames of a run by the size
and the motion of the target, so failure *rates* can be compared.
:class:`TargetState` is the size and motion of the target per frame,
:class:`StateCounts` what the analysis counts.
"""

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple, Sequence as TSequence, Any

import numpy as np

from attributee import Float, Integer, List

from vot.analysis import Result
from vot.analysis.failures import SupervisedRunAnalysis
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import SupervisedExperiment
from vot.region import Region, SpecialCode, is_special
from vot.region.shapes import Shape, region_extent
from vot.tracker import Tracker
from vot.tracker.results import Trajectory
from vot.utilities.data import Grid

#: Default bin edges of :class:`FailureStates`: box diagonals in pixels, and shifts per
#: frame as a fraction of the diagonal, taken over the last ``MOTION_WINDOW`` frames.
SIZE_BINS = (4, 6, 8, 10, 12, 16, 20, 28, 40, 60)
MOTION_BINS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
MOTION_WINDOW = 5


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


def _histogram(*axes: str) -> Any:
    """A field of :class:`StateCounts` with a bin per size, per motion or per both."""
    return field(metadata={"axes": axes})


@dataclass
class StateCounts:
    """What :class:`FailureStates` counts for a tracker on a sequence. Every count is
    added with a weight, which averages over repetitions and objects. Counts of several
    sequences add up.

    The fields are in the order of the result of the analysis: the histograms, then
    the totals."""

    tracked_size: np.ndarray = _histogram("size")
    failed_size: np.ndarray = _histogram("size")
    started_size: np.ndarray = _histogram("size")
    crashed_size: np.ndarray = _histogram("size")
    tracked_motion: np.ndarray = _histogram("motion")
    failed_motion: np.ndarray = _histogram("motion")
    tracked_both: np.ndarray = _histogram("size", "motion")
    failed_both: np.ndarray = _histogram("size", "motion")

    failures: float = 0.0
    unseen_failures: float = 0.0        # with the target out of view
    crashes: float = 0.0
    tracking_crashes: float = 0.0       # during a tracking run, not while starting
    tracked: float = 0.0

    @classmethod
    def _histograms(cls) -> list[dataclasses.Field]:
        return [counted for counted in dataclasses.fields(cls) if "axes" in counted.metadata]

    @classmethod
    def _totals(cls) -> list[dataclasses.Field]:
        return [counted for counted in dataclasses.fields(cls) if "axes" not in counted.metadata]

    @classmethod
    def empty(cls, sizes: int, motions: int) -> "StateCounts":
        """Counts of nothing, for the given numbers of size and motion bins."""
        bins = {"size": sizes, "motion": motions}

        histograms: dict[str, Any] = {
            histogram.name: np.zeros([bins[axis] for axis in histogram.metadata["axes"]])
            for histogram in cls._histograms()}

        return cls(**histograms)

    @classmethod
    def from_result(cls, result: tuple[Any, ...]) -> "StateCounts":
        """The counts from a result of :class:`FailureStates`: the reverse of :meth:`result`."""
        *histograms, totals, _ = result

        counts: dict[str, Any] = {}
        for histogram, values in zip(cls._histograms(), histograms, strict=True):
            counts[histogram.name] = np.asarray(values, dtype=float)
        for total, value in zip(cls._totals(), totals, strict=True):
            counts[total.name] = value

        return cls(**counts)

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
        histograms = [getattr(self, histogram.name).tolist() for histogram in self._histograms()]
        totals = [getattr(self, total.name) for total in self._totals()]

        return (*histograms, totals, length)


class FailureStates(SupervisedRunAnalysis):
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

    The totals agree with :class:`vot.analysis.failures.FailureCount` and
    :class:`vot.analysis.failures.CrashCount`. Failures with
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
