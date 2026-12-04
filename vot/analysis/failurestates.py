"""Failures by the state of the target, for supervised experiments.

:class:`FailureStates` bins the failures, crashes and tracked frames of a run by the size
and the motion of the target, so failure *rates* can be compared.
:class:`TargetState` is the size and motion of the target per frame,
:class:`StateEdges` the edges of the bins and :class:`StateCounts` what the analysis counts.
"""

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import NamedTuple, Sequence as TSequence, Any

import numpy as np
import numpy.typing as npt

from attributee import Float, Integer, List

from vot.analysis import Counts, Result
from vot.analysis.failures import SupervisedRunAnalysis
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import SupervisedExperiment
from vot.region import Region, SpecialCode, is_special
from vot.region.shapes import Shape, region_extent
from vot.tracker import Tracker
from vot.tracker.results import Trajectory
from vot.utilities.data import Grid

#: Default number of frames over which the motion of a target is taken.
MOTION_WINDOW = 5

#: A value for every frame of a sequence (NaN where it is not known), or a selection of them.
PerFrame = npt.NDArray[np.float64]

#: Weighted counts per bin, along the size axis, the motion axis or both.
Histogram = npt.NDArray[np.float64]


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

    diagonal: PerFrame
    """Diagonal of the box in pixels; NaN where the target is not in view."""

    motion: PerFrame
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

    @classmethod
    def of_object(cls, sequence: Sequence, obj: str, window: int) -> "TargetState":
        """The state of one object of a sequence."""
        return cls.of([sequence.object(obj, frame) for frame in range(len(sequence))], window)

    @staticmethod
    def _shifts(centre: PerFrame, diagonal: PerFrame) -> PerFrame:
        """Shift of the centre from the previous frame, as a fraction of the diagonal
        there; NaN if the target is missing in either frame."""
        shift = np.full(len(diagonal), np.nan)

        if len(diagonal) > 1:
            step = centre[1:] - centre[:-1]
            shift[1:] = np.hypot(step[:, 0], step[:, 1]) / diagonal[:-1]

        return shift

    @staticmethod
    def _largest_recent(shift: PerFrame, window: int) -> PerFrame:
        """The largest known shift within the last ``window`` frames, per frame."""
        largest = np.full(len(shift), np.nan)

        for frame in range(len(shift)):
            recent = shift[max(0, frame - window + 1):frame + 1]
            known = recent[~np.isnan(recent)]
            if known.size:
                largest[frame] = known.max()

        return largest

    def binned(self, size_edges: list[float], motion_edges: list[float]) -> list[FrameState]:
        """The state of every frame as bins; ``n`` edges cut ``n + 1`` bins.

        :raises ValueError: If the edges do not increase: the bins would be labelled wrongly."""
        for edges in (size_edges, motion_edges):
            if any(later <= earlier for earlier, later in zip(edges, edges[1:])):
                raise ValueError("Bin edges must increase, got {}".format(edges))

        visible = ~np.isnan(self.diagonal)
        moving = visible & ~np.isnan(self.motion)

        # An unknown value lands in bin 0; ``visible`` and ``moving`` tell it apart.
        size = np.digitize(np.nan_to_num(self.diagonal), size_edges)
        motion = np.digitize(np.nan_to_num(self.motion), motion_edges)

        return [FrameState(bool(visible[frame]), bool(moving[frame]), int(size[frame]), int(motion[frame]))
                for frame in range(len(self.diagonal))]


@dataclass(frozen=True)
class StateEdges:
    """Bin edges for the size and for the motion of a target."""

    size: list[float]
    motion: list[float]

    @classmethod
    def balanced(cls, targets: Iterable[TargetState], sizes: int, motions: int) -> "StateEdges":
        """Edges that put about the same number of frames into every bin.

        :param targets: The targets the bins are for, e.g. of all sequences of a dataset.
        :param sizes: Number of size bins.
        :param motions: Number of motion bins."""
        diagonals: list[PerFrame] = []
        shifts: list[PerFrame] = []

        for target in targets:
            visible = ~np.isnan(target.diagonal)
            diagonals.append(target.diagonal[visible])
            shifts.append(target.motion[visible])

        return cls(cls._quantiles(diagonals, sizes), cls._quantiles(shifts, motions))

    @staticmethod
    def _quantiles(values: list[PerFrame], bins: int) -> list[float]:
        """Edges that cut the known values into ``bins`` parts of equal count, rounded to
        two significant digits. Fewer edges if values repeat, none without values."""
        known = np.concatenate(values) if values else np.empty(0)
        known = known[~np.isnan(known)]
        if not known.size:
            return []

        cuts = np.quantile(known, np.arange(1, bins) / bins)
        return sorted({float(np.format_float_positional(cut, precision=2, fractional=False))
                       for cut in cuts if cut > 0})


def _histogram(*axes: str) -> Any:
    """Declares a histogram field of :class:`StateCounts` with bins along the given
    axes: size, motion or both."""
    return field(metadata={"axes": axes})


@dataclass
class StateCounts(Counts):
    """The counts of :class:`FailureStates` for one tracker on one sequence.

    Every event is added with a weight, so that the counts are means over repetitions
    and objects. The counts of several sequences can be added up.

    The fields are declared in the order of the analysis result: the histograms, then
    the totals."""

    tracked_size: Histogram = _histogram("size")
    failed_size: Histogram = _histogram("size")
    started_size: Histogram = _histogram("size")
    crashed_size: Histogram = _histogram("size")
    tracked_motion: Histogram = _histogram("motion")
    failed_motion: Histogram = _histogram("motion")
    tracked_both: Histogram = _histogram("size", "motion")
    failed_both: Histogram = _histogram("size", "motion")

    failures: float = 0.0
    unseen_failures: float = 0.0        # with the target out of view
    crashes: float = 0.0
    tracking_crashes: float = 0.0       # during a tracking run, not while starting
    tracked: float = 0.0

    @classmethod
    def _histograms(cls) -> list[dataclasses.Field[Histogram]]:
        return [counted for counted in dataclasses.fields(cls) if "axes" in counted.metadata]

    @classmethod
    def _totals(cls) -> list[dataclasses.Field[float]]:
        return [counted for counted in dataclasses.fields(cls) if "axes" not in counted.metadata]

    @classmethod
    def empty(cls, sizes: int, motions: int) -> "StateCounts":
        """All-zero counts with the given numbers of size and motion bins."""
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

    @property
    def start_attempts(self) -> Histogram:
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
    ``n`` bin edges give ``n + 1`` bins. The edges have to be given: the same ones for
    all sequences that are compared (:meth:`StateEdges.balanced` proposes some).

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

    size_bins = List(Float(val_min=0),
                     description="Edges of the size bins: diagonal of the target, in pixels, ascending.")
    motion_bins = List(Float(val_min=0),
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
            state = TargetState.of_object(sequence, obj, self.window)
            targets = state.binned(list(self.size_bins), list(self.motion_bins))
            weight = 1.0 / (len(trajectories) * len(objects))

            for trajectory in trajectories:
                self._count_run(counts, trajectory, targets, weight)

        return counts.result(length)
