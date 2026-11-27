"""Failure- and crash-count analyses for supervised experiments.

``FailureCount`` reports tracking failures (low-overlap loss); ``CrashCount`` reports
tracker process failures (exceptions / timeouts that the runtime recovered from).
Their sum is the robustness of :class:`vot.analysis.supervised.AccuracyRobustness`:
either kind interrupts a run and forces a reset. ``SequenceFailureCurve`` reports the
running cumulative robustness / failure / crash counts per frame. All consume the
FAILURE / CRASH :class:`vot.region.Special` markers written by
:class:`vot.experiment.multirun.SupervisedExperiment`, via the
:class:`vot.tracker.results.Trajectory` marker metrics. Failures by the size and the
motion of the target are in :mod:`vot.analysis.failurestates`.
"""

from collections.abc import Iterator
from typing import Sequence as TSequence, Any

import numpy as np

from attributee import Include

from vot.analysis import (Analysis, Measure, Plot, Result,
                          MissingResultsException,
                          SequenceAggregator, Sorting,
                          SeparableAnalysis)
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import (SupervisedExperiment)
from vot.tracker import Tracker
from vot.tracker.results import Trajectory
from vot.utilities.data import Grid


class SupervisedRunAnalysis(SeparableAnalysis):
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


class _MarkerCount(SupervisedRunAnalysis):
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

class _MarkerTotal(SequenceAggregator):
    """Sums a count over all sequences. Subclasses include the count as ``analysis``;
    the total has its title and its description."""

    analysis: _MarkerCount

    def compatible(self, experiment: Experiment) -> bool:
        """Check if the experiment is compatible with the analysis."""
        return isinstance(experiment, SupervisedExperiment)

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.analysis,)

    @property
    def _title_default(self) -> str:
        """Default title for the analysis."""
        return self.analysis._title_default

    def describe(self) -> tuple[Result | None, ...]:
        """Describe the analysis."""
        return self.analysis.describe()

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Sum the counts of the sequences.

        :returns: ``(total,)``."""
        return self._sum_column(results, 0),


class CumulativeFailureCount(_MarkerTotal):
    """Count the number of failures over all sequences.

    A failure is a region annotated with ``SpecialCode.FAILURE`` by the experiment.
    """

    analysis = Include(FailureCount)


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


class CumulativeCrashCount(_MarkerTotal):
    """Count the number of crashes over all sequences.

    A crash is a region annotated with ``SpecialCode.CRASH`` by the experiment.
    """

    analysis = Include(CrashCount)


class SequenceFailureCurve(SupervisedRunAnalysis):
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
