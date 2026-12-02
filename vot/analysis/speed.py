"""Speed / FPS analyses.

Built on the per-frame timing recorded by the experiments (the trajectory ``time``
property, stored as ``<results>_time.value``): per-tracker, per-sequence and aggregated
speed measures and a per-frame FPS curve.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from attributee import Include, Integer

from vot.analysis import (
    Analysis,
    Measure,
    MissingResultsException,
    Plot,
    Result,
    SeparableAnalysis,
    SequenceAggregator,
    Sorting,
)
from vot.experiment import Experiment
from vot.experiment.multirun import MultiRunExperiment
from vot.experiment.multistart import MultiStartExperiment
from vot.dataset import Sequence
from vot.tracker import Tracker
from vot.utilities.data import Grid
from vot.tracker.results import Trajectory

# Experiment types whose ``gather`` returns full-length trajectories with per-frame ``time``.
_SPEED_EXPERIMENTS = (MultiRunExperiment, MultiStartExperiment)


@dataclass(frozen=True)
class SpeedMetrics:
    """Average frame rate and frame time for a tracker run.

    ``frames`` is the number of timed updates behind the averages. Metrics are pooled
    (total samples over total time), so ``fps == 1000 / time_ms`` always holds. A run with
    no usable timings is all zeros and carries no weight."""

    fps: float = 0.0
    time_ms: float = 0.0
    frames: int = 0

    @classmethod
    def from_sequence_result(cls, result: tuple[Any, ...]) -> "SpeedMetrics":
        """Reads a :meth:`SequenceSpeed.subcompute` result tuple
        ``(fps, time_ms, per_frame_fps, samples)``, discarding the per-frame curve."""
        fps, time_ms, _, frames = result
        return cls(fps or 0.0, time_ms or 0.0, frames)

    def measures(self) -> tuple[float | None, float | None]:
        """The frame rate and the frame time, or ``None`` for both if nothing was timed,
        so that an untimed tracker is not ranked."""
        if self.frames == 0:
            return None, None
        return self.fps, self.time_ms

    @staticmethod
    def pooled(metrics: list["SpeedMetrics"]) -> "SpeedMetrics":
        """Pools several metrics: total samples over total time.

        A mean of the frame rates would overstate the speed and disagree with the frame
        time. Metrics without samples are skipped; all zeros if none has any."""
        usable = [metric for metric in metrics if metric.frames > 0 and metric.time_ms > 0]
        samples = sum(metric.frames for metric in usable)
        if samples <= 0:
            return SpeedMetrics()
        time_ms = sum(metric.time_ms * metric.frames for metric in usable) / samples
        return SpeedMetrics(1000.0 / time_ms, time_ms, samples)


def frame_time(trajectory: Trajectory, frame: int) -> float | None:
    """The ``time`` the tracker spent on a frame, in seconds, or ``None`` if none is stored."""
    properties = trajectory.properties(frame)
    value = properties.get("time")
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _per_frame_times(trajectory: Trajectory) -> list[tuple[int, float]]:
    """Returns ``(frame_index, elapsed_seconds)`` for every frame with a positive ``time``.

    Frame indices are kept, so sparse timings (a realtime run skips most frames) stay at
    their real position in a plot.

    :param trajectory: The tracker trajectory to inspect.
    :returns: A list of ``(frame_index, elapsed_seconds)`` for every frame with a usable timing.
    """
    pairs: list[tuple[int, float]] = []
    for index in range(len(trajectory)):
        elapsed = frame_time(trajectory, index)
        if elapsed is not None and elapsed > 0:
            pairs.append((index, elapsed))
    return pairs


def compute_speed(trajectory: Trajectory, skip_initial: int = 5,
                  initializations: Iterable[int] | None = None) -> tuple[SpeedMetrics, list[tuple[int, float]]]:
    """Computes average FPS, average frame time and per-frame FPS for a single trajectory.

    The averages cover updates only: (re)initialization frames are excluded, and
    ``skip_initial`` drops the first update samples the tracker processed (warmup,
    counted in samples, not frames). FPS is pooled, so ``fps == 1000 / time_ms``. The
    per-frame curve keeps every positive-time sample at its frame index.

    :param trajectory: The tracker trajectory to inspect.
    :param skip_initial: Number of leading update samples to discard before averaging. Defaults to 5.
    :param initializations: Frames to leave out as initializations. Defaults to the
        initialization frames of ``trajectory``.

    :returns: The averaged :class:`SpeedMetrics` (all zeros when no update samples exist)
        and the per-frame FPS curve, a list of ``(frame_index, fps)`` pairs (empty when
        no usable timings exist).
    :rtype: tuple[SpeedMetrics, list[tuple[int, float]]]
    """
    pairs = _per_frame_times(trajectory)
    if not pairs:
        return SpeedMetrics(), []

    per_frame_fps = [(frame, 1.0 / elapsed) for frame, elapsed in pairs]

    excluded = set(trajectory.markers()[0] if initializations is None else initializations)
    samples = [(frame, elapsed) for frame, elapsed in pairs if frame not in excluded]
    if not samples:
        return SpeedMetrics(), per_frame_fps

    # In processing order: a run moves away from its first initialization, and a
    # backward multistart run goes down to frame 0.
    first = min(excluded, default=0)
    samples.sort(key=lambda sample: abs(sample[0] - first))

    tail = samples[skip_initial:] if len(samples) > skip_initial else samples
    times_array = np.asarray([t for _, t in tail], dtype=float)
    fps = float(len(tail) / np.sum(times_array))
    time_ms = float(np.mean(times_array) * 1000.0)
    return SpeedMetrics(fps, time_ms, len(tail)), per_frame_fps


def _timed_runs(experiment: Experiment, tracker: Tracker, sequence: Sequence) -> list[tuple[Trajectory, set[int]]]:
    """One timed trajectory per run of a tracker, with the frames on which it initialized
    an object.

    In a multi-object run every object's trajectory holds the time of the whole frame, so
    the first stored one gives the times of the run and the others add their
    initializations: each frame is counted once."""
    assert isinstance(experiment, _SPEED_EXPERIMENTS)

    if isinstance(experiment, MultiStartExperiment) or len(sequence.objects()) < 2:
        trajectories = [t for t in experiment.gather(tracker, sequence) if t is not None]
        return [(trajectory, set(trajectory.markers()[0])) for trajectory in trajectories]

    per_object = [experiment.gather(tracker, sequence, objects=[obj], pad=True) for obj in sequence.objects()]

    runs: list[tuple[Trajectory, set[int]]] = []
    for repetition in zip(*per_object):
        stored = [trajectory for trajectory in repetition if trajectory is not None]
        if not stored:
            continue

        initializations = set().union(*(trajectory.markers()[0] for trajectory in stored))
        runs.append((stored[0], initializations))

    return runs


class SequenceSpeed(SeparableAnalysis):
    """Per-tracker, per-sequence speed analysis.

    Emits the average FPS, the average frame time (milliseconds) and a per-frame FPS
    curve for each (tracker, sequence) pair.
    """

    experiment_type = _SPEED_EXPERIMENTS

    skip_initial = Integer(default=5, val_min=0,
                           description="Number of leading update samples excluded from the average (warmup); "
                                       "initialization frames are always excluded.")

    @property
    def _title_default(self) -> str:
        """Returns the title of the analysis used in reports."""
        return "Speed"

    def describe(self) -> tuple[Result | None, ...]:
        """Returns the result descriptors emitted by :meth:`subcompute`."""
        return Measure("Average FPS", "FPS", minimal=0, direction=Sorting.DESCENDING), \
            Measure("Average frame time (ms)", "ms", minimal=0, direction=Sorting.ASCENDING), \
            Plot("Per-frame FPS", "FPS", wrt="frame", minimal=0, trait="fps"), \
            None

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence,
                   dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes speed metrics for a single tracker / sequence pair.

        :param experiment: The experiment context (a :class:`MultiRunExperiment` or :class:`MultiStartExperiment`).
        :type experiment: Experiment
        :param tracker: Tracker being analysed.
        :type tracker: Tracker
        :param sequence: Sequence being analysed.
        :type sequence: Sequence
        :param dependencies: Dependencies of the analysis (unused).
        :type dependencies: list[Grid]

        :raises MissingResultsException: When no trajectory files exist for the pair.
        :returns: ``(average_fps, average_time_ms, per_frame_fps, samples)``, where
            ``samples`` is the number of timed updates the averages cover (over all runs).
            The averages are ``None`` when no update was timed.
        :rtype: tuple[Any, ...]
        """
        timed_runs = _timed_runs(experiment, tracker, sequence)
        if len(timed_runs) == 0:
            raise MissingResultsException()

        # Merge samples by absolute frame index: multistart anchor runs cover different
        # slices of the sequence. Frames covered by several trajectories are averaged.
        merged: dict[int, list[float]] = {}
        runs: list[SpeedMetrics] = []

        for trajectory, initializations in timed_runs:
            metrics, curve = compute_speed(trajectory, self.skip_initial, initializations)
            runs.append(metrics)
            for frame, fps in curve:
                merged.setdefault(frame, []).append(fps)

        # Pool the repetitions: total samples over total time.
        combined = SpeedMetrics.pooled(runs)

        per_frame_fps = sorted((frame, sum(values) / len(values)) for frame, values in merged.items())

        fps, time_ms = combined.measures()
        return fps, time_ms, per_frame_fps, combined.frames


class AverageSpeed(SequenceAggregator):
    """Aggregates :class:`SequenceSpeed` results into a single per-tracker FPS / time pair.

    The sequences are pooled: the frame time is the mean over every timed update of the
    dataset and the frame rate is its reciprocal, so the two always agree.
    """

    analysis = Include(SequenceSpeed)

    @property
    def _title_default(self) -> str:
        """Returns the title of the analysis used in reports."""
        return "Average Speed"

    def dependencies(self) -> tuple[Analysis, ...]:
        """Declares the per-sequence dependency analysis."""
        return (self.analysis,)

    def describe(self) -> tuple[Result | None, ...]:
        """Returns the aggregated result descriptors."""
        return Measure("Average FPS", "FPS", minimal=0, direction=Sorting.DESCENDING), \
            Measure("Average frame time (ms)", "ms", minimal=0, direction=Sorting.ASCENDING), \
            None

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregates per-sequence speed measurements into a single tracker-level pair.

        :param sequences: List of sequences in the aggregation.
        :type sequences: list[Sequence]
        :param results: A grid row holding one :class:`SequenceSpeed` tuple per sequence.
        :type results: Grid

        :returns: ``(average_fps, average_time_ms, None)``, the averages ``None`` when no
            update was timed. The third slot is reserved by the descriptor tuple.
        :rtype: tuple[Any, ...]
        """
        metrics = [SpeedMetrics.from_sequence_result(entry) for entry in results if entry is not None]
        fps, time_ms = SpeedMetrics.pooled(metrics).measures()
        return fps, time_ms, None
