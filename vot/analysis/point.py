"""This module contains the implementation of point tracking performance measures."""

import math

import numpy as np
from collections.abc import Iterable
from typing import Any

from attributee import Include

from vot.tracker import Tracker
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import UnsupervisedExperiment
from vot.analysis import SeparableAnalysis, SequenceAggregator, \
    MissingResultsException, Measure, Result, Sorting
from vot.analysis.accuracy import scored_regions
from vot.region import Point, Region, SpecialCode, is_special
from vot.utilities.data import Grid

THRESHOLDS = [1, 2, 4, 8, 16]

#: Number of measures of a score: ``d_avg`` and the share of frames below every threshold.
#: A score is a tuple of these followed by the number it is taken over.
MEASURES = len(THRESHOLDS) + 1


def mean_scores(scores: Iterable[tuple[float, ...]], weights: Iterable[int]) -> tuple[float, ...]:
    """Weighted mean of several scores, measure by measure.

    :returns: The mean of every measure, followed by the sum of the weights. All zeros
        if the weights sum to zero."""
    sums = np.zeros(MEASURES, dtype=np.float64)
    total = 0

    for score, weight in zip(scores, weights):
        sums += np.asarray(score[:MEASURES], dtype=np.float64) * weight
        total += weight

    if total == 0:
        return (0.0,) * MEASURES + (0,)

    return tuple(float(measure) for measure in sums / total) + (total,)

def compute_point_accuracy(predicted: list[Region], groundtruth: list[Region | None], width: int, height: int, skip_first: bool = True) -> tuple[float, ...]:
    """Compute per-threshold accuracy and d_avg for a single point trajectory.

    For each frame where both prediction and groundtruth are valid points,
    the L2 distance is computed in a normalized coordinate space equivalent
    to 256x256 pixels, making the thresholds resolution-independent. A frame
    lost to a crash (``SpecialCode.CRASH``) with a point groundtruth is a miss
    at every threshold.

    :param predicted: Predicted trajectory as a list of regions.
    :type predicted: list
    :param groundtruth: Groundtruth trajectory as a list of regions.
    :type groundtruth: list
    :param width: Frame width in pixels.
    :type width: int
    :param height: Frame height in pixels.
    :type height: int
    :param skip_first: Skip the first valid frame (initialization). Defaults to True.
    :type skip_first: bool, optional

    :returns: Tuple of (d_avg, d_1, d_2, d_4, d_8, d_16, n_evaluated) where each d_t
        is the fraction of frames where normalized L2 error < t, and n_evaluated
        is the number of frames included in the computation.
    :rtype: tuple[float, ...]
    """
    sx = (width - 1) / 255.0
    sy = (height - 1) / 255.0

    counts = np.zeros(len(THRESHOLDS), dtype=np.float64)
    n = 0
    first_skipped = False

    for pred, gt in zip(predicted, groundtruth):
        if not isinstance(gt, Point):
            continue
        if isinstance(pred, Point):
            dx = (pred.x - gt.x) / sx
            dy = (pred.y - gt.y) / sy
            dist = float(np.sqrt(dx * dx + dy * dy))
        elif is_special(pred, SpecialCode.CRASH):
            # Lost to a crash: a miss at every threshold.
            dist = math.inf
        else:
            continue
        if skip_first and not first_skipped:
            first_skipped = True
            continue
        for i, thr in enumerate(THRESHOLDS):
            if dist < thr:
                counts[i] += 1
        n += 1

    if n == 0:
        return (0.0,) * MEASURES + (0,)

    fractions = counts / n
    d_avg = float(np.mean(fractions))
    return (d_avg,) + tuple(float(f) for f in fractions) + (n,)


class PointAccuracy(SeparableAnalysis):
    """Per-sequence point tracking accuracy. Computes d_avg and per-threshold
    accuracy scores for each tracker on each sequence."""

    experiment_type = UnsupervisedExperiment

    @property
    def _title_default(self) -> str:
        """Returns the default title of the analysis."""
        return "Point accuracy"

    def describe(self) -> tuple[Result | None, ...]:
        """Returns descriptions of the results produced by this analysis."""
        average = Measure("Average point accuracy", "d_avg", minimal=0, maximal=1, direction=Sorting.DESCENDING)
        below = [Measure("Point accuracy at %dpx" % threshold, "d_%d" % threshold, minimal=0, maximal=1,
                         direction=Sorting.DESCENDING) for threshold in THRESHOLDS]

        # The last value is the number of frames.
        return (average, *below, None)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute point accuracy for a single tracker on a single sequence.

        :param experiment: The experiment.
        :type experiment: Experiment
        :param tracker: The tracker.
        :type tracker: Tracker
        :param sequence: The sequence.
        :type sequence: Sequence
        :param dependencies: Unused.
        :type dependencies: list[Grid]

        :returns: Tuple of (d_avg, d_1, d_2, d_4, d_8, d_16, n_frames).
        :rtype: tuple[Any, ...]
        """
        assert isinstance(experiment, UnsupervisedExperiment)

        trajectories = experiment.gather(tracker, sequence)

        if len(trajectories) == 0:
            raise MissingResultsException()

        width, height = sequence.size

        scores: list[tuple[float, ...]] = []

        for o in sequence.objects():
            gt = [sequence.frame(i).object(o) for i in range(len(sequence))]
            trajectories_o = experiment.gather(tracker, sequence, objects=[o])
            if len(trajectories_o) == 0:
                continue
            # Every frame from a crash on is marked as lost to it.
            pred, _ = scored_regions(experiment, trajectories_o[0].regions())
            scores.append(compute_point_accuracy(pred, gt, width, height))

        # Every object weighs as much as it has evaluated frames.
        return mean_scores(scores, [int(score[-1]) for score in scores])


class AveragePointAccuracy(SequenceAggregator):
    """Dataset-level point tracking accuracy. Averages the per-sequence results from
    PointAccuracy over the sequences that have evaluated frames; every such sequence
    counts once."""

    analysis = Include(PointAccuracy)

    @property
    def _title_default(self) -> str:
        """Returns the default title of the analysis."""
        return "Average point accuracy"

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate per-sequence results into dataset-level scores.

        :param sequences: All sequences.
        :type sequences: list[Sequence]
        :param results: Per-sequence results from PointAccuracy.
        :type results: Grid

        :returns: Tuple of (d_avg, d_1, d_2, d_4, d_8, d_16, number of sequences).
        :rtype: tuple[Any, ...]
        """
        scores = [result for result in results if result is not None]

        return mean_scores(scores, [1 if score[-1] > 0 else 0 for score in scores])
