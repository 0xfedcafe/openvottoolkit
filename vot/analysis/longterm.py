"""This module contains the implementation of the long term tracking performance
measures."""
import math
import numpy as np
from collections.abc import Iterator
from typing import Iterable, Sequence as TSequence, Any
from dataclasses import dataclass
import itertools

from attributee import Float, Integer, Boolean, Include, String

from vot.tracker import Tracker
from vot.dataset import Sequence
from vot.region import Region, SpecialCode, calculate_overlaps
from vot.region.raster import Bounds
from vot.experiment import Experiment
from vot.experiment.multirun import UnsupervisedExperiment, MultiRunExperiment
from vot.analysis import Counts, SequenceAggregator, Analysis, SeparableAnalysis, TrackerSeparableAnalysis, \
    MissingResultsException, Measure, Result, Sorting, Curve, Plot, \
    Point, is_special, filter_by_mask
from vot.analysis.accuracy import scored_regions
from vot.analysis.multirun import MultiRunAnalysis
from vot.utilities.data import Grid

def determine_thresholds(scores: Iterable[float], resolution: int) -> list[float]:
    """Determine thresholds for a given set of scores and a resolution. The thresholds
    are determined by sorting the scores and selecting the thresholds that divide the
    sorted scores into equal sized bins.

    :param scores: Scores to determine thresholds for.
    :type scores: Iterable[float]
    :param resolution: Number of thresholds to determine.
    :type resolution: int

    :returns: List of thresholds.
    :rtype: list[float]"""
    scores = [score for score in scores if not math.isnan(score)] #and not score is None]
    scores = sorted(scores, reverse=True)

    thresholds: list[float]
    if len(scores) > resolution - 2:
        delta = math.floor(len(scores) / (resolution - 2))
        idxs = np.round(np.linspace(delta, len(scores) - delta, num=resolution - 2)).astype(int)
        thresholds = [scores[idx] for idx in idxs]
    else:
        thresholds = scores

    thresholds.insert(0, math.inf)
    thresholds.insert(len(thresholds), -math.inf)

    return thresholds

def compute_tpr_curves(trajectory: list[Region], confidence: list[float], sequence: Sequence, thresholds: list[float],
    ignore_unknown: bool = True, bounded: bool = True,
    ignore_masks: list[Region] | None = None) -> tuple[list[float], list[float]]:
    """Compute the TPR curves for a given trajectory and confidence scores.

    :param trajectory: Trajectory to compute the TPR curves for.
    :type trajectory: list[Region]
    :param confidence: Confidence scores for the trajectory.
    :type confidence: list[float]
    :param sequence: Sequence to compute the TPR curves for.
    :type sequence: Sequence
    :param thresholds: Thresholds to compute the TPR curves for.
    :type thresholds: list[float]
    :param ignore_unknown: Leave out the frames in which the tracker gave no answer
        (an unknown region). Defaults to True.
    :type ignore_unknown: bool, optional
    :param bounded: Bounded evaluation. Defaults to True.
    :type bounded: bool, optional
    :param ignore_masks: Ignore masks. Defaults to None.
    :type ignore_masks: list[Region], optional

    :returns: Precision and recall arrays, one entry per threshold.
    :rtype: tuple[list[float], list[float]]"""
    assert len(trajectory) == len(confidence), "Trajectory and confidence must have the same length"
    if ignore_masks is not None:
        assert len(trajectory) == len(ignore_masks), "Trajectory and ignore masks must have the same length"

    groundtruth = sequence.groundtruth()
    if groundtruth is None:
        return len(thresholds) * [1.0], len(thresholds) * [0.0]

    overlaps = np.asarray(
        calculate_overlaps(trajectory, groundtruth, sequence.size if bounded else None, ignore=ignore_masks),
        dtype=np.float64,
    )
    confidence_arr = np.array(confidence)

    # A frame lost to a crash has no answer, which is never correct, even where the
    # target is absent.
    crashed = [is_special(region, SpecialCode.CRASH) for region in trajectory]
    overlaps[crashed] = 0

    unknown = np.array([is_special(region, SpecialCode.UNKNOWN) for region in trajectory], dtype=bool)
    counted = ~unknown if ignore_unknown else np.ones(len(trajectory), dtype=bool)

    n_visible = len([region for region in groundtruth if not is_special(region)])

    precision = len(thresholds) * [0.0]
    recall = len(thresholds) * [0.0]

    for i, threshold in enumerate(thresholds):

        subset = (confidence_arr >= threshold) & counted

        if np.sum(subset) == 0:
            precision[i] = 1
            recall[i] = 0
        else:
            precision[i] = float(np.mean(overlaps[subset]))
            recall[i] = float(np.sum(overlaps[subset]) / n_visible) if n_visible > 0 else 0.0

    return precision, recall

class _ConfidenceScores(SeparableAnalysis):
    """Computes the confidence scores for a tracker for given sequences.

    This is internal analysis and should not be used directly.
    """

    experiment_type = UnsupervisedExperiment

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Aggregate confidence scores"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return (None,)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the confidence scores for a tracker for given sequences.

        :param experiment: Experiment to compute the confidence scores for.
        :type experiment: Experiment
        :param tracker: Tracker to compute the confidence scores for.
        :type tracker: Tracker
        :param sequence: Sequence to compute the confidence scores for.
        :type sequence: Sequence
        :param dependencies: Dependencies of the analysis.
        :type dependencies: list[Grid]

        :returns: Confidence scores for the given sequence.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, UnsupervisedExperiment)

        scores_all: list[float] = []
        trajectories = experiment.gather(tracker, sequence)

        if len(trajectories) == 0:
            raise MissingResultsException("Missing results for sequence {}".format(sequence.name))

        for trajectory in trajectories:
            scores_all.extend(trajectory.confidences())

        return scores_all,

class _ConfidenceThresholds(SequenceAggregator):
    """Computes the thresholds for a tracker for given sequences.

    This is internal analysis and should not be used directly.
    """

    resolution = Integer(default=100)

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Thresholds for tracking precision/recall"

    def dependencies(self) -> TSequence[Analysis]:
        """Dependencies of the analysis."""
        return (_ConfidenceScores(),)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Computes the thresholds for a tracker for given sequences.

        :param sequences: Sequences to compute the thresholds for.
        :type sequences: list[Sequence]
        :param results: Results of the dependencies.
        :type results: Grid

        :returns: Thresholds for the given sequences.
        :rtype: tuple[Any, ...]"""

        scores = itertools.chain(*[result[0] for result in results])

        return determine_thresholds(scores, self.resolution),

class PrecisionRecallCurves(SeparableAnalysis):
    """Computes the precision/recall curves for a tracker for given sequences."""

    experiment_type = UnsupervisedExperiment

    thresholds = Include(_ConfidenceThresholds)
    ignore_unknown = Boolean(default=True, description="Leave out the frames in which the tracker gave no answer")
    bounded = Boolean(default=True, description="Bounded evaluation")
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Tracking precision/recall"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return Curve("Precision Recall curve", dimensions=2, abbreviation="PR", minimal=(0, 0), maximal=(1, 1), labels=("Recall", "Precision")), None

    def dependencies(self) -> TSequence[Analysis]:
        """Dependencies of the analysis."""
        return (self.thresholds,)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the precision/recall curves for a tracker for given sequences.

        :param experiment: Experiment to compute the precision/recall curves for.
        :type experiment: Experiment
        :param tracker: Tracker to compute the precision/recall curves for.
        :type tracker: Tracker
        :param sequence: Sequence to compute the precision/recall curves for.
        :type sequence: Sequence
        :param dependencies: Dependencies of the analysis.
        :type dependencies: list[Grid]

        :returns: Precision/recall curves for the given sequence.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, UnsupervisedExperiment)

        (thresholds,) = dependencies[0][0, 0]

        trajectories = experiment.gather(tracker, sequence)

        ignore_masks = sequence.object(self.ignore_masks)

        if len(trajectories) == 0:
            raise MissingResultsException()

        precision = len(thresholds) * [0.0]
        recall = len(thresholds) * [0.0]
        for trajectory in trajectories:
            regions, _ = scored_regions(experiment, trajectory.regions())
            pr, re = compute_tpr_curves(regions, trajectory.confidences(), sequence, thresholds, self.ignore_unknown, self.bounded, ignore_masks=ignore_masks)
            for i in range(len(thresholds)):
                precision[i] += pr[i]
                recall[i] += re[i]

        return [(pr / len(trajectories), re / len(trajectories)) for pr, re in zip(precision, recall)], thresholds

class PrecisionRecallCurve(SequenceAggregator):
    """Computes the average precision/recall curve for a tracker."""

    curves = Include(PrecisionRecallCurves)

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Tracking precision/recall average curve"

    def dependencies(self) -> TSequence[Analysis]:
        """Dependencies of the analysis."""
        return (self.curves,)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Computes the average precision/recall curve for a tracker.

        :param sequences: Sequences to compute the average precision/recall curve for.
        :type sequences: list[Sequence]
        :param results: Results of the dependencies.
        :type results: Grid

        :returns: Average precision/recall curve for the given sequences.
        :rtype: tuple[Any, ...]"""

        curve: list[tuple[float, float]] | None = None
        thresholds: list[float] | None = None
        divisor = len(results)

        for cell in results:
            if cell is None:
                continue
            partial, thresholds = cell
            if curve is None:
                curve = list(partial)
                continue
            curve = [(pr1 + pr2, re1 + re2) for (pr1, re1), (pr2, re2) in zip(curve, partial)]

        if curve is None or divisor == 0:
            return [], thresholds

        # Points are (recall, precision), matching the axis labels.
        curve = [(re / divisor, pr / divisor) for pr, re in curve]

        return curve, thresholds

class FScoreCurve(TrackerSeparableAnalysis):
    """Computes the F-score curve for a tracker."""

    experiment_type = UnsupervisedExperiment

    beta = Float(default=1, description="Beta value for the F-score")
    prcurve = Include(PrecisionRecallCurve)

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Tracking F-score curve"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return Plot("Tracking F-score curve", "F", wrt="normalized threshold", minimal=0, maximal=1), None

    def dependencies(self) -> TSequence[Analysis]:
        """Dependencies of the analysis."""
        return (self.prcurve,)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the F-score curve of a tracker from its precision/recall curve.

        :returns: The F-score at every threshold, and the thresholds."""
        pr_curve, thresholds = dependencies[0][0, 0]

        # The points of the curve are (recall, precision).
        beta2 = (self.beta * self.beta)
        f_curve = [_f_score(pr_, re_, beta2) for re_, pr_ in pr_curve]

        return f_curve, thresholds


def _f_score(pr_: float, re_: float, beta2: float) -> float:
    """F-score of one point of the curve, NaN where it is 0/0, as in the official toolkit."""
    denominator = beta2 * pr_ + re_
    if denominator == 0:
        return math.nan

    return ((1 + beta2) * pr_ * re_) / denominator


class PrecisionRecall(TrackerSeparableAnalysis):
    """Precision and recall of a tracker at the threshold with its best F-score."""

    experiment_type = UnsupervisedExperiment

    prcurve = Include(PrecisionRecallCurve)
    fcurve = Include(FScoreCurve)

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Tracking precision/recall"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return Measure("Precision", "Pr", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("Recall", "Re", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("F Score", "F", minimal=0, maximal=1, direction=Sorting.DESCENDING)

    def dependencies(self) -> TSequence[Analysis]:
        """Dependencies of the analysis."""
        return (self.prcurve, self.fcurve)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the precision and the recall of a tracker at the threshold with its
        best F-score.

        :returns: ``(precision, recall, F-score)``."""
        pr_curve, _ = dependencies[0][0, 0]
        f_curve, _ = dependencies[1][0, 0]

        f_score = max(f_curve)
        re_score, pr_score = pr_curve[f_curve.index(f_score)]

        return pr_score, re_score, f_score


@dataclass(frozen=True)
class FrameCounts(Counts):
    """Per-frame outcome tally for a long-term trajectory.

    Each frame where the target is present is classified as ``tracking`` (overlap
    above threshold), ``failure`` (predicted but off-target) or ``miss`` (predicted
    empty or lost to a crash); each frame where the target is absent as ``notice``
    (correctly empty) or ``hallucination`` (predicted present or lost to a crash). Fields
    are floats so averaged tallies are representable."""

    tracking: float = 0.0
    failure: float = 0.0
    miss: float = 0.0
    hallucination: float = 0.0
    notice: float = 0.0

    @property
    def present(self) -> float:
        """Frames where the target is present (tracking + failure + miss)."""
        return self.tracking + self.failure + self.miss

    @property
    def absent(self) -> float:
        """Frames where the target is absent (notice + hallucination)."""
        return self.notice + self.hallucination

    @property
    def non_reported_error(self) -> float | None:
        """Fraction of present frames reported empty, or None if never present."""
        return self.miss / self.present if self.present > 0 else None

    @property
    def drift_rate_error(self) -> float | None:
        """Fraction of present frames tracked off-target, or None if never present."""
        return self.failure / self.present if self.present > 0 else None

    def absence_detection_quality(self, threshold: float) -> float | None:
        """Fraction of absent frames correctly reported empty, or None if there are
        at most ``threshold`` absent frames."""
        return self.notice / self.absent if self.absent > threshold else None


def count_frames(trajectory: list[Region], groundtruth: list[Region],
    bounds: Bounds | None = None, threshold: float | None = 0,
    ignore_masks: list[Region] | None = None) -> FrameCounts:
    """Classifies every frame of a trajectory against the groundtruth.

    :param trajectory: Trajectory of the tracker.
    :type trajectory: list[Region]
    :param groundtruth: Groundtruth trajectory.
    :type groundtruth: list[Region]
    :param bounds: Bounds of the sequence.
    :type bounds: Bounds | None
    :param threshold: Threshold for the overlap.
    :type threshold: float | None
    :param ignore_masks: Ignore masks.
    :type ignore_masks: list[Region] | None

    :returns: Per-frame outcome tally.
    :rtype: FrameCounts"""

    assert len(trajectory) == len(groundtruth), "Trajectory and groundtruth must have the same length"

    if ignore_masks is not None:
        assert len(trajectory) == len(ignore_masks), "Trajectory and ignore masks must have the same length"

    overlaps = np.array(calculate_overlaps(trajectory, groundtruth, bounds, ignore=ignore_masks))
    if threshold is None: threshold = -1.0

    tracking = failure = miss = hallucination = notice = 0

    for i, (region_tr, region_gt) in enumerate(zip(trajectory, groundtruth)):
        if (is_special(region_gt, SpecialCode.UNKNOWN)):
            continue
        # A frame lost to a crash has no answer, which is never correct.
        crashed = is_special(region_tr, SpecialCode.CRASH)
        if region_gt.is_empty():
            if region_tr.is_empty() and not crashed:
                notice += 1
            else:
                hallucination += 1
        else:
            if overlaps[i] > threshold and not crashed:
                tracking += 1
            else:
                if region_tr.is_empty():
                    miss += 1
                else:
                    failure += 1

    return FrameCounts(tracking, failure, miss, hallucination, notice)


def mean_frame_counts(trajectories: TSequence[Iterable[Region]], groundtruth: list[Region],
    bounds: Bounds | None, ignore_masks: list[Region] | None,
    frame_mask: list[bool] | None, threshold: float = 0) -> FrameCounts:
    """Averages :func:`count_frames` over a set of runs for one object, applying the
    optional per-frame filter to every trajectory."""
    gt_regions = filter_by_mask(groundtruth, frame_mask)
    masks = filter_by_mask(ignore_masks, frame_mask)
    assert gt_regions is not None

    counts: list[FrameCounts] = []
    for trajectory in trajectories:
        traj_regions = filter_by_mask(trajectory, frame_mask)
        assert traj_regions is not None
        counts.append(count_frames(traj_regions, gt_regions, bounds=bounds, threshold=threshold, ignore_masks=masks))
    return FrameCounts.mean(counts)

class SafeAverage(object):
    """Running average that ignores ``None`` contributions and reports ``None``
    when no values were added (avoiding division-by-zero)."""

    def __init__(self) -> None:
        self._sum: float = 0.0
        self._count: int = 0

    def add(self, value: float | None) -> None:
        if value is None:
            return
        self._sum += value
        self._count += 1

    def average(self) -> float | None:
        if self._count == 0:
            return None
        return self._sum / self._count

    def empty(self) -> bool:
        return self._count == 0

class _FrameCountAnalysis(MultiRunAnalysis):
    """Base class for analyses of the frame counts of a tracker on one sequence.
    Declares their shared options and counts the frames of every object."""

    threshold = Float(default=0.0, val_min=0, val_max=1)
    bounded = Boolean(default=True)
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")
    filter_tag = String(default=None, description="Filter tag for the analysis.")

    def _object_counts(self, experiment: MultiRunExperiment, tracker: Tracker, sequence: Sequence) -> Iterator[FrameCounts]:
        """The frame counts of every object of a sequence, averaged over its runs."""
        bounds = sequence.size if self.bounded else None
        ignore_masks = sequence.object(self.ignore_masks)
        frame_mask = sequence.tag_mask(self.filter_tag)

        for obj, trajectories in self._object_trajectories(experiment, tracker, sequence):
            object_groundtruth = sequence.object(obj)
            assert object_groundtruth is not None, f"Missing groundtruth for object {obj}"

            # Every frame from a crash on is marked as lost to it.
            runs = [scored_regions(experiment, trajectory)[0] for trajectory in trajectories]
            yield mean_frame_counts(runs, object_groundtruth, bounds, ignore_masks, frame_mask, self.threshold)


class CountFrames(_FrameCountAnalysis):
    """Counts the number of frames where the tracker is correct, fails, misses,
    hallucinates or notices an object."""

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return (None,)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the number of frames where the tracker is correct, fails, misses,
        hallucinates or notices an object."""

        assert isinstance(experiment, MultiRunExperiment)

        distribution = [counts.as_tuple() for counts in self._object_counts(experiment, tracker, sequence)]

        return distribution,

class QualityAuxiliary(_FrameCountAnalysis):
    """Computes the non-reported error, drift-rate error and absence-detection
    quality."""

    absence_threshold = Integer(default=10, val_min=0)

    @property
    def _title_default(self) -> str:
        """Default title of the analysis."""
        return "Quality Auxiliary"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return Measure("Non-reported Error", "NRE", 0, 1, Sorting.ASCENDING), \
            Measure("Drift-rate Error", "DRE", 0, 1, Sorting.ASCENDING), \
            Measure("Absence-detection Quality", "ADQ", 0, 1, Sorting.DESCENDING),

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the non-reported error, drift-rate error and absence-detection
        quality.

        :returns: Non-reported error, drift-rate error and absence-detection quality.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, MultiRunExperiment)

        not_reported_error = SafeAverage()
        drift_rate_error = SafeAverage()
        absence_detection = SafeAverage()

        for counts in self._object_counts(experiment, tracker, sequence):
            not_reported_error.add(counts.non_reported_error)
            drift_rate_error.add(counts.drift_rate_error)
            absence_detection.add(counts.absence_detection_quality(self.absence_threshold))

        return not_reported_error.average(), drift_rate_error.average(), absence_detection.average(),

class AverageQualityAuxiliary(SequenceAggregator):
    """Computes the average non-reported error, drift-rate error and absence-detection
    quality."""

    analysis = Include(QualityAuxiliary)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregates the non-reported error, drift-rate error and absence-detection
        quality.

        :param sequences: Sequences.
        :type sequences: list[Sequence]
        :param results: Results.
        :type results: Grid

        :returns: Non-reported error, drift-rate error and absence-detection quality.
        :rtype: tuple[Any, ...]"""

        not_reported_error = SafeAverage()
        drift_rate_error = SafeAverage()
        absence_detection = SafeAverage()

        for nre, dre, ad in results:
            not_reported_error.add(nre)
            drift_rate_error.add(dre)
            absence_detection.add(ad)

        return not_reported_error.average(), drift_rate_error.average(), absence_detection.average(),

from vot.analysis.accuracy import SequenceAccuracy

class AccuracyRobustness(TrackerSeparableAnalysis):
    """Longterm multi-object accuracy-robustness measure."""

    experiment_type = MultiRunExperiment

    threshold = Float(default=0.0, val_min=0, val_max=1)
    bounded = Boolean(default=True)
    counts = Include(CountFrames)
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")
    filter_tag = String(default=None, description="Filter tag for the analysis.")

    def dependencies(self) -> TSequence[Analysis]:
        """Returns the dependencies of the analysis."""
        return (
            self.counts,
            SequenceAccuracy(burnin=0, threshold=self.threshold, bounded=self.bounded,
                ignore_invisible=True, ignore_unknown=False,
                ignore_masks=self.ignore_masks, filter_tag=self.filter_tag),
        )

    @property
    def _title_default(self) -> str:
        """Default title of the analysis."""
        return "Accuracy-robustness"

    def describe(self) -> tuple[Result | None, ...]:
        """Describes the analysis."""
        return Measure("Accuracy", "A", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("Robustness", "R", minimal=0, direction=Sorting.DESCENDING), \
             Point("AR plot", dimensions=2, abbreviation="AR", minimal=(0, 0), \
                maximal=(1, 1), labels=("Robustness", "Accuracy"), trait="ar")

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Averages the accuracy and the robustness of a tracker over the sequences.

        The robustness of an object is the share of the frames showing it in which it
        was tracked. The robustness of a sequence is the mean over its objects.

        :returns: ``(accuracy, robustness, (robustness, accuracy))``."""
        frame_counts, accuracies = dependencies

        accuracy = SafeAverage()
        robustness = SafeAverage()

        for counted, sequence_accuracy in zip(frame_counts, accuracies):
            if sequence_accuracy is None:
                continue

            accuracy.add(sequence_accuracy[0])

            sequence_robustness = SafeAverage()
            for object_counts in counted[0]:
                counts = FrameCounts(*object_counts)
                if counts.present > 0:
                    sequence_robustness.add(counts.tracking / counts.present)

            if not sequence_robustness.empty():
                robustness.add(sequence_robustness.average())

        return accuracy.average(), robustness.average(), (robustness.average(), accuracy.average())
