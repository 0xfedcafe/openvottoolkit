"""This module contains the implementation of the accuracy-robustness analysis and EAO
analysis for the multistart experiment."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Sequence as TSequence, Any

import numpy as np

from attributee import Integer, Boolean, Float, Include, String

from vot.tracker import Tracker, Trajectory
from vot.dataset import Sequence
from vot.dataset.proxy import FrameMapSequence
from vot.experiment import Experiment
from vot.experiment.multistart import MultiStartExperiment, find_anchors
from vot.region import calculate_overlaps
from vot.analysis import MissingResultsException, Measure, Result, Plot, Analysis, Axes, \
    Sorting, SeparableAnalysis, Curve, Point, SequenceAggregator
from vot.utilities.data import Grid

def compute_eao_partial(overlaps: list[list[float]], success: list[bool], curve_length: int) -> tuple[list[float], list[float]]:
    """Compute the EAO curve for a single sequence. The curve is computed as the average
    overlap at each frame.

    :param overlaps: List of overlaps for each frame.
    :type overlaps: list[list[float]]
    :param success: List of success flags for each frame.
    :type success: list[bool]
    :param curve_length: Length of the curve.
    :type curve_length: int

    :returns: EAO curve and per-frame active counts.
    :rtype: tuple[list[float], list[float]]"""
    phi: list[float] = curve_length * [0.0]
    active: list[float] = curve_length * [0.0]

    for o, succeeded in zip(overlaps, success):

        o_array = np.array(o)

        for j in range(1, curve_length):

            if j < len(o):
                phi[j] += float(np.mean(o_array[1:j+1]))
                active[j] += 1
            elif not succeeded:
                phi[j] += float(np.sum(o_array[1:len(o)]) / (j - 1))
                active[j] += 1

    phi = [p / a if a > 0 else 0.0 for p, a in zip(phi, active)]
    return phi, active

@dataclass(frozen=True)
class AnchorRun:
    """One run of a multistart experiment: from an anchor to an end of the sequence."""

    anchor: int
    """Frame of the sequence the run starts at."""

    length: int
    """Number of frames of the run."""

    overlaps: list[float]
    """Overlap with the groundtruth in every frame of the run."""

    progress: int
    """Frames the tracker held on for; ``length`` if it did not fail."""

    @property
    def tracked_overlap(self) -> float:
        """Sum of the overlaps until the tracker failed."""
        return sum(self.overlaps[0:self.progress])


class _AnchorAnalysis(SeparableAnalysis):
    """Base of the analyses of the runs of a multistart experiment on one sequence.
    Holds their options and reads the runs."""

    experiment_type = MultiStartExperiment

    burnin = Integer(default=10, val_min=0)
    grace = Integer(default=10, val_min=0)
    bounded = Boolean(default=True)
    threshold = Float(default=0.1, val_min=0, val_max=1)
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")

    def _progress(self, proxy: Sequence, overlaps: list[float]) -> int:
        """Number of frames until the tracker failed: its overlap stayed at the threshold
        or below for ``grace`` frames in a row with the target in view."""
        grace = self.grace

        for j, overlap in enumerate(overlaps):
            gt_j = proxy.groundtruth(j)
            if overlap <= self.threshold and gt_j is not None and not gt_j.is_empty():
                grace = grace - 1
                if grace == 0:
                    return j + 1 - self.grace  # subtract since we need actual point of the failure
            else:
                grace = self.grace

        return len(proxy)

    def _runs(self, experiment: MultiStartExperiment, tracker: Tracker, sequence: Sequence) -> Iterator[AnchorRun]:
        """The runs of a tracker on a sequence: forward from every anchor, then backward.

        :raises RuntimeError: If the sequence has no anchors.
        :raises MissingResultsException: If a run is not stored."""
        results = experiment.results(tracker, sequence)

        forward, backward = find_anchors(sequence, experiment.anchor)

        if not forward and not backward:
            raise RuntimeError("Sequence does not contain any anchors")

        for i, reverse in [(f, False) for f in forward] + [(f, True) for f in backward]:
            name = "%s_%08d" % (sequence.name, i)

            if not Trajectory.exists(results, name):
                raise MissingResultsException()

            if reverse:
                proxy: Sequence = FrameMapSequence(sequence, list(reversed(range(0, i + 1))))
            else:
                proxy = FrameMapSequence(sequence, list(range(i, len(sequence))))

            trajectory = Trajectory.read(results, name)

            masks = proxy.object(self.ignore_masks)

            proxy_groundtruth = proxy.groundtruth()
            assert proxy_groundtruth is not None, f"Missing groundtruth for proxy sequence {name}"

            overlaps = calculate_overlaps(trajectory.regions(), proxy_groundtruth, proxy.size if self.bounded else None, ignore=masks)

            yield AnchorRun(i, len(proxy), overlaps, self._progress(proxy, overlaps))


class AccuracyRobustness(_AnchorAnalysis):
    """This analysis computes accuracy and robustness measures for the multistart
    experiment."""

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "AR Analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Return the description of the analysis."""
        return Measure("Accuracy", "A", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("Robustness", "R", minimal=0, direction=Sorting.DESCENDING), \
             Point("AR plot", dimensions=2, abbreviation="AR",
                minimal=(0, 0), maximal=(1, 1), labels=("Robustness", "Accuracy"), trait="ar"), \
             None, None

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the accuracy-robustness for each sequence.

        :returns: Accuracy, robustness, AR curve, robustness, length of the sequence.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, MultiStartExperiment)

        robustness: float = 0.0
        accuracy: float = 0.0
        total: int = 0

        for run in self._runs(experiment, tracker, sequence):
            robustness += run.progress  # simplified original equation: len(proxy) * (progress / len(proxy))
            accuracy += run.tracked_overlap
            total += run.length

        ar = (robustness / total, accuracy / robustness if robustness > 0 else 0.0)

        return accuracy / robustness if robustness > 0 else 0.0, robustness / total, ar, robustness, len(sequence)

class AverageAccuracyRobustness(SequenceAggregator):
    """This analysis computes the average accuracy-robustness curve for the multistart
    experiment."""

    analysis = Include(AccuracyRobustness)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the results of the analysis.

        :param sequences: List of sequences.
        :type sequences: list[Sequence]
        :param results: Grid of results.
        :type results: Grid

        :returns: Aggregated results.
        :rtype: tuple[Any, ...]"""
        total_accuracy = 0
        total_robustness = 0
        weight_accuracy = 0
        weight_robustness = 0

        for accuracy, robustness, _, accuracy_w, robustness_w in results:
            total_accuracy += accuracy * accuracy_w
            total_robustness += robustness * robustness_w
            weight_accuracy += accuracy_w
            weight_robustness += robustness_w

        ar = (total_robustness / weight_robustness, total_accuracy / weight_accuracy)

        return total_accuracy / weight_accuracy, total_robustness / weight_robustness, ar, weight_accuracy, weight_robustness

class MultiStartFragments(_AnchorAnalysis):
    """This analysis computes per-fragment success and accuracy curves for the
    multistart experiment."""

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "Fragment Analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Return the description of the analysis."""
        return Curve("Success", 2, "Sc", minimal=(0, 0), maximal=(1,1), trait="points"), Curve("Accuracy", 2, "Ac", minimal=(0, 0), maximal=(1,1), trait="points")

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single sequence. The sequence must contain at
        least one anchor.

        :returns: The success and the accuracy of every run, by the position of its anchor.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, MultiStartExperiment)

        accuracy: list[tuple[float, float]] = []
        success: list[tuple[float, float]] = []

        for run in self._runs(experiment, tracker, sequence):
            position = run.anchor / len(sequence)

            success.append((position, run.progress / run.length))
            accuracy.append((position, run.tracked_overlap / run.length))

        return success, accuracy

# TODO: remove high
class EAOCurves(_AnchorAnalysis):
    """This analysis computes the expected average overlap curve for the multistart
    experiment."""

    high = Integer()

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "EAO Curve"

    def describe(self) -> tuple[Result | None, ...]:
        """Return the description of the analysis."""
        return Plot("Expected average overlap", "EAO", minimal=0, maximal=1, wrt="frames", trait="eao"),

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single sequence. The sequence must contain at
        least one anchor.

        :returns: The EAO curve of the sequence with its active counts, and its weight.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, MultiStartExperiment)

        overlaps_all: list[list[float]] = []
        success_all: list[bool] = []

        for run in self._runs(experiment, tracker, sequence):
            overlaps = run.overlaps
            failed = run.progress < len(overlaps)

            if failed:
                # A tracker that failed during the run scores zero from there on.
                overlaps = overlaps[:run.progress] + (len(overlaps) - run.progress) * [0.0]

            overlaps_all.append(overlaps)
            success_all.append(not failed)

        return compute_eao_partial(overlaps_all, success_all, self.high), 1

#TODO: remove high
class EAOCurve(SequenceAggregator):
    """This analysis computes the expected average overlap curve for the multistart
    experiment.

    It is an aggregator of the curves for individual sequences.
    """

    curves = Include(EAOCurves)

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.curves,)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the results of the analysis for multiple sequences. The sequences
        must contain at least one anchor.

        :param sequences: List of sequences.
        :type sequences: list[Sequence]
        :param results: Grid of results.
        :type results: Grid

        :returns: Results of the analysis.
        :rtype: tuple[Any, ...]"""

        eao_curve = self.curves.high * [0.0]
        eao_weights = self.curves.high * [0.0]

        for (seq_eao_curve, eao_active), seq_w in results:
            for i, (eao_, active_) in enumerate(zip(seq_eao_curve, eao_active)):
                eao_curve[i] += eao_ * active_ * seq_w
                eao_weights[i] += active_ * seq_w

        return [eao_ / w_ if w_ > 0 else 0 for eao_, w_ in zip(eao_curve, eao_weights)],

class EAOScore(Analysis):
    """This analysis computes the expected average overlap score for the multistart
    experiment.

    It does this by computing the EAO curve and then integrating it.
    """

    experiment_type = MultiStartExperiment

    low = Integer()
    high = Integer()
    eaocurve = Include(EAOCurve)

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "EAO analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Return the description of the analysis."""
        return Measure("Expected average overlap", "EAO", minimal=0, maximal=1, direction=Sorting.DESCENDING),

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.eaocurve,)

    def compute(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence], dependencies: list[Grid]) -> Grid:
        """Compute the analysis for multiple sequences. The sequences must contain at
        least one anchor.

        :param experiment: Experiment.
        :type experiment: Experiment
        :param trackers: List of trackers.
        :type trackers: list[Tracker]
        :param sequences: List of sequences.
        :type sequences: list[Sequence]
        :param dependencies: List of dependencies.
        :type dependencies: list[Grid]

        :returns: Grid of results.
        :rtype: Grid"""

        return dependencies[0].foreach(lambda x, i, j: (float(np.mean(x[0][self.low:self.high + 1])), ))

    @property
    def axes(self) -> Axes:
        """Return the axes of the analysis."""
        return Axes.TRACKERS

