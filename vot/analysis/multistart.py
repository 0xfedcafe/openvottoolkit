"""This module contains the implementation of the accuracy-robustness analysis and EAO
analysis for the multistart experiment."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Sequence as TSequence, Any

import numpy as np

from attributee import Integer, Boolean, Float, Include, String

from vot.tracker import Tracker, Trajectory
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multistart import MultiStartExperiment
from vot.region import Region, calculate_overlaps
from vot.analysis import MissingResultsException, Measure, Result, Plot, Analysis, \
    Sorting, SeparableAnalysis, Curve, Point, SequenceAggregator
from vot.analysis.eao import EAOScoreBase
from vot.utilities.data import Grid

def compute_eao_partial(overlaps: list[list[float]], success: list[bool], curve_length: int) -> tuple[list[float], list[float]]:
    """Compute the EAO curve for a single sequence. Column ``j`` is the mean over the runs
    of their average overlap in the first ``j`` frames after the anchor. A run that is
    shorter counts only if it failed, with zero overlap from its end on.

    As in the official toolkit, such a padded column is divided by ``j - 1`` and not by
    ``j`` (see ``docs/details/limitations.rst``).

    :param overlaps: Overlaps of every run, one list per run.
    :param success: Whether each run ended without a failure.
    :param curve_length: Length of the curve.

    :returns: EAO curve and per-frame active counts."""
    phi: list[float] = curve_length * [0.0]
    active: list[float] = curve_length * [0.0]

    for o, succeeded in zip(overlaps, success):

        o_array = np.array(o)

        for j in range(1, curve_length):

            if j < len(o):
                phi[j] += float(np.mean(o_array[1:j+1]))
                active[j] += 1
            elif not succeeded:
                # A run of one frame has nothing to sum, and j - 1 is zero for its first column.
                if j > 1:
                    phi[j] += float(np.sum(o_array[1:len(o)]) / (j - 1))
                active[j] += 1

    phi = [p / a if a > 0 else 0.0 for p, a in zip(phi, active)]
    return phi, active

@dataclass(frozen=True)
class AnchorRun:
    """A stored run of a multistart experiment, as the analyses score it."""

    anchor: int
    """Frame of the sequence the run starts at."""

    length: int
    """Number of frames of the run."""

    overlaps: list[float]
    """Overlap with the groundtruth in every frame of the run."""

    progress: int
    """Frames the tracker held on for; ``length`` if it did not fail."""

    @property
    def failed(self) -> bool:
        """The tracker failed before the end of the run."""
        return self.progress < self.length

    @property
    def tracked_overlap(self) -> float:
        """Sum of the overlaps until the tracker failed. The anchor frame has no region,
        so it adds 0."""
        return sum(self.overlaps[0:self.progress])


class _AnchorAnalysis(SeparableAnalysis):
    """Base class for analyses of the runs of a multistart experiment on one sequence.
    Declares their shared options and reads the runs."""

    experiment_type = MultiStartExperiment

    burnin = Integer(default=10, val_min=0, description="Has no effect; kept so that stacks that set it still load.")
    grace = Integer(default=10, val_min=1)   # with 0 no run would ever fail
    bounded = Boolean(default=True)
    threshold = Float(default=0.1, val_min=0, val_max=1)
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")

    def _progress(self, groundtruth: TSequence[Region | None], overlaps: list[float]) -> int:
        """Number of frames until the tracker failed: its overlap stayed at the threshold
        or below for ``grace`` frames in a row with the target in view. The anchor frame
        is one of them, as its overlap is 0."""
        grace = self.grace

        for j, (overlap, region) in enumerate(zip(overlaps, groundtruth, strict=True)):
            if overlap <= self.threshold and region is not None and not region.is_empty():
                grace = grace - 1
                if grace == 0:
                    return j + 1 - self.grace  # subtract since we need actual point of the failure
            else:
                grace = self.grace

        return len(groundtruth)

    def _runs(self, experiment: MultiStartExperiment, tracker: Tracker, sequence: Sequence) -> Iterator[AnchorRun]:
        """The runs of a tracker on a sequence: forward from every anchor, then backward.

        :raises RuntimeError: If the sequence has no anchors.
        :raises MissingResultsException: If a run is not stored."""
        results = experiment.results(tracker, sequence)

        for span in experiment.validated_spans(sequence):
            if not Trajectory.exists(results, span.name):
                raise MissingResultsException()

            proxy = span.proxy(sequence)
            trajectory = Trajectory.read(results, span.name)

            masks = proxy.object(self.ignore_masks)

            groundtruth = proxy.groundtruth()
            assert groundtruth is not None, f"Missing groundtruth for proxy sequence {span.name}"

            overlaps = calculate_overlaps(trajectory.regions(), groundtruth, proxy.size if self.bounded else None, ignore=masks)

            yield AnchorRun(span.anchor, len(proxy), overlaps, self._progress(groundtruth, overlaps))


class AccuracyRobustness(_AnchorAnalysis):
    """This analysis computes accuracy and robustness measures for the multistart
    experiment: the mean overlap in the frames before a failure, and the share of the
    frames that came before a failure, both over all runs."""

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

        :returns: The accuracy, the robustness, both as an AR point, and their weights in
            the average: the number of frames before a failure and the length of the
            sequence."""

        assert isinstance(experiment, MultiStartExperiment)

        tracked: float = 0.0    # frames before a failure, over all runs
        overlap: float = 0.0    # summed overlap in those frames
        total: int = 0          # frames of all runs

        for run in self._runs(experiment, tracker, sequence):
            tracked += run.progress
            overlap += run.tracked_overlap
            total += run.length

        accuracy = overlap / tracked if tracked > 0 else 0.0
        robustness = tracked / total

        return accuracy, robustness, (robustness, accuracy), tracked, len(sequence)

class AverageAccuracyRobustness(SequenceAggregator):
    """This analysis computes the average accuracy and robustness, and the AR point, for
    the multistart experiment."""

    analysis = Include(AccuracyRobustness)

    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the results of the analysis.

        :param sequences: List of sequences.
        :param results: Grid of results.

        :returns: Aggregated results."""
        total_accuracy = 0
        total_robustness = 0
        weight_accuracy = 0
        weight_robustness = 0

        for accuracy, robustness, _, accuracy_w, robustness_w in results:
            total_accuracy += accuracy * accuracy_w
            total_robustness += robustness * robustness_w
            weight_accuracy += accuracy_w
            weight_robustness += robustness_w

        # Without a tracked frame or a sequence there is nothing to average: 0, as for one sequence.
        accuracy = total_accuracy / weight_accuracy if weight_accuracy > 0 else 0.0
        robustness = total_robustness / weight_robustness if weight_robustness > 0 else 0.0

        return accuracy, robustness, (robustness, accuracy), weight_accuracy, weight_robustness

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

        :returns: The success and the accuracy of every run, by the position of its anchor."""

        assert isinstance(experiment, MultiStartExperiment)

        accuracy: list[tuple[float, float]] = []
        success: list[tuple[float, float]] = []

        for run in self._runs(experiment, tracker, sequence):
            position = run.anchor / len(sequence)

            success.append((position, run.progress / run.length))
            accuracy.append((position, run.tracked_overlap / run.length))

        return success, accuracy

class EAOCurves(_AnchorAnalysis):
    """This analysis computes the expected average overlap curve for the multistart
    experiment."""

    high = Integer(description="Length of the curve: its columns are 0 to high - 1.")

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

        :returns: The EAO curve of the sequence with its active counts, and its weight."""

        assert isinstance(experiment, MultiStartExperiment)

        overlaps_all: list[list[float]] = []
        success_all: list[bool] = []

        for run in self._runs(experiment, tracker, sequence):
            overlaps = run.overlaps

            if run.failed:
                # A tracker that failed during the run scores zero from there on.
                overlaps = overlaps[:run.progress] + (len(overlaps) - run.progress) * [0.0]

            overlaps_all.append(overlaps)
            success_all.append(not run.failed)

        return compute_eao_partial(overlaps_all, success_all, self.high), 1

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
        :param results: Grid of results.

        :returns: Results of the analysis."""

        eao_curve = self.curves.high * [0.0]
        eao_weights = self.curves.high * [0.0]

        for (seq_eao_curve, eao_active), seq_w in results:
            for i, (eao_, active_) in enumerate(zip(seq_eao_curve, eao_active)):
                eao_curve[i] += eao_ * active_ * seq_w
                eao_weights[i] += active_ * seq_w

        return [eao_ / w_ if w_ > 0 else 0.0 for eao_, w_ in zip(eao_curve, eao_weights)],

class EAOScore(EAOScoreBase):
    """This analysis computes the expected average overlap score for the multistart
    experiment.

    It does this by computing the EAO curve and averaging it over the score interval.
    """

    eaocurve = Include(EAOCurve)
