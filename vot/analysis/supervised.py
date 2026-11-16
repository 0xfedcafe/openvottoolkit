"""This module constans common analysis routines for supervised experiment, e.g.
Accuracy-Robustness and EAO as defined in VOT papers."""

import math
from typing import Sequence as TSequence, Any

import numpy as np
import numpy.typing as npt

from attributee import Integer, Boolean, Float, Include

from vot.tracker import Tracker
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.multirun import SupervisedExperiment
from vot.region import Region, SpecialCode, calculate_overlaps
from vot.analysis import MissingResultsException, Measure, Result, Point, is_special, Plot, Analysis, \
    Sorting, SeparableAnalysis, SequenceAggregator, TrackerSeparableAnalysis, Axes
from vot.utilities.data import Grid

def compute_accuracy(trajectory: list[Region], sequence: Sequence, burnin: int = 10,
    ignore_unknown: bool = True, bounded: bool = True) -> tuple[float, int]:
    """Computes accuracy of a tracker on a given sequence. Accuracy is defined as mean
    overlap of the tracker region with the groundtruth region. The overlap is computed
    only for frames where the tracker is not in initialization or failure state. The
    overlap is computed only for frames after the burnin period.

    :param trajectory: Tracker trajectory.
    :type trajectory: list[Region]
    :param sequence: Sequence to compute accuracy on.
    :type sequence: Sequence
    :param burnin: Burnin period. Defaults to 10.
    :type burnin: int, optional
    :param ignore_unknown: Ignore unknown regions. Defaults to True.
    :type ignore_unknown: bool, optional
    :param bounded: Clip overlaps to the image bounds (``sequence.size``). Defaults to True.
    :type bounded: bool, optional

    :returns: Mean overlap (accuracy) and the number of frames it was averaged over.
    :rtype: tuple[float, int]"""

    groundtruth = sequence.groundtruth()
    if groundtruth is None:
        return 0.0, 0
    overlaps = np.asarray(calculate_overlaps(trajectory, groundtruth, sequence.size if bounded else None), dtype=np.float64)
    mask = np.ones(len(overlaps), dtype=bool)

    for i, region in enumerate(trajectory):
        if is_special(region, SpecialCode.UNKNOWN) and ignore_unknown:
            mask[i] = False
        elif is_special(region, SpecialCode.INITIALIZATION):
            for j in range(i, min(len(trajectory), i + burnin)):
                mask[j] = False
        elif is_special(region, SpecialCode.FAILURE) or is_special(region, SpecialCode.CRASH):
            mask[i] = False

    if any(mask):
        return float(np.mean(overlaps[mask])), int(np.sum(mask))
    return 0.0, 0

def compute_eao_curve(overlaps: list[list[float]], weights: list[float], success: list[bool], min_length: int = 0) -> npt.NDArray:
    """Computes EAO curve from a list of overlaps, weights and success flags.

    The curve extends to at least ``min_length`` columns: failed runs are zero-padded
    to any length by definition (their masked running mean becomes ``sum/N_s``), so a
    curve no longer ends at the longest observed run. Without this, averaging a score
    interval that outlives every run silently drops the small tail values and inflates
    the score of frequently-failing trackers.

    :param overlaps: Per-run overlap sequences.
    :type overlaps: list[list[float]]
    :param weights: Weight of each run.
    :type weights: list[float]
    :param success: Per-run flag, False if the tracker failed during the run.
    :type success: list[bool]
    :param min_length: Minimum number of curve columns; columns where no run is active
        (beyond every failed and successful run) are NaN.
    :type min_length: int

    :returns: Expected average overlap at each frame.
    :rtype: npt.NDArray"""
    max_length = max(max([len(el) for el in overlaps]), min_length)
    total_runs = len(overlaps)
    
    overlaps_array = np.zeros((total_runs, max_length), dtype=np.float32)
    mask_array = np.zeros((total_runs, max_length), dtype=np.float32)  # mask out frames which are not considered in EAO calculation
    weights_vector = np.reshape(np.array(weights, dtype=np.float32), (len(weights), 1))  # weight of each run

    for i, (o, succeeded) in enumerate(zip(overlaps, success)):
        overlaps_array[i, :len(o)] = np.array(o)
        if not succeeded:
            # tracker has failed during this run - fill zeros until the end of the run
            mask_array[i, :] = 1
        else:
            # tracker has successfully tracked to the end - consider only this part of the sequence
            mask_array[i, :len(o)] = 1

    overlaps_array_sum = overlaps_array.copy()
    for j in range(1, overlaps_array_sum.shape[1]):
        overlaps_array_sum[:, j] = np.mean(overlaps_array[:, 1:j+1], axis=1)

    # Columns with no active run (a tracker that never failed, past its longest
    # success) are 0/0 -> NaN: the definition removes all segments there.
    with np.errstate(invalid='ignore'):
        return np.sum(weights_vector * overlaps_array_sum * mask_array, axis=0) / np.sum(mask_array * weights_vector, axis=0)
    
class AccuracyRobustness(SeparableAnalysis):
    """Accuracy-Robustness analysis of a supervised experiment on one sequence.

    Take a sequence of ``N`` frames with ``K`` stored repetitions. The experiment marks
    every frame at which a run was interrupted: in repetition ``k``, ``f_k`` frames carry
    a FAILURE marker (the overlap with the groundtruth dropped to ``failure_overlap`` or
    below) and ``c_k`` frames carry a CRASH marker (the tracker process raised or timed
    out). A frame holds at most one marker, so the two sets are disjoint, and every
    interruption is followed by exactly one reset attempt.

    * **Failures** ``F = (1/K) * sum_k f_k``
    * **Crashes** ``C = (1/K) * sum_k c_k``
    * **Robustness** ``R = F + C``, the mean number of interruptions (resets) per run.
      A tracker that never crashes has ``R = F``, the robustness of the official toolkit.
    * **Accuracy** ``A``, the mean over repetitions of the mean overlap on the frames
      that are neither markers nor within ``burnin`` frames after an initialization.
    * **AR point** ``(exp(-S * R / N), A)`` with ``S = sensitivity``.

    Robustness is a count per run, not a rate: it is not divided by the number of
    frames. ``F`` and ``C`` are reported so the cause of the resets stays visible.
    """

    sensitivity = Float(default=30, val_min=1)
    burnin = Integer(default=10, val_min=0)
    ignore_unknown = Boolean(default=True)
    bounded = Boolean(default=True)

    @property
    def _title_default(self) -> str:
        """Returns title of the analysis."""
        return "AR analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Returns description of the analysis."""
        return Measure("Accuracy", "A", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("Robustness", "R", minimal=0, direction=Sorting.ASCENDING), \
             Measure("Failures", "F", minimal=0, direction=Sorting.ASCENDING), \
             Measure("Crashes", "C", minimal=0, direction=Sorting.ASCENDING), \
             Point("AR plot", dimensions=2, abbreviation="AR", minimal=(0, 0), \
                maximal=(1, 1), labels=("Robustness", "Accuracy"), trait="ar"), \
             None

    def compatible(self, experiment: Experiment) -> bool:
        """Returns True if the analysis is compatible with the experiment.

        Only SupervisedExperiment is compatible.
        """
        return isinstance(experiment, SupervisedExperiment)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes the per-sequence measures defined in the class docstring.

        ``robustness`` is formed as ``failures + crashes`` from the two reported
        means, so the three columns add up exactly.

        :returns: ``(accuracy, robustness, failures, crashes, ar, frames)``.
        """
        assert isinstance(experiment, SupervisedExperiment)

        trajectories = experiment.gather(tracker, sequence)

        if len(trajectories) == 0:
            raise MissingResultsException()

        accuracy: float = 0.0
        failures: float = 0.0
        crashes: float = 0.0
        for trajectory in trajectories:
            failures += len(trajectory.failures())
            crashes += len(trajectory.crashes())
            accuracy += compute_accuracy(trajectory.regions(), sequence, self.burnin, self.ignore_unknown, self.bounded)[0]

        failures /= len(trajectories)
        crashes /= len(trajectories)
        accuracy /= len(trajectories)
        robustness = failures + crashes

        ar = (math.exp(- (robustness / len(sequence)) * self.sensitivity), accuracy)

        return accuracy, robustness, failures, crashes, ar, len(sequence)

class AverageAccuracyRobustness(SequenceAggregator):
    """Accuracy-Robustness of a tracker over a set of sequences.

    The per-sequence measures of :class:`AccuracyRobustness` are averaged with the
    sequence length as the weight. For sequences ``s`` of ``N_s`` frames and
    ``X`` in ``{A, F, C}``::

        X = sum_s N_s * X_s / sum_s N_s

    **Robustness** is ``R = F + C``; by linearity this equals the same weighted mean of
    the per-sequence ``R_s``. It is therefore a length-weighted mean of per-run
    interruption counts: a long sequence weighs more, and the value is not a rate per
    frame. The **AR point** is ``(exp(-S * R / N_mean), A)`` with ``N_mean`` the mean
    sequence length and ``S`` the sensitivity of the wrapped analysis.
    """

    analysis = Include(AccuracyRobustness)

    @property
    def _title_default(self) -> str:
        """Returns title of the analysis."""
        return "AR Analysis"

    def dependencies(self) -> TSequence[Analysis]:
        """Returns dependencies of the analysis."""
        return (self.analysis,)

    def describe(self) -> tuple[Result | None, ...]:
        """Returns description of the analysis."""
        return Measure("Accuracy", "A", minimal=0, maximal=1, direction=Sorting.DESCENDING), \
             Measure("Robustness", "R", minimal=0, direction=Sorting.ASCENDING), \
             Measure("Failures", "F", minimal=0, direction=Sorting.ASCENDING), \
             Measure("Crashes", "C", minimal=0, direction=Sorting.ASCENDING), \
             Point("AR plot", dimensions=2, abbreviation="AR", minimal=(0, 0), \
                maximal=(1, 1), labels=("Robustness", "Accuracy"), trait="ar"), \
             None

    def compatible(self, experiment: Experiment) -> bool:
        """Returns True if the analysis is compatible with the experiment.

        Only SupervisedExperiment is compatible.
        """
        return isinstance(experiment, SupervisedExperiment)

    def aggregate(self, tracker: Tracker, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregates the per-sequence measures as defined in the class docstring.

        :returns: ``(accuracy, robustness, failures, crashes, ar, length)``.
        """

        failures: float = 0.0
        crashes: float = 0.0
        accuracy: float = 0.0
        weight_total: float = 0.0

        for a, _, f, c, _, w in results:
            failures += f * w
            crashes += c * w
            accuracy += a * w
            weight_total += w

        failures /= weight_total
        crashes /= weight_total
        accuracy /= weight_total
        robustness = failures + crashes
        length = weight_total / len(results)

        ar = (math.exp(- (robustness / length) * self.analysis.sensitivity), accuracy)

        return accuracy, robustness, failures, crashes, ar, length

class EAOCurve(TrackerSeparableAnalysis):
    """Expected Average Overlap curve analysis.

    Computes expected average overlap of a tracker on a given sequence. The overlap is
    computed only for frames where the tracker is not in initialization or failure
    state. The overlap is computed only for frames after the burnin period. The analysis
    is computed as an average of accuracy and robustness over all sequences.
    """

    burnin = Integer(default=10, val_min=0)
    bounded = Boolean(default=True)

    @property
    def _title_default(self) -> str:
        """Returns title of the analysis."""
        return "EAO Curve"

    def describe(self) -> tuple[Result | None, ...]:
        """Returns description of the analysis."""
        return Plot("Expected Average Overlap", "EAO", minimal=0, maximal=1, trait="eao"),

    def compatible(self, experiment: Experiment) -> bool:
        """Returns True if the analysis is compatible with the experiment.

        Only SupervisedExperiment is compatible.
        """
        return isinstance(experiment, SupervisedExperiment)

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Computes expected average overlap of a tracker over the supplied sequences.

        :param experiment: Experiment.
        :type experiment: Experiment
        :param tracker: Tracker.
        :type tracker: Tracker
        :param sequence: List of sequences (this analysis is separable on tracker only,
            so each part receives the entire sequence list).
        :type sequence: list[Sequence]
        :param dependencies: Dependencies.
        :type dependencies: list[Grid]

        :returns: Expected average overlap curve.
        :rtype: tuple[Any, ...]"""

        assert isinstance(experiment, SupervisedExperiment)

        overlaps_all: list[list[float]] = []
        weights_all: list[float] = []
        success_all: list[bool] = []

        for one_sequence in sequence:

            trajectories = experiment.gather(tracker, one_sequence)

            if len(trajectories) == 0:
                raise MissingResultsException()

            groundtruth = one_sequence.groundtruth()
            if groundtruth is None:
                raise MissingResultsException(f"Missing groundtruth for sequence {one_sequence.name}")

            for trajectory in trajectories:

                overlaps = calculate_overlaps(trajectory.regions(), groundtruth, one_sequence.size if self.bounded else None)
                init_idxs, fail_idxs, crash_idxs = trajectory.markers()
                # Both FAILURE and CRASH terminate a tracking run for EAO
                # purposes: FAILURE is a tracker-reported loss of target,
                # CRASH is a tracker process failure — either way the run
                # ended before the tracker produced more output. An orphan
                # marker (no preceding open init) becomes a length-1 failed
                # run so the incident contributes to the curve exactly the
                # way an ``INIT@F + FAILURE@F+1`` pair would.
                terminator_idxs = sorted(fail_idxs + crash_idxs)

                if not init_idxs and not terminator_idxs:
                    # No marker at all (the tracker was never run on this trajectory):
                    # a single failed run, so it still contributes to the curve. A
                    # trajectory that only ever crashed is handled below like any
                    # other, one failed run per interruption.
                    overlaps_all.append(overlaps)
                    success_all.append(False)
                    weights_all.append(1.0)
                    continue

                term_pos = 0
                for start in init_idxs:
                    # Orphan terminators before this init each become a length-1
                    # failed run capturing the incident.
                    while term_pos < len(terminator_idxs) and terminator_idxs[term_pos] < start:
                        t = terminator_idxs[term_pos]
                        overlaps_all.append(overlaps[t:t + 1])
                        success_all.append(False)
                        weights_all.append(1.0)
                        term_pos += 1
                    if term_pos < len(terminator_idxs):
                        overlaps_all.append(overlaps[start:terminator_idxs[term_pos]])
                        success_all.append(False)
                        weights_all.append(1.0)
                        term_pos += 1
                    else:
                        # tracker was initialized, but it has not failed until the end of the sequence
                        overlaps_all.append(overlaps[start:])
                        success_all.append(True)
                        weights_all.append(1.0)

                # Trailing orphan terminators after the last init also contribute
                # one length-1 failed run each.
                while term_pos < len(terminator_idxs):
                    t = terminator_idxs[term_pos]
                    overlaps_all.append(overlaps[t:t + 1])
                    success_all.append(False)
                    weights_all.append(1.0)
                    term_pos += 1

        # Extend the curve to the longest sequence so every tracker's curve spans the
        # same domain: a score interval is then averaged over the same columns for
        # every tracker, instead of ending at each tracker's longest run.
        min_length = max(len(s) for s in sequence)
        return compute_eao_curve(overlaps_all, weights_all, success_all, min_length),

class EAOScore(Analysis):
    """Expected Average Overlap score analysis.

    The analysis is computed as an average of EAO scores over multiple sequences.
    """

    eaocurve = Include(EAOCurve)
    low = Integer()
    high = Integer()

    @property
    def _title_default(self) -> str:
        """Returns title of the analysis."""
        return "EAO analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Returns description of the analysis."""
        return Measure("Expected average overlap", "EAO", 0, 1, Sorting.DESCENDING),

    def compatible(self, experiment: Experiment) -> bool:
        """Returns True if the analysis is compatible with the experiment.

        Only SupervisedExperiment is compatible.
        """
        return isinstance(experiment, SupervisedExperiment)

    def dependencies(self) -> TSequence[Analysis]:
        """Returns dependencies of the analysis."""
        return (self.eaocurve,)

    def compute(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence], dependencies: list[Grid]) -> Grid:
        """Computes expected average overlap of a tracker on a given sequence.

        :param experiment: Experiment.
        :type experiment: Experiment
        :param trackers: List of trackers.
        :type trackers: list[Tracker]
        :param sequences: List of sequences.
        :type sequences: list[Sequence]
        :param dependencies: Dependencies.
        :type dependencies: list[Grid]

        :returns: Expected average overlap.
        :rtype: Grid"""
        # nanmean: NaN columns mean the definition removed all segments there
        # (a never-failing tracker past its longest success).
        return dependencies[0].foreach(lambda x, i, j: (float(np.nanmean(x[0][self.low:self.high + 1])), ))

    @property
    def axes(self) -> Axes:
        """Returns axes of the analysis."""
        return Axes.TRACKERS