"""Referral tracking accuracy analysis.

The accuracy of a sequence is the mean overlap (IoU) over all prompts and all annotated
frames; the accuracy of a tracker is the mean over its sequences, weighted by their
length by default.

How a frame counts:
  - unknown groundtruth (the frame is not annotated): left out;
  - empty groundtruth mask (the object is annotated as absent): overlap 1 if the
    prediction is empty too, otherwise 0;
  - otherwise: the overlap of the two masks, without the pixels of the ignore mask.

Only masks are compared: a prediction that is not a mask counts as empty, and a frame
whose groundtruth is not a mask is left out.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from attributee import Boolean, Include, String

from vot.analysis import (Measure, Result, MissingResultsException, SequenceAggregator,
                          Sorting, SeparableAnalysis, is_special)
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.experiment.referral import ReferralExperiment
from vot.region import Region, SpecialCode
from vot.region.shapes import Mask
from vot.tracker import Tracker
from vot.utilities.data import Grid

#: A region drawn on the whole frame, (height, width): True on the pixels it covers.
FrameMask = npt.NDArray[np.bool_]


def _render_mask(region: Region | None, height: int, width: int) -> FrameMask | None:
    """Render a region into a (H, W) bool numpy array, cut to the image. Returns None
    if the region is not a mask.
    """
    if not isinstance(region, Mask):
        return None
    m = region.mask
    if m.size == 0:
        return np.zeros((height, width), dtype=bool)
    ox, oy = region.offset
    out = np.zeros((height, width), dtype=bool)
    h0, w0 = m.shape
    x0, y0 = max(ox, 0), max(oy, 0)
    x1, y1 = min(ox + w0, width), min(oy + h0, height)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = m[y0 - oy:y1 - oy, x0 - ox:x1 - ox].astype(bool)
    return out


def _per_frame_iou(gt_mask: FrameMask, pred_mask: FrameMask,
                   ignore_mask: FrameMask | None = None) -> float:
    """IoU between two (H, W) bool arrays, without the pixels of the ignore mask.

    Empty-mask convention, for what is left of the masks:
      both empty -> 1.0
      gt empty, pred non-empty -> 0.0
      gt non-empty, pred empty -> 0.0
      otherwise -> standard IoU (intersection / union).
    """
    if ignore_mask is not None:
        gt_mask = gt_mask & ~ignore_mask
        pred_mask = pred_mask & ~ignore_mask

    gt_any = bool(gt_mask.any())
    pr_any = bool(pred_mask.any())

    if not gt_any and not pr_any:
        return 1.0
    if not gt_any or not pr_any:
        return 0.0
    inter = np.logical_and(gt_mask, pred_mask).sum()
    union = np.logical_or(gt_mask, pred_mask).sum()
    return float(inter) / float(union)


class ReferralSequenceAccuracy(SeparableAnalysis):
    """Per-sequence accuracy for referral experiments.

    The mean IoU over every (prompt, frame) pair with an annotated frame; the module
    docstring says how a frame counts. 0 if there is no such pair.
    """

    experiment_type = ReferralExperiment

    ignore_masks = String(default="_ignore",
        description="Object id whose regions are treated as ignore masks.")
    filter_tag = String(default=None,
        description="Only count frames carrying this tag.")

    @property
    def _title_default(self) -> str:
        return "Referral sequence accuracy"

    def describe(self) -> tuple[Result | None, ...]:
        return Measure(self.title, "", 0, 1, Sorting.DESCENDING),

    def subcompute(self, experiment: Experiment, tracker: Tracker,
                   sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        assert isinstance(experiment, ReferralExperiment)

        trajectories = experiment.gather(tracker, sequence)
        if len(trajectories) == 0:
            raise MissingResultsException()

        objects = [o for o in sequence.objects() if not o.startswith("_")]
        assert len(objects) == 1, f"Referral expects single-object sequences, got {objects}"
        groundtruth = sequence.object(objects[0])
        assert groundtruth is not None, f"Missing groundtruth for object {objects[0]}"
        ignore_regions = sequence.object(self.ignore_masks)

        W, H = sequence.size

        frame_mask = sequence.tag_mask(self.filter_tag, collapse_empty=True)

        # Pre-render GT and ignore masks once (shared across prompts).
        gt_arrays: list[FrameMask | None] = []
        annotated: list[bool] = []
        for i, gt in enumerate(groundtruth):
            if is_special(gt, SpecialCode.UNKNOWN):
                gt_arrays.append(None)
                annotated.append(False)
                continue
            if frame_mask is not None and not frame_mask[i]:
                gt_arrays.append(None)
                annotated.append(False)
                continue
            gt_arrays.append(_render_mask(gt, H, W))
            annotated.append(gt_arrays[-1] is not None)

        ig_arrays: list[FrameMask | None] = [None] * len(groundtruth)
        if ignore_regions is not None:
            for i, ig in enumerate(ignore_regions):
                if isinstance(ig, Mask):
                    ig_arrays[i] = _render_mask(ig, H, W)

        all_overlaps: list[float] = []

        for trajectory in trajectories:
            assert trajectory is not None   # gather leaves a missing prompt out unless asked to pad
            pred_regions = trajectory.regions()
            for i in range(len(groundtruth)):
                if not annotated[i]:
                    continue
                gm = gt_arrays[i]
                assert gm is not None
                # A trajectory that ends early has no prediction for the rest.
                pred_region = pred_regions[i] if i < len(pred_regions) else None
                pm = _render_mask(pred_region, H, W)
                if pm is None:
                    pm = np.zeros((H, W), dtype=bool)
                all_overlaps.append(_per_frame_iou(gm, pm, ig_arrays[i]))

        return (float(np.mean(all_overlaps)) if all_overlaps else 0.0),


class ReferralAverageAccuracy(SequenceAggregator):
    """Average referral accuracy across sequences.

    The mean of the sequence accuracies. With ``weighted`` a sequence weighs as much as
    it has frames, annotated or not and whatever the number of its prompts, as in the
    official toolkit. Sequences without results are left out.
    """

    analysis = Include(ReferralSequenceAccuracy)
    weighted = Boolean(default=True,
        description="Weight a sequence by its number of frames.")

    @property
    def _title_default(self) -> str:
        return "Referral accuracy"

    def describe(self) -> tuple[Result | None, ...]:
        return Measure(self.title, "", 0, 1, Sorting.DESCENDING),

    def aggregate(self, sequences: list[Sequence],
                  results: Grid) -> tuple[Any, ...]:
        return self._mean_column(sequences, results, 0, self.weighted),


