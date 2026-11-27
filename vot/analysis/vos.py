"""Video object segmentation performance measures.

This module implements the DAVIS-style region similarity (J), contour accuracy
(F), and their mean (J&F). Inputs are frame-wise region sequences. Regions are
rasterized to the supplied image size for contour evaluation; ``Mask`` regions
are the intended input, but other toolkit shapes are supported as well.
"""

from math import ceil, sqrt
from typing import Any, Callable, Sequence, cast

import numpy as np
import numpy.typing as npt
from attributee import Boolean, Float, String

from vot.analysis import (Measure, MissingResultsException, Result, SeparableAnalysis,
                          Sorting, TrackerSeparableAnalysis)
from vot.dataset import Sequence as DatasetSequence
from vot.experiment import Experiment
from vot.experiment.multirun import MultiRunExperiment
from vot.region import Region, Special, SpecialCode, calculate_overlap
from vot.region.shapes import Shape
from vot.tracker import Tracker
from vot.utilities.data import Grid

#: Frame-wise regions; ``None`` marks a frame without a region.
Regions = Sequence[Region | None]
#: Image size as ``(width, height)``.
Bounds = tuple[int, int]
BoolMask = npt.NDArray[np.bool_]
#: Signature shared by the per-object measures: ``(groundtruth, prediction, bounds, ignore)``.
Metric = Callable[[Regions, Regions, Bounds | None, Regions], float]
#: Score of one frame: ``(groundtruth, prediction, ignore)``; the prediction may be missing.
FrameScore = Callable[[Region, Region | None, Region | None], float]


def _sequence_objects(sequence: DatasetSequence) -> list[str]:
    return [object_id for object_id in sequence.objects() if not object_id.startswith("_")]


def _sequence_ignore(sequence: DatasetSequence, ignore_object: str) -> Regions:
    ignore_regions = sequence.object(ignore_object)
    if ignore_regions is None:
        return [None] * len(sequence)
    if len(ignore_regions) != len(sequence):
        raise ValueError("Ignore mask object must match sequence length")
    return ignore_regions



def _gather_multiobject_runs(experiment: MultiRunExperiment, tracker: Tracker,
                             sequence: DatasetSequence) -> list[list[dict[str, Region]]]:
    """Build frame-wise detections from the trajectories stored by an experiment."""
    objects = _sequence_objects(sequence)
    if not objects:
        raise MissingResultsException("Sequence contains no objects")

    trajectories = []
    for object_id in objects:
        runs = experiment.gather(tracker, sequence, objects=[object_id])
        if not runs:
            raise MissingResultsException("No results found for object {}".format(object_id))
        trajectories.append(runs)

    run_count = len(trajectories[0])
    if any(len(runs) != run_count for runs in trajectories[1:]):
        raise MissingResultsException("Inconsistent number of runs between objects")

    run_detections = []
    for run in range(run_count):
        frames = []
        for frame in range(len(sequence)):
            frames.append({
                object_id: trajectories[index][run].region(frame)
                for index, object_id in enumerate(objects)
            })
        run_detections.append(frames)
    return run_detections

def _validate_inputs(groundtruth: Regions, prediction: Regions) -> None:
    if len(groundtruth) != len(prediction):
        raise ValueError("Groundtruth and prediction must have the same number of frames")


def _mask(region: Region | None, width: int, height: int) -> BoolMask:
    if region is None or isinstance(region, Special):
        return np.zeros((height, width), dtype=bool)
    if not isinstance(region, Shape):
        raise TypeError("VOS measures require regions that can be rasterized")
    rendered = region.rasterize((0, 0, width - 1, height - 1))
    return np.asarray(rendered, dtype=bool)


def _apply_ignore(mask: BoolMask, ignore_region: Region | None, width: int, height: int) -> BoolMask:
    if ignore_region is None or isinstance(ignore_region, Special):
        return mask
    ignore_mask = _mask(ignore_region, width, height)
    return np.logical_and(mask, np.logical_not(ignore_mask))


def _boundary(mask: BoolMask) -> BoolMask:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = _morphology(mask, 1, dilate=False, disk=False)
    return np.logical_xor(mask, eroded)


def _morphology(mask: BoolMask, radius: int, dilate: bool, disk: bool = True) -> BoolMask:
    """Apply binary dilation or erosion using a square or disk footprint."""
    height, width = mask.shape
    padded = np.pad(mask, radius, mode="constant", constant_values=not dilate)
    result = np.zeros_like(mask, dtype=bool) if dilate else np.ones_like(mask, dtype=bool)
    for y in range(-radius, radius + 1):
        for x in range(-radius, radius + 1):
            if disk and x * x + y * y > radius * radius:
                continue
            view = padded[radius + y:radius + y + height, radius + x:radius + x + width]
            if dilate:
                result |= view
            else:
                result &= view
    return result


def _contour_f(groundtruth: BoolMask, prediction: BoolMask, tolerance: int) -> float:
    gt_boundary = _boundary(groundtruth)
    pred_boundary = _boundary(prediction)
    gt_count = int(gt_boundary.sum())
    pred_count = int(pred_boundary.sum())

    if gt_count == 0 and pred_count == 0:
        return 1.0
    if gt_count == 0 or pred_count == 0:
        return 0.0

    matched_gt = np.logical_and(gt_boundary, _morphology(pred_boundary, tolerance, dilate=True)).sum()
    matched_pred = np.logical_and(pred_boundary, _morphology(gt_boundary, tolerance, dilate=True)).sum()
    recall = float(matched_gt) / gt_count
    precision = float(matched_pred) / pred_count
    if recall + precision == 0:
        return 0.0
    return 2.0 * recall * precision / (recall + precision)


def _mean_frame_score(groundtruth: Regions, prediction: Regions, ignore: Regions | None, official: bool,
                      score: FrameScore) -> float:
    """Mean of a score over the frames that have a groundtruth; 0 if none has.

    A frame in which the tracker was initialized scores 1. Any other special prediction
    counts as a missing one."""
    if ignore is None:
        ignore = [None] * len(groundtruth)

    if official:
        # Remove the first and the last frame from the evaluation, as per DAVIS official evaluation protocol
        groundtruth = groundtruth[1:-1]
        prediction = prediction[1:-1]
        ignore = ignore[1:-1]

    scores: list[float] = []

    for gt_region, pred_region, ignore_region in zip(groundtruth, prediction, ignore):
        if gt_region is None or isinstance(gt_region, Special):
            continue

        if isinstance(pred_region, Special):
            if pred_region.code == SpecialCode.INITIALIZATION:
                scores.append(1.0)
                continue
            pred_region = None

        scores.append(score(gt_region, pred_region, ignore_region))

    return float(np.mean(scores)) if scores else 0.0


def compute_j(groundtruth: Regions, prediction: Regions,
              bounds: Bounds | None = None, official: bool = False, ignore: Regions | None = None) -> float:
    """Compute mean region similarity (J), i.e. intersection over union."""
    _validate_inputs(groundtruth, prediction)

    def overlap(gt_region: Region, pred_region: Region | None, ignore_region: Region | None) -> float:
        if pred_region is None:
            return 0.0
        return calculate_overlap(gt_region, pred_region, bounds=bounds, ignore=ignore_region)

    return _mean_frame_score(groundtruth, prediction, ignore, official, overlap)


def compute_f(groundtruth: Regions, prediction: Regions,
              bounds: Bounds | None, threshold: float=0.008, official: bool = False, ignore: Regions | None = None) -> float:
    """Compute mean contour accuracy (F) using the DAVIS tolerance rule."""
    _validate_inputs(groundtruth, prediction)
    if bounds is None:
        raise ValueError("Image bounds are required to compute contour accuracy")
    width, height = bounds
    tolerance = max(1, int(ceil(threshold * sqrt(width * width + height * height))))

    def contour(gt_region: Region, pred_region: Region | None, ignore_region: Region | None) -> float:
        gt_mask = _apply_ignore(_mask(gt_region, width, height), ignore_region, width, height)
        pred_mask = _apply_ignore(_mask(pred_region, width, height), ignore_region, width, height)
        return _contour_f(gt_mask, pred_mask, tolerance)

    return _mean_frame_score(groundtruth, prediction, ignore, official, contour)


def compute_jf(groundtruth: Regions, prediction: Regions,
               bounds: Bounds | None, official: bool = False, ignore: Regions | None = None) -> float:
    """Compute J&F as the arithmetic mean of J and F."""
    return (compute_j(groundtruth, prediction, bounds, official=official, ignore=ignore) +
            compute_f(groundtruth, prediction, bounds, official=official, ignore=ignore)) / 2.0


def _object_scores(metric: Metric, predictions: Sequence[dict[str, Region]], sequence: DatasetSequence,
                   bounds: Bounds | None, ignore_regions: Regions) -> list[float]:
    scores: list[float] = []
    for object_id in _sequence_objects(sequence):
        gt = [sequence.object(object_id, frame) for frame in range(len(sequence))]
        pred = [frame.get(object_id) for frame in predictions]
        scores.append(metric(gt, pred, bounds, ignore_regions))
    return scores


class _VOSMeasure:
    """What the VOS analyses share: the measure they compute for an object and the
    way they describe it."""

    #: Short name of the measure.
    abbreviation = ""

    def describe(self) -> tuple[Result | None, ...]:
        return Measure(cast(Any, self).title, self.abbreviation, minimal=0, maximal=1,
                       direction=Sorting.DESCENDING),

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        raise NotImplementedError()


class _VOSAnalysis(_VOSMeasure, SeparableAnalysis):
    """Base class for VOS measures over multi-object experiment runs."""

    experiment_type = MultiRunExperiment

    bounded = Boolean(default=True, description="Rasterize regions to the sequence canvas.")
    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")

    def subcompute(self, experiment: Experiment, tracker: Tracker,
                   sequence: DatasetSequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        assert isinstance(experiment, MultiRunExperiment)
        runs = _gather_multiobject_runs(experiment, tracker, sequence)
        bounds = sequence.size if self.bounded else None
        ignore_regions = _sequence_ignore(sequence, self.ignore_masks)
        if bounds is None and self.requires_bounds:
            raise ValueError("VOS contour measures require bounded sequences")
        values: list[float] = []
        for predictions in runs:
            values.extend(_object_scores(self._compute, predictions, sequence, bounds, ignore_regions))
        if not values:
            raise MissingResultsException("Sequence contains no objects")
        return float(np.mean(values)),

    @property
    def requires_bounds(self) -> bool:
        return False


class _VOSMean(_VOSMeasure, TrackerSeparableAnalysis):
    """Base class for VOS measures of a tracker: the mean over the runs of all objects
    of all sequences."""

    experiment_type = MultiRunExperiment

    ignore_masks = String(default="_ignore", description="Object ID used to get ignore masks.")

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[DatasetSequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        assert isinstance(experiment, MultiRunExperiment)
        scores: list[float] = []
        for item in sequence:
            bounds = item.size
            ignore_regions = _sequence_ignore(item, self.ignore_masks)
            for object_id in _sequence_objects(item):
                runs = experiment.gather(tracker, item, objects=[object_id])
                for run in runs:
                    gt = [item.object(object_id, frame) for frame in range(len(item))]
                    pred = [run.region(frame) for frame in range(len(item))]
                    scores.append(self._compute(gt, pred, bounds, ignore_regions))
        if not scores:
            raise MissingResultsException("Sequence contains no objects")
        return float(np.mean(scores)),


class J(_VOSAnalysis):
    """Per-sequence VOS region similarity analysis."""

    abbreviation = "J"

    @property
    def _title_default(self) -> str:
        return "Region similarity"

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_j(groundtruth, prediction, bounds, ignore=ignore)


class MeanJ(_VOSMean):
    """Mean region similarity over all objects for a tracker."""

    abbreviation = "J"

    @property
    def _title_default(self) -> str:
        return "Mean J"

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_j(groundtruth, prediction, bounds, ignore=ignore)


class F(_VOSAnalysis):
    """Per-sequence VOS contour accuracy analysis."""

    abbreviation = "F"

    threshold = Float(default=0.008, description="Tolerance threshold for contour accuracy.")

    @property
    def _title_default(self) -> str:
        return "Contour accuracy"

    @property
    def requires_bounds(self) -> bool:
        return True

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_f(groundtruth, prediction, bounds, threshold=self.threshold, ignore=ignore)


class MeanF(_VOSMean):
    """Mean contour accuracy over all objects for a tracker."""

    abbreviation = "F"

    threshold = Float(default=0.008, description="Tolerance threshold for contour accuracy.")

    @property
    def _title_default(self) -> str:
        return "Mean F"

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_f(groundtruth, prediction, bounds, threshold=self.threshold, ignore=ignore)


class JF(_VOSAnalysis):
    """Per-sequence VOS combined J&F analysis."""

    abbreviation = "J&F"

    @property
    def _title_default(self) -> str:
        return "Region and contour accuracy"

    @property
    def requires_bounds(self) -> bool:
        return True

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_jf(groundtruth, prediction, bounds, ignore=ignore)


class MeanJF(_VOSMean):
    """Mean combined J&F over all objects for a tracker."""

    abbreviation = "J&F"

    @property
    def _title_default(self) -> str:
        return "Mean J&F"

    def _compute(self, groundtruth: Regions, prediction: Regions, bounds: Bounds | None, ignore: Regions) -> float:
        return compute_jf(groundtruth, prediction, bounds, ignore=ignore)


__all__ = ["compute_j", "compute_f", "compute_jf", "J", "F", "JF",
           "MeanJ", "MeanF", "MeanJF"]
