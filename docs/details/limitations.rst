Known limitations
=================

Behaviour that is known to be imperfect and is kept as it is, so that results stay
comparable with the ones already published.

Supervised experiment and a target that leaves the view
--------------------------------------------------------

The supervised (reset-based) experiment assumes that the target is annotated in every
frame, as it is in the VOT short-term datasets. It does not define what happens in a
frame without a groundtruth region: a frame marked as unknown, a non-finite line such as
``nan,nan,nan,nan``, or a groundtruth file shorter than the sequence.

On such a frame the outcome follows from the overlap alone, which is zero for any
reported region and one if both regions are empty:

* A tracker that still reports a region is given a failure in the first frame without
  groundtruth. It is reinitialized in the next frame that has a groundtruth region, the
  frames in between are not scored.
* A tracker that reports an empty region keeps running. The supervised
  accuracy (``vot.analysis.supervised.AccuracyRobustness``) counts each of these frames
  with an overlap of one, while ``vot.analysis.accuracy.SequenceAccuracy`` leaves them
  out.

A sequence in which the target is absent for ``k`` separate intervals therefore adds up
to ``k`` failures that are not tracking failures, and trackers that report absence are
scored differently from those that do not. Sequences where the target is always
annotated are not affected.

For sequences with absent targets use the unsupervised experiment with the long-term
measures, which are defined for this case.
