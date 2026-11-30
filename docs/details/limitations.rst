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

Multistart expected average overlap
-----------------------------------

The expected average overlap of the multistart experiment (``multistart_eao_curve``,
``multistart_eao_score``) computes exactly what the official toolkit computes, so its
values can be compared with the published VOT2020 to VOT2022 results. It differs from
the definition in two small ways:

* A run that failed counts with zero overlap after its end. Where the run is shorter
  than the curve, column ``j`` should be the sum of its overlaps divided by ``j``; it is
  divided by ``j - 1``. This raises the padded columns of failed runs by a factor of
  ``j / (j - 1)``, which is below 0.9 % in the interval of the VOT2020 stack
  (115 to 755). Only runs whose anchor is fewer than ``high`` frames from the end of
  the sequence are affected.
* The curve has the columns ``0`` to ``high - 1``, so the score, the mean of the columns
  ``low`` to ``high``, leaves out column ``high``.

Multistart accuracy and failures
--------------------------------

Frame 0 of every multistart run is the anchor, where the tracker is initialized and
reports no region, so its overlap is 0. As in the official toolkit, the frame is counted:

* The accuracy (``multistart_ar``, ``multistart_fragments``) includes it, which lowers the
  accuracy of a run with ``n`` counted frames by a factor of ``(n - 1) / n``.
* It counts towards ``grace``: a tracker that misses the ``grace - 1`` frames after the
  anchor fails at the anchor. With ``grace: 1`` every run fails at its anchor.

The expected average overlap leaves the frame out.

Overlap of regions that span one pixel
--------------------------------------

The overlap of two regions (``vot.region.calculate_overlap``) is what the accuracy,
robustness and expected average overlap analyses use, and what the supervised experiment
uses to detect a failure. It is wrong in two cases, as it is in the official toolkit:

* If the two regions together span a single column or a single row of pixels, they are
  taken for empty and the overlap is 1, whatever the regions are. Two boxes of 1 x 4 and
  1 x 7 pixels in the same column overlap 1 instead of 0.57.
* If only one column or one row of the two regions lies inside the image, the overlap is
  0. Two identical boxes that reach one pixel into the image overlap 0 instead of 1.

Regions that span two or more pixels in both directions inside the image are not
affected. The referral accuracy computes its own overlap and has neither problem.

Masks that are one pixel wide or high
-------------------------------------

A mask is stored cut to its bounding box, and two checks take a box that ends in its
first column or row for no box at all. Both are in the official toolkit as well:

* ``Mask.is_empty()`` is true for a mask that is one pixel wide or one pixel high, however
  many pixels it has. Analyses that ask whether a region is empty, such as the long-term
  frame counts and ``ignore_invisible``, treat such a target as absent.
* A mask that is one pixel wide loses all its pixels when it is read from a text file,
  such as the groundtruth, and when a TraX tracker sends it cut to its bounding box. A
  binary results file keeps it. A mask that is one pixel high is always kept.

Rectangles and polygons are not affected.

Analysis cache and results that change
--------------------------------------

The results of the analyses are kept in ``cache/analysis`` of the workspace, by analysis,
experiment, tracker and sequence. The cache does not look at the result files. After a
tracker was run again on a sequence, with ``vot evaluate --force``, the analyses and the
reports still show the scores of its earlier results until ``cache/analysis`` is deleted.
``vot evaluate`` says so when it lists sequences to run again.

Result files are written in place. A run that is interrupted while it writes one, or a
full disk, leaves a file that cannot be read; ``vot evaluate`` lists its sequence and
running it again with ``--force`` replaces the file.
