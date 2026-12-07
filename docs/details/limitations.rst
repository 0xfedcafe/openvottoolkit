Known limitations
=================

Behaviour that is known to be imperfect. Most of it is kept as it is, so that results stay
comparable with the ones already published; the last section lists problems of the output
that do not change any score.

Supervised experiment and a target that leaves the view
--------------------------------------------------------

The supervised (reset-based) experiment assumes that the target is annotated in every
frame, as it is in the VOT short-term datasets. It does not define what happens in a
frame without a groundtruth region: a frame marked as unknown, a non-finite line such as
``nan,nan,nan,nan``, or a groundtruth file shorter than the sequence.

On such a frame the outcome follows from the overlap alone, which is zero for any
reported region and one if the tracker reports no region (see `Overlap of empty regions
and of non-finite rectangles`_):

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

Overlap of empty regions and of non-finite rectangles
-----------------------------------------------------

Two more cases of the overlap are as in the official toolkit:

* Two empty regions overlap 1 only when both lie at the origin. An empty region
  elsewhere, such as a rectangle of zero size at the last position of the target, overlaps
  0 with an empty or unknown groundtruth: it is a wrong answer where the target is absent,
  and in the supervised experiment a failure. A tracker that reports no region (``None``
  from a Python tracker, ``0,0,0,0`` over TraX) is not affected.
* A rectangle with a non-finite coordinate in a binary results file, the default format,
  gets an arbitrary overlap, often a high one: ``nan,nan,nan,nan`` against a 30 x 40 box in
  a 100 x 100 image overlaps 0.92. A text results file reads such a line as an unknown
  region. A tracker should report absence as no region, not as NaN.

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

Point accuracy and the first prediction
---------------------------------------

The point accuracy (``point_accuracy``) leaves out the frame after the initialization of
a point when ``skip_first`` is set, the default, in addition to the initialization frame,
which has no prediction. The first prediction of the tracker is therefore not scored. The
official toolkit does the same; :doc:`differences` describes the one case where the two
leave out different frames.

Unknown groundtruth in the long-term precision and recall
---------------------------------------------------------

A frame whose groundtruth is unknown, such as a frame where the target is annotated as
absent with ``nan``, is always left out of the frames in which the target is visible, the
denominator of the recall. It counts in the precision when the confidence of the tracker
reaches the threshold, with an overlap of zero for any reported region and one for an
empty one, as in the official toolkit. The ``ignore_unknown`` option is about the answers
of the tracker, not the groundtruth, see :doc:`differences`.

Real-time experiments and slow trackers
---------------------------------------

The realtime runtime makes a tracker that is slower than the frame rate of the sequence
skip frames. It keeps the delay a call leaves over and adds it to the next call, as the
official development branch does since commit ``af26758`` (7 December 2026): on a 30 FPS
sequence a tracker running at 15, 20 or 29 FPS gets 50, 67 and 97 % of the frames. The
official toolkit 0.9.0 does not. It skips a frame only while the delay left over is longer
than one frame interval and forgets the rest, so a tracker that needs at most two frame
intervals per frame gets every frame there, and slower trackers skip fewer frames than
real time would make them skip.

Tracker arguments of TraX and folder trackers
---------------------------------------------

The ``arg_<name>`` entries of a tracker definition reach only Python trackers, as keyword
arguments of the tracker object. TraX and folder trackers do not receive them, as in the
official toolkit, and run with their own defaults. Give their settings on the command line
or in ``env_*`` variables.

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

Output that does not affect the scores
--------------------------------------

* The expected average overlap curve of the supervised experiment is ``NaN`` in the
  columns that no run reaches. ``vot analysis --format json`` writes them as ``NaN``,
  which Python reads but which is not valid JSON: ``jq`` and JavaScript's ``JSON.parse``
  reject the file. In 0.9.0 the curve ended with the longest run, before those columns.
* Preview videos (``preview_videos``) draw all repetitions of an experiment as one
  trajectory: each frame shows the region of the last repetition that has one there, and
  the failures of all repetitions are marked together. For a deterministic tracker, whose
  repetitions are identical, the video shows its run.
