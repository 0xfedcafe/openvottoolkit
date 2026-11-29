# To do

Changes that are kept out of this release so that results stay comparable. What each
one does today is described in `docs/details/limitations.rst`.

## After the paper

- **Overlap of regions that span one pixel.** Fix `_calculate_overlap` in
  `vot/region/raster.py`. Changing its two `>=` to `>` is not enough: an empty mask, no
  region and a single pixel at the origin all have the bounds `(0, 0, 0, 0)`, so the
  function needs an explicit empty region. List the change in
  `docs/details/differences.rst`.
- **Masks that are one pixel wide or high.** `Mask.is_empty` and `Mask._optimize` in
  `vot/region/shapes.py` test the right or bottom bound against zero, so such a mask counts
  as empty and a one-pixel-wide one is erased when read. Test for set pixels instead. Do
  it together with the overlap: a mask that stops being empty runs into the overlap check
  above.
- **Referral accuracy on the shared overlap.** Once the overlap is fixed, replace
  `_render_mask` and `_per_frame_iou` in `vot/analysis/referral.py` with
  `calculate_overlaps`, but only if the results on the VOTS2026 referral data stay
  identical to the official ones.
- **Supervised experiment and a target that leaves the view.** End the run without a
  failure when the groundtruth is missing, and reinitialize when it returns.
- **Supervised accuracy.** Compute it with `gather_overlaps` and drop `compute_accuracy`,
  so that frames with an unknown groundtruth are left out as in the other accuracy
  analyses.
- **`threshold` of the long-term frame counts.** The option is declared but never passed
  to `count_frames`.
- **Length of the multistart EAO curve.** `EAOCurves` in `vot/analysis/multistart.py` has
  its own `high`, the length of the curve, which the stacks set to the `high` of the score.
  The curve then ends at column `high - 1`, so the score leaves out column `high`. Take
  the length from the score and include column `high`; the official toolkit marks `high`
  with `TODO: remove high`.
- **One return type per sequence method.** `Sequence.groundtruth`, `object` and `values`
  return the whole sequence without an index and one frame with it, so every sequence
  class repeats the same `@overload` block (34 such lines in `vot/dataset`). Keep only the
  whole-sequence form on `Sequence` and read a single frame through `Frame`, which already
  has the three methods. This breaks the interface of the official toolkit, so it goes
  into the "Python interface" list of `docs/details/differences.rst`.
- **Whole-sequence lists of `FrameMapSequence`.** Its `groundtruth()` and `object(oid)`
  build the list frame by frame, so for an object the source does not have they return
  `[None, None, ...]` where the source returns `None`; two `type: ignore` comments hide
  it. The multistart analyses get such a list for `_ignore`, and the overlap happens to
  treat it like `None`. Map the source's own list instead
  (`None if regions is None else [regions[m] for m in self._map]`), which removes both
  comments, and check it with the multistart equality harness. Also drop its
  `channels()`, which repeats the one of `ProxySequence`.

## Report to the official toolkit

- The two one-pixel overlap cases.
- Multistart expected average overlap: padded columns are divided by `j - 1`, the score
  leaves out column `high`, and `grace: 0` disables failure detection.
- Multistart accuracy and failures count the anchor frame with overlap 0.

Follow the official toolkit if it changes any of these.
