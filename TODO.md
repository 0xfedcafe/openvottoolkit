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
- **Real-time frame skipping.** `RealtimeTrackerRuntime.update` in
  `vot/tracker/__init__.py` skips while the delay is above one interval and then forgets
  the rest. Skip while `_time >= interval`; otherwise carry over
  `late = _time + time - interval` (grace forgives it) as `_time = max(0, late)`. A
  tracker at `f` FPS then gets `min(1, f / fps)` of the frames.
- **Tracker arguments.** Give the `arg_*` entries to TraX trackers as the parameters of
  `client.initialize` in `vot/tracker/trax.py`, and to folder trackers in their query
  files.
- **Non-finite rectangles in binary results.** Read them as unknown regions, as the text
  format does, instead of giving them an arbitrary overlap.
- **Whole-sequence lists of `FrameMapSequence`.** Its `groundtruth()` and `object(oid)`
  build the list frame by frame, so for an object the source does not have they return
  `[None, None, ...]` where the source returns `None`; two `type: ignore` comments hide
  it. The multistart analyses get such a list for `_ignore`, and the overlap happens to
  treat it like `None`. Map the source's own list instead
  (`None if regions is None else [regions[m] for m in self._map]`), which removes both
  comments, and check it with the multistart equality harness. Also drop its
  `channels()`, which repeats the one of `ProxySequence`.
- **Overlaps as one array per run.** `gather_overlaps` in `vot/analysis/accuracy.py`
  returns the overlaps of the frames that count and, separately, the indices of those
  frames, as the official toolkit does; two of its three callers drop the indices. Return
  one array per run, indexed by frame, with NaN where a frame does not count (the mean is
  then `np.nanmean`). The `Overlaps` analysis stores its result in the cache, so the
  cached results change.
- **Channel size from the metadata.** A file channel takes its size from its first image,
  so the size is `None` when the images are not on disk, although the metadata of a VOT
  sequence records `width` and `height`. Take the size from the metadata and raise when
  neither gives it; `Channel.size` is then `tuple[int, int]`. A missing size is then an
  error when the sequence is loaded, not when its width is first read.
- **Sequence metadata.** `SequenceMetadata` in `vot/dataset/__init__.py` is
  `dict[str, Any]`: text from the metadata file and the paths each loader adds, ints for
  the sizes, `None` where they are unknown, and the OTB table entry. Type the values as
  `str | int | None` and give OTB a field of its own for the table entry.

## Report to the official toolkit

- The two one-pixel overlap cases.
- Multistart expected average overlap: padded columns are divided by `j - 1`, the score
  leaves out column `high`, and `grace: 0` disables failure detection.
- Multistart accuracy and failures count the anchor frame with overlap 0.
- Real-time frame skipping never skips for a tracker that needs at most two intervals.
- TraX and folder trackers do not receive the `arg_*` entries.

Follow the official toolkit if it changes any of these.
