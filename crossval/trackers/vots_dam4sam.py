"""DAM4SAM for the VOTS stacks: tracks every target of a sequence at once.

The tracker published with the paper (dam4sam_tracker.DAM4SAMTracker) follows a single
target, and its VOT wrapper covers the single-target VOT2020/VOT2022 stacks. VOTS
sequences have up to eight targets, and the real-time stack needs all of them answered
frame by frame. This wrapper runs one unmodified DAM4SAMTracker per target and adds
three things around it, none of which changes what a tracker computes:

  * the network is loaded once and shared by all targets;
  * the image encoder runs once per frame, and the other targets reuse its output;
  * stored frames that the memory can no longer read are released, so that a sequence
    of ten thousand frames fits on the GPU. Set DAM4SAM_KEEP_ALL=1 to switch this off.

DAM4SAM_MODEL selects the network: sam21pp-L (default), sam21pp-B, sam21pp-S, sam21pp-T.
"""
import copy
import os
import sys

import numpy as np
import torch
from PIL import Image

import utils.vot_helper as vot
import vot_legacy  # noqa: F401  (restores the toolkit 0.7 region API that DAM4SAM imports)
from dam4sam_tracker import DAM4SAMTracker

# The memory reads object pointers from this many frames back (max_obj_ptrs_in_encoder).
RECENT = 16


def forget(tracker: DAM4SAMTracker) -> None:
    """Releases stored frames that later frames can never read.

    Besides the conditioning frames, which are left alone, the memory reads three things
    from the stored frames: object pointers of the last RECENT frames, the newest frame
    where the target was visible, and the newest visible frames whose index is a multiple
    of the memory stride, one per remaining memory slot. Everything else is unreachable,
    because frames are only ever added at the end.
    """
    model = tracker.predictor
    state = tracker.inference_state
    stored = state["output_dict"]["non_cond_frame_outputs"]
    old = sorted((index for index in stored if index <= tracker.frame_index - RECENT), reverse=True)
    visible = [index for index in old if stored[index]["n_pixels_pos"] >= 1]
    strided = [index for index in visible if index % model.memory_temporal_stride_for_eval == 0]
    keep = set(visible[:1]) | set(strided[: model.num_maskmem])
    for outputs in [state["output_dict"], *state["output_dict_per_obj"].values()]:
        for index in old:
            if index not in keep:
                outputs["non_cond_frame_outputs"].pop(index, None)
    for index in old:
        if index not in keep:
            state["frames_already_tracked"].pop(index, None)


def full_size(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Pads or crops a mask to the image size; the toolkit sends masks cropped to their extent."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    rows, columns = min(height, mask.shape[0]), min(width, mask.shape[1])
    canvas[:rows, :columns] = mask[:rows, :columns]
    return canvas


def load(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


@torch.inference_mode()
def main() -> None:
    keep_all = os.environ.get("DAM4SAM_KEEP_ALL", "0") == "1"
    handle = vot.VOT("mask", multiobject=True)
    path = handle.frame()
    if not path:
        sys.exit(0)

    with torch.autocast(device_type="cuda"):
        first = DAM4SAMTracker(tracker_name=os.environ.get("DAM4SAM_MODEL", "sam21pp-L"))
        image = load(path)
        trackers = []
        for mask in handle.objects():
            # A shallow copy shares the network and gets its own state in initialize().
            tracker = first if not trackers else copy.copy(first)
            tracker.initialize(image, full_size(mask, image.width, image.height))
            trackers.append(tracker)

        while True:
            path = handle.frame()
            if not path:
                break
            image = load(path)
            masks = []
            for tracker in trackers:
                if tracker is not first:
                    # The frame index is the same for every target, so the features the
                    # first target computed for this frame are found instead of recomputed.
                    # The features of the previous frame stay as well: a frame that was just
                    # added to the memory (the initial mask, or a distractor frame) is
                    # encoded at the start of the next update.
                    state = tracker.inference_state
                    previous = {index: features for index, features in state["cached_features"].items() if index == tracker.frame_index}
                    state["cached_features"] = {**previous, **first.inference_state["cached_features"]}
                masks.append(tracker.track(image)["pred_mask"])
                if not keep_all:
                    forget(tracker)
            handle.report(masks)


if __name__ == "__main__":
    main()
