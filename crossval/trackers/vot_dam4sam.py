"""DAM4SAM for the single-target VOT stacks, with the network loaded once per sequence.

The VOT2020 and VOT2022 short-term experiments restart the tracker from an anchor every
50 frames, some 15 times per sequence. The wrapper published with DAM4SAM
(vot_wrapper_dam4sam.py) goes through the toolkit's Python helper, which makes the toolkit
start a new process, and load the network again, for each of those runs. This wrapper
speaks TraX directly and answers a new initialization in the same process.

Each run starts from the same state as a new process would: the random seeds are set
again and DAM4SAMTracker.initialize() rebuilds the tracker state. The tracking code is the
published one; vots_dam4sam.py explains the two additions (shared features, released
frames) that also apply here. DAM4SAM_MODEL selects the network.
"""
import copy
import os
import random

import numpy as np
import torch
import trax

import vot_legacy  # noqa: F401  (restores the toolkit 0.7 region API that DAM4SAM imports)
from dam4sam_tracker import DAM4SAMTracker, seed
from vots_dam4sam import forget, full_size, load


def reseed() -> None:
    """Repeats the seeding the published tracker does when it is imported."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


@torch.inference_mode()
def main() -> None:
    keep_all = os.environ.get("DAM4SAM_KEEP_ALL", "0") == "1"
    # No "vot" entry in the metadata: that is what tells the toolkit to restart the
    # process before every initialization.
    server = trax.Server([trax.Region.MASK], [trax.Image.PATH], ["color"], multiobject=True)
    first = None
    trackers: list[DAM4SAMTracker] = []

    with torch.autocast(device_type="cuda"):
        while True:
            request = server.wait()
            if request.type not in ("initialize", "frame"):
                break
            image = load(request.image["color"].path())

            if request.type == "initialize":
                reseed()
                if first is None:
                    first = DAM4SAMTracker(tracker_name=os.environ.get("DAM4SAM_MODEL", "sam21pp-L"))
                trackers = []
                for region, _ in request.objects:
                    tracker = first if not trackers else copy.copy(first)
                    tracker.initialize(image, full_size(region.array(True), image.width, image.height))
                    trackers.append(tracker)
                server.status(request.objects)
                continue

            masks = []
            for tracker in trackers:
                if tracker is not first:
                    state = tracker.inference_state
                    previous = {index: features for index, features in state["cached_features"].items() if index == tracker.frame_index}
                    state["cached_features"] = {**previous, **first.inference_state["cached_features"]}
                masks.append(tracker.track(image)["pred_mask"])
                if not keep_all:
                    forget(tracker)
            server.status([(trax.Mask.create(mask), {}) for mask in masks], {})


if __name__ == "__main__":
    main()
