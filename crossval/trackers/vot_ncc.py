"""Normalised cross-correlation tracker for checking toolkits against each other.

The tracker is the classic toolkit example: the target is a fixed template cut from the
first frame, searched for around the last position. It is not meant to track well. It is
deterministic, fast, reads any single channel (NCC_CHANNEL: color, ir or depth) and
reports the correlation as its confidence, which the long-term measures need.

It speaks TraX directly and answers a new initialization in the same process.
"""
import os

import cv2
import numpy as np
import trax

CHANNEL = os.environ.get("NCC_CHANNEL", "color")


def load(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"cannot read {path}")
    return image


class NCC:
    def __init__(self, image: np.ndarray, bounds: tuple[float, float, float, float]) -> None:
        x, y, width, height = bounds
        left, top = max(int(round(x)), 0), max(int(round(y)), 0)
        right = min(int(round(x + width)), image.shape[1])
        bottom = min(int(round(y + height)), image.shape[0])
        right, bottom = max(right, left + 2), max(bottom, top + 2)
        self.template = image[top:bottom, left:right].copy()
        self.size = (self.template.shape[1], self.template.shape[0])
        self.corner = (left, top)
        self.window = 3 * max(self.size)

    def track(self, image: np.ndarray) -> tuple[tuple[int, int, int, int], float]:
        centre_x = self.corner[0] + self.size[0] // 2
        centre_y = self.corner[1] + self.size[1] // 2
        left, top = max(centre_x - self.window // 2, 0), max(centre_y - self.window // 2, 0)
        right = min(centre_x + self.window // 2, image.shape[1])
        bottom = min(centre_y + self.window // 2, image.shape[0])
        confidence = 0.0
        if right - left >= self.size[0] and bottom - top >= self.size[1]:
            matches = cv2.matchTemplate(image[top:bottom, left:right], self.template, cv2.TM_CCOEFF_NORMED)
            matches = np.nan_to_num(matches, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, confidence, _, best = cv2.minMaxLoc(matches)
            self.corner = (left + best[0], top + best[1])
        return (self.corner[0], self.corner[1], self.size[0], self.size[1]), float(confidence)


def main() -> None:
    server = trax.Server([trax.Region.RECTANGLE], [trax.Image.PATH], [CHANNEL])
    tracker = None
    while True:
        request = server.wait()
        if request.type not in ("initialize", "frame"):
            break
        image = load(request.image[CHANNEL].path())
        if request.type == "initialize":
            tracker = NCC(image, request.objects[0][0].bounds())
            server.status(request.objects)
            continue
        box, confidence = tracker.track(image)
        server.status([(trax.Rectangle.create(*box), {"confidence": confidence})], {})


if __name__ == "__main__":
    main()
