"""Per-frame speed plots.

The time of a single frame is noisy, most of all on a shared machine, so a plot of the
raw frame rates is a wall of spikes. :class:`SpeedPlot` shows them faintly and draws a
rolling median over them as the line. Frames at which a tracker was started again are
marked with dots.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from matplotlib.lines import Line2D

from vot.report import LinePlot

Array = npt.NDArray[np.float64]


def rolling_median(values: Array, window: int) -> Array:
    """Median of every value and its neighbours, ``window`` values in all. At the ends
    the first and the last value stand in for the missing neighbours."""
    if window <= 1 or len(values) == 0:
        return values

    before = window // 2
    after = window - 1 - before
    padded = np.pad(values, (before, after), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)

    return np.median(windows, axis=1)


@dataclass(frozen=True)
class SpeedCurve:
    """The frame rate of a tracker over a sequence."""

    frames: Array
    fps: Array

    restarts: tuple[int, ...] = ()
    """Frames at which the tracker was started again after its first start."""

    @classmethod
    def of(cls, samples: list[tuple[int, float]], restarts: list[int]) -> "SpeedCurve":
        """A curve from ``(frame, fps)`` samples."""
        frames = np.array([frame for frame, _ in samples], dtype=float)
        fps = np.array([value for _, value in samples], dtype=float)
        return cls(frames, fps, tuple(sorted(restarts)))

    def smoothed(self, window: int) -> tuple[Array, Array]:
        """Frames and rolling median of the frame rates of the tracking updates. A frame
        on which the tracker is started times the construction of its model, not an
        update, and is left out."""
        updates = ~np.isin(self.frames, self.restarts)
        return self.frames[updates], rolling_median(self.fps[updates], window)


@dataclass(frozen=True)
class SpeedPlotStyle:
    """How the parts of a speed plot are drawn."""

    raw_opacity: float = 0.25
    raw_width: float = 0.5
    line_width: float = 1.4

    restart_size: float = 14            # area of a dot, in points squared
    restart_edge: str = "white"
    restart_label: str = "tracker restarted"

    legend_colour: str = "#555"
    legend_font: float = 8


class SpeedPlot(LinePlot):
    """Frame rate per frame: the raw samples faintly, their rolling median as the line
    and a dot wherever a tracker was started again."""

    def __init__(self, identifier: str, window: int, style: SpeedPlotStyle = SpeedPlotStyle()) -> None:
        """
        :param window: Frames of the rolling median; 1 draws the raw frame rates only.
        """
        super().__init__(identifier, "Frame", "FPS", (0, None), (0, None), "fps", kind="FPS")
        self._window = window
        self._look = style
        self._explained = False

    def draw(self, key: Any, data: Any) -> None:
        """Draws the curve of one tracker."""
        if not isinstance(data, SpeedCurve) or len(data.frames) == 0:
            return

        look = self._look
        tracker_style = self._manager.plot_style(key)
        gid = "vottracker_%d" % self._manager.legend(key).number(key)

        if self._window <= 1:
            self._axes.plot(data.frames, data.fps, gid=gid, **tracker_style.line_style())
            line_frames, line_fps = data.frames, data.fps
        else:
            raw: dict[str, Any] = dict(tracker_style.line_style(opacity=look.raw_opacity), linewidth=look.raw_width)
            line: dict[str, Any] = dict(tracker_style.line_style(), linewidth=look.line_width)
            line_frames, line_fps = data.smoothed(self._window)

            self._axes.plot(data.frames, data.fps, gid=gid, **raw)
            self._axes.plot(line_frames, line_fps, gid=gid, **line)

        if data.restarts and len(line_frames) > 0:
            self._mark_restarts(data.restarts, line_frames, line_fps, tracker_style.line_style()["c"], gid)

    def _mark_restarts(self, restarts: tuple[int, ...], frames: Array, fps: Array, colour: Any, gid: str) -> None:
        """Puts a dot on the line at every restart and explains the dots once."""
        look = self._look
        heights = np.interp(restarts, frames, fps)

        self._axes.scatter(restarts, heights, s=look.restart_size, color=[colour], edgecolors=look.restart_edge,
                           linewidths=0.6, zorder=3, gid=gid)

        if not self._explained:
            dot = Line2D([], [], marker="o", linestyle="", color=look.legend_colour, markersize=4,
                         label=look.restart_label)
            self._axes.legend(handles=[dot], loc="upper right", frameon=False, fontsize=look.legend_font)
            self._explained = True
