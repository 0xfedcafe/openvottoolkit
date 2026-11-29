"""A heatmap chart as a matplotlib figure."""

import math
from dataclasses import dataclass
from typing import TypedDict

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Patch

from .model import CROSS, GRID_COLUMNS, STATE_COLOURS, CellState, Chart, Layout, Panel


class _AxisTitle(TypedDict):
    """Keyword arguments of an axis or band title, for Matplotlib's text."""

    fontsize: float
    fontweight: str
    color: str


@dataclass(frozen=True)
class FigureStyle:
    """Sizes of a figure. A cell takes one unit of its axis; the rest is in inches or points."""

    # Cells, in axis units.
    cell_width: float = 0.88
    cell_height: float = 0.8
    cell_rounding: float = 0.08
    axis_margin: float = 0.6            # between the outer cell centres and the axis limits

    # Bands in one axis, in axis units.
    band_heading: float = 0.7           # from the title of a band to its first row
    band_gap: float = 0.35              # under the last row of a band
    band_title_rise: float = 0.15       # of the title above its line
    band_top: float = 1.0               # room above the first title

    # Size of a bands figure, in inches.
    bands_min_width: float = 5.6
    bands_side: float = 1.9             # row labels and margins
    bands_column: float = 0.62
    bands_frame: float = 1.6            # heading, column axis and legend
    bands_row: float = 0.37
    bands_band: float = 0.4

    # Size of a grid figure, in inches.
    grid_columns: int = GRID_COLUMNS
    grid_side: float = 1.0
    grid_panel_width: float = 4.0
    grid_frame: float = 1.2
    grid_panel_frame: float = 1.15      # heading and column axis of a panel
    grid_row: float = 0.4
    grid_title_drop: float = 0.05       # of the title below the top edge
    grid_subtitle_drop: float = 0.25
    grid_heading: float = 0.3           # kept free for the heading, plus a line per subtitle line
    grid_subtitle_line: float = 0.13

    legend_height: float = 0.3          # kept free under the panels, in inches

    # Fonts, in points.
    title_font: float = 9.5
    panel_title_font: float = 8.5
    subtitle_font: float = 6.8
    band_title_font: float = 6.5
    axis_title_font: float = 8
    grid_axis_title_font: float = 7.5
    row_font: float = 7
    column_font: float = 6.5
    value_font: float = 6.3
    cross_font: float = 10
    legend_font: float = 7

    muted: str = "#555"
    subtitle_colour: str = "#666"
    nodata_edge: str = "#c8c8c8"


class FigureChart:
    """Draws a chart with matplotlib."""

    def __init__(self, chart: Chart, scheme: str, style: FigureStyle = FigureStyle()) -> None:
        self._chart = chart
        self._colours = matplotlib.colormaps[scheme]
        self._style = style

    def figure(self) -> Figure:
        figure = self._grid() if self._chart.layout is Layout.GRID else self._bands()
        self._legend(figure)
        return figure

    # -- parts ---------------------------------------------------------------------------

    def _cell(self, axis: Axes, panel: Panel, row: int, column: int, x: float, y: float) -> None:
        """Draws a cell of a panel with its centre at ``(x, y)``."""
        chart, style = self._chart, self._style
        state = panel.state(row, column)

        text, text_colour, font = "", "white", style.value_font
        if state is CellState.VALUE:
            value = float(panel.values[row, column])
            colour = self._colours(chart.scale.level(value))
            text = chart.fmt(value)
            text_colour = "black" if chart.scale.is_light(value) else "white"
        else:
            colour = STATE_COLOURS[state]
            if state is CellState.BLOCKED:
                text, font = CROSS, style.cross_font

        corner = (x - style.cell_width / 2, y - style.cell_height / 2)
        shape = "round,pad=0,rounding_size={}".format(style.cell_rounding)
        axis.add_patch(FancyBboxPatch(corner, style.cell_width, style.cell_height, boxstyle=shape,
                                      facecolor=colour, edgecolor="none"))

        if text:
            axis.text(x, y, text, ha="center", va="center", fontsize=font, fontweight="bold", color=text_colour)

    def _column_axis(self, axis: Axes) -> None:
        columns, style = self._chart.columns, self._style

        axis.set_xlim(-style.axis_margin, len(columns) - 1 + style.axis_margin)
        axis.set_xticks(range(len(columns)))
        axis.set_xticklabels(columns, fontsize=style.column_font)
        axis.tick_params(length=0)

        for side in axis.spines.values():
            side.set_visible(False)

    def _heading(self, axis: Axes, title: str, subtitle: str, font: float) -> None:
        """A title with smaller subtitle lines under it, above an axis."""
        style = self._style
        lines = subtitle.count("\n") + 1 if subtitle else 0

        axis.set_title(title, fontsize=font, fontweight="bold", loc="left", pad=6 + style.title_font * lines)

        if subtitle:
            axis.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4), textcoords="offset points",
                          va="bottom", fontsize=style.subtitle_font, color=style.subtitle_colour, linespacing=1.25)

    def _legend(self, figure: Figure) -> None:
        """Explains the cells without a value, under the panels."""
        style = self._style
        handles: list[Patch] = []

        for state, note in self._chart.notes().items():
            blocked = state is CellState.BLOCKED
            label = "{}  {}".format(CROSS, note) if blocked else note
            edge = "none" if blocked else style.nodata_edge
            handles.append(Patch(facecolor=STATE_COLOURS[state], edgecolor=edge, label=label))

        if handles:
            figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.008, 0.0), ncol=len(handles),
                          frameon=False, fontsize=style.legend_font, handlelength=1.5, handleheight=1.1,
                          columnspacing=2.5)

    def _axis_title(self, font: float) -> _AxisTitle:
        return _AxisTitle(fontsize=font, fontweight="bold", color=self._style.muted)

    # -- layouts -------------------------------------------------------------------------

    def _bands(self) -> Figure:
        """All panels in one axis, under each other, each headed by its title."""
        chart, style = self._chart, self._style
        rows = sum(len(panel.rows) for panel in chart.panels)

        width = max(style.bands_min_width, style.bands_side + style.bands_column * len(chart.columns))
        height = style.bands_frame + style.bands_row * rows + style.bands_band * len(chart.panels)

        figure = Figure(figsize=(width, height))
        figure.patch.set_facecolor("white")
        axis = figure.subplots()

        y = 0.0
        ticks: list[float] = []
        names: list[str] = []

        for panel in chart.panels:
            axis.text(-style.axis_margin, y - style.band_title_rise, panel.title.upper(), va="center",
                      **self._axis_title(style.band_title_font))
            y += style.band_heading

            for row, name in enumerate(panel.rows):
                for column in range(len(chart.columns)):
                    self._cell(axis, panel, row, column, column, y)
                ticks.append(y)
                names.append(name)
                y += 1

            y += style.band_gap

        self._column_axis(axis)
        axis.set_ylim(y - style.axis_margin, -style.band_top)
        axis.set_yticks(ticks)
        axis.set_yticklabels(names, fontsize=style.row_font)
        axis.set_xlabel(chart.xlabel, **self._axis_title(style.axis_title_font))
        self._heading(axis, chart.title, chart.subtitle, style.title_font)

        figure.tight_layout(rect=(0, style.legend_height / height, 1, 1))
        return figure

    def _grid(self) -> Figure:
        """Every panel in an axis of its own, a few across."""
        chart, style = self._chart, self._style
        panels = chart.panels
        rows = len(panels[0].rows) if panels else 0

        across = max(1, min(style.grid_columns, len(panels)))
        down = max(1, int(math.ceil(len(panels) / across)))
        width = style.grid_side + style.grid_panel_width * across
        height = style.grid_frame + down * (style.grid_panel_frame + style.grid_row * rows)

        figure = Figure(figsize=(width, height))
        figure.patch.set_facecolor("white")
        axes = np.atleast_2d(figure.subplots(down, across, squeeze=False))

        for place, axis in enumerate(axes.flat):
            if place >= len(panels):
                axis.set_visible(False)
                continue

            panel = panels[place]
            first_in_row = place % across == 0
            in_last_row = place + across >= len(panels)

            for row in range(len(panel.rows)):
                for column in range(len(chart.columns)):
                    self._cell(axis, panel, row, column, column, row)

            self._column_axis(axis)
            axis.set_ylim(len(panel.rows) - 1 + style.axis_margin, -style.axis_margin)
            axis.set_yticks(range(len(panel.rows)))
            axis.set_yticklabels(panel.rows, fontsize=style.row_font)
            self._heading(axis, panel.title, panel.subtitle, style.panel_title_font)

            if first_in_row:
                axis.set_ylabel(chart.ylabel, **self._axis_title(style.grid_axis_title_font))
            if in_last_row:
                axis.set_xlabel(chart.xlabel, **self._axis_title(style.grid_axis_title_font))

        # The heading sits at fixed distances from the top, whatever the height.
        lines = chart.subtitle.count("\n") + 1
        heading = style.grid_heading + style.grid_subtitle_line * lines

        figure.suptitle(chart.title, fontsize=style.title_font, fontweight="bold", x=0.01, ha="left", va="top",
                        y=1 - style.grid_title_drop / height)
        figure.text(0.01, 1 - style.grid_subtitle_drop / height, chart.subtitle, fontsize=style.subtitle_font,
                    color=style.subtitle_colour, va="top", linespacing=1.25)
        figure.tight_layout(rect=(0, style.legend_height / height, 1, 1 - heading / height))
        return figure


def figure(chart: Chart, scheme: str) -> Figure:
    """The chart as a matplotlib figure."""
    return FigureChart(chart, scheme).figure()
