"""Heatmaps with a number in every cell.

A :class:`Chart` is a set of panels over shared columns (:mod:`.model`). It is drawn as a
live Vega-Lite spec (:mod:`.vega`) and as a matplotlib figure (:mod:`.figure`). A cell
shows its value on the colour scale, or it is *blocked* (a cross in a colour of its own)
or has *no data* (grey); a legend explains the latter two when they occur.
"""

from .figure import FigureChart, FigureStyle, figure
from .model import CellState, Chart, Layout, Panel, Scale
from .vega import VegaChart, VegaStyle, vega_spec

__all__ = ["CellState", "Chart", "FigureChart", "FigureStyle", "Layout", "Panel", "Scale",
           "VegaChart", "VegaStyle", "figure", "vega_spec"]
