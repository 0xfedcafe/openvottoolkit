"""What a heatmap chart holds: panels of cells over shared columns."""

import dataclasses
import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, TypeVar

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

#: The element type of an array, for helpers that keep it.
_Element = TypeVar("_Element", bound=np.generic)

#: Level of the colour scale from which the text of a cell is dark instead of white.
LIGHT_LEVEL = 0.7


class CellState(Enum):
    """What a cell shows."""

    VALUE = "value"         # its value, on the colour scale
    BLOCKED = "blocked"     # a cross, in a colour of its own
    NODATA = "nodata"       # nothing: there is too little data


class Layout(Enum):
    """How the panels of a chart are arranged."""

    BANDS = "bands"         # under each other, sharing the column axis
    GRID = "grid"           # each a small heatmap of its own


#: Colours of the cells without a value. Vermillion (Okabe-Ito) stays apart from viridis,
#: also for colour-blind readers.
STATE_COLOURS = {
    CellState.BLOCKED: "#D55E00",
    CellState.NODATA: "#f1f1f1",
}

#: The mark in a blocked cell.
CROSS = "×"

#: Panels per row of a grid.
GRID_COLUMNS = 3


@dataclass(frozen=True)
class Scale:
    """Colour scale between two values, linear or logarithmic."""

    low: float
    high: float
    log: bool = False

    def clamp(self, value: float) -> float:
        """The value, or the end of the scale it lies beyond."""
        return min(self.high, max(self.low, value))

    def level(self, value: float) -> float:
        """Position of a value on the scale, from 0 to 1."""
        value = self.clamp(value)

        if self.log:
            return math.log(value / self.low) / math.log(self.high / self.low)

        return (value - self.low) / (self.high - self.low)

    def is_light(self, value: float) -> bool:
        """Whether the colour of a value is light enough to need dark text."""
        return self.level(value) >= LIGHT_LEVEL


@dataclass
class Panel:
    """A block of cells: a row per label, a column per column of the chart."""

    title: str
    rows: list[str]
    values: Array

    shown: Mask | None = None
    """False where there is too little data for a value; by default all are shown."""

    blocked: Mask | None = None
    """True where a cell is marked instead of showing its value."""

    counts: Array | None = None
    """The number behind every value (e.g. failures), for the tooltips."""

    totals: Array | None = None
    """What ``counts`` is a share of (e.g. frames), for the tooltips."""

    subtitle: str = ""

    def state(self, row: int, column: int) -> CellState:
        if self.blocked is not None and self.blocked[row, column]:
            return CellState.BLOCKED

        if self.shown is not None and not self.shown[row, column]:
            return CellState.NODATA

        return CellState.VALUE

    @property
    def filled(self) -> Mask:
        """The cells that show something: a value or a cross."""
        shown = np.ones(self.values.shape, dtype=bool) if self.shown is None else self.shown
        return shown if self.blocked is None else shown | self.blocked

    def take(self, rows: list[int], columns: list[int]) -> "Panel":
        """The panel with the given rows and columns only."""
        window = np.ix_(rows, columns)

        def part(array: npt.NDArray[_Element] | None) -> npt.NDArray[_Element] | None:
            return None if array is None else array[window]

        values = self.values[window]
        labels = [self.rows[row] for row in rows]

        return dataclasses.replace(self, rows=labels, values=values, shown=part(self.shown),
                                   blocked=part(self.blocked), counts=part(self.counts), totals=part(self.totals))


@dataclass
class Chart:
    """Panels of cells over shared columns, with the texts around them."""

    title: str
    subtitle: str
    columns: list[str]
    panels: list[Panel]

    xlabel: str
    """Title of the column axis."""

    measure: str
    """What the value of a cell is; names the colour legend."""

    scale: Scale
    fmt: Callable[[float], str]
    """Formats the value of a cell."""

    layout: Layout = Layout.BANDS

    ylabel: str = "Tracker"
    """What a row is. An axis title in a grid; in bands it only names the row in tooltips."""

    count_title: str = ""
    total_title: str = ""
    """Names of ``Panel.counts`` and ``Panel.totals`` in the tooltips."""

    blocked_note: str = ""
    nodata_note: str = ""
    """Explanations of the cells without a value, for the legend."""

    def take(self, columns: list[int], rows: list[int] | None = None) -> "Chart":
        """The chart with the given columns only and, if given, those rows of every panel."""
        panels: list[Panel] = []
        for panel in self.panels:
            kept_rows = list(range(len(panel.rows))) if rows is None else rows
            panels.append(panel.take(kept_rows, columns))

        labels = [self.columns[column] for column in columns]
        return dataclasses.replace(self, columns=labels, panels=panels)

    def states(self) -> set[CellState]:
        """The states that occur among the cells."""
        return {panel.state(row, column)
                for panel in self.panels
                for row in range(len(panel.rows))
                for column in range(len(self.columns))}

    def notes(self) -> dict[CellState, str]:
        """The explanations of the kinds of cells without a value that occur."""
        explanations = {CellState.BLOCKED: self.blocked_note, CellState.NODATA: self.nodata_note}
        present = self.states()
        return {state: text for state, text in explanations.items() if state in present}
