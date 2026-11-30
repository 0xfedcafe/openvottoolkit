"""A heatmap chart as a Vega-Lite spec; pointing at a cell shows the numbers behind it."""

import json
import math
from dataclasses import dataclass
from typing import Any

from .model import CROSS, GRID_COLUMNS, STATE_COLOURS, CellState, Chart, Layout, Panel

SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"


@dataclass(frozen=True)
class VegaStyle:
    """Sizes of a spec, in pixels, and the colours of its texts."""

    cell_width: int = 46
    cell_height: int = 30
    cell_radius: int = 3
    cell_gap: int = 2

    grid_columns: int = GRID_COLUMNS
    grid_panel_width: int = 250         # narrow panels are widened to fit their titles
    slanted_below: int = 60             # column labels are slanted under cells narrower than this
    label_slant: int = -35

    title_font: int = 18
    band_title_font: int = 12
    panel_title_font: int = 13
    value_font: int = 10
    cross_font: int = 15
    label_font: int = 11                # of the axis labels
    band_label_font: int = 12           # of the column labels under the bands
    band_axis_title_font: int = 15

    row_label_width: int = 100          # of the tracker names beside the bands
    legend_length: int = 200
    note_width: int = 600               # of an explanation in the legend

    subtitle_colour: str = "#666"
    label_colour: str = "#555"
    axis_title_colour: str = "#888"
    band_title_colour: str = "#333"


class VegaChart:
    """Turns a chart into a Vega-Lite spec."""

    def __init__(self, chart: Chart, scheme: str, style: VegaStyle = VegaStyle()) -> None:
        self._chart = chart
        self._scheme = scheme
        self._style = style
        self._notes = chart.notes()
        self._grid = chart.layout is Layout.GRID

    def spec(self) -> dict[str, Any]:
        chart, style = self._chart, self._style
        last = len(chart.panels) - 1
        views = [self._view(panel, legends=place == last) for place, panel in enumerate(chart.panels)]

        spec: dict[str, Any] = {
            "$schema": SCHEMA,
            "background": "white",
            "title": {"text": chart.title, "subtitle": chart.subtitle.split("\n"), "fontSize": style.title_font,
                      "anchor": "start", "subtitleColor": style.subtitle_colour, "offset": 16},
            "config": {"axis": {"domain": False, "ticks": False, "grid": False, "labelFontSize": style.label_font,
                                "labelColor": style.label_colour, "titleColor": style.axis_title_colour},
                       "view": {"stroke": "transparent"},
                       "text": {"fontWeight": "bold"}},
            "data": {"values": self._records()},
        }

        if self._grid:
            spec.update(concat=views, columns=style.grid_columns, spacing=24)
        else:
            spec.update(vconcat=views, spacing=10)

        return spec

    # -- data ----------------------------------------------------------------------------

    def _records(self) -> list[dict[str, Any]]:
        """One record per cell."""
        chart = self._chart
        return [self._record(panel, row, column)
                for panel in chart.panels
                for row in range(len(panel.rows))
                for column in range(len(chart.columns))]

    def _record(self, panel: Panel, row: int, column: int) -> dict[str, Any]:
        chart = self._chart
        state = panel.state(row, column)
        record: dict[str, Any] = {"Category": panel.title, "Row": panel.rows[row], "Column": chart.columns[column]}

        if panel.counts is not None and panel.totals is not None:
            record["Count"] = round(float(panel.counts[row, column]), 2)
            record["Total"] = round(float(panel.totals[row, column]), 2)

        record["State"] = state.value

        if state is CellState.BLOCKED:
            record.update(Note=chart.blocked_note, Text=CROSS)
            return record

        if state is CellState.NODATA:
            record.update(Note=chart.nodata_note, Text="")
            return record

        # ``Shade`` is the value kept inside the colour scale: zero has no place on a
        # logarithmic one.
        value = float(panel.values[row, column])
        record.update(Note="", Text=chart.fmt(value), Shade=round(chart.scale.clamp(value), 4),
                      Light=chart.scale.is_light(value))
        return record

    # -- marks ---------------------------------------------------------------------------

    def _tooltip(self, note: bool) -> list[dict[str, str]]:
        """The fields a tooltip lists; cells without a value also show their explanation."""
        chart = self._chart

        def entry(field: str, kind: str = "nominal", title: str | None = None) -> dict[str, str]:
            listed = {"field": field, "type": kind}
            if title is not None:
                listed["title"] = title
            return listed

        fields = [entry("Row", title=chart.ylabel),
                  entry("Column", title=chart.xlabel),
                  entry("Text", title=chart.measure)]

        if self._grid:
            fields.insert(0, entry("Category"))
        if chart.count_title:
            fields.append(entry("Count", "quantitative", chart.count_title))
            fields.append(entry("Total", "quantitative", chart.total_title))
        if note:
            fields.append(entry("Note"))

        return fields

    def _cell_mark(self) -> dict[str, Any]:
        style = self._style
        return {"type": "rect", "cornerRadius": style.cell_radius, "stroke": "white", "strokeWidth": style.cell_gap}

    def _value_cells(self, legend: bool) -> dict[str, Any]:
        """The cells with a value, coloured on the scale."""
        chart, style = self._chart, self._style

        scale: dict[str, Any] = {"scheme": self._scheme, "clamp": True, "domain": [chart.scale.low, chart.scale.high]}
        if chart.scale.log:
            scale["type"] = "log"

        gradient = {"title": chart.measure, "orient": "bottom", "direction": "horizontal",
                    "gradientLength": style.legend_length}
        colour = {"field": "Shade", "type": "quantitative", "scale": scale, "legend": gradient if legend else None}

        return {"transform": [{"filter": "datum.State == 'value'"}],
                "mark": self._cell_mark(),
                "encoding": {"tooltip": self._tooltip(note=False), "color": colour}}

    def _other_cells(self, legend: bool) -> dict[str, Any]:
        """The cells without a value, in the colours of their states."""
        texts = list(self._notes.values())
        colours = [STATE_COLOURS[state] for state in self._notes]

        explanations = {"title": None, "orient": "bottom", "direction": "vertical", "symbolType": "square",
                        "labelLimit": self._style.note_width}
        colour = {"field": "Note", "type": "nominal", "scale": {"domain": texts, "range": colours},
                  "legend": explanations if legend else None}

        return {"transform": [{"filter": "datum.State != 'value'"}],
                "mark": self._cell_mark(),
                "encoding": {"tooltip": self._tooltip(note=True), "color": colour}}

    def _value_texts(self) -> dict[str, Any]:
        """The numbers in the cells: dark on light cells, white on dark ones."""
        colour = {"condition": {"test": "datum.Light", "value": "black"}, "value": "white"}

        return {"transform": [{"filter": "datum.State == 'value'"}],
                "mark": {"type": "text", "fontSize": self._style.value_font},
                "encoding": {"text": {"field": "Text", "type": "nominal"}, "tooltip": self._tooltip(note=False),
                             "color": colour}}

    def _crosses(self) -> dict[str, Any]:
        return {"transform": [{"filter": "datum.State == 'blocked'"}],
                "mark": {"type": "text", "fontSize": self._style.cross_font},
                "encoding": {"text": {"field": "Text", "type": "nominal"}, "tooltip": self._tooltip(note=True),
                             "color": {"value": "white"}}}

    def _layers(self, legends: bool) -> list[dict[str, Any]]:
        layers = [self._value_cells(legends)]
        if self._notes:
            layers.append(self._other_cells(legends))
        layers.append(self._value_texts())
        layers.append(self._crosses())
        return layers

    # -- panels --------------------------------------------------------------------------

    def _cell_width(self) -> int:
        style = self._style
        if not self._grid:
            return style.cell_width

        columns = max(1, len(self._chart.columns))
        return max(style.cell_width, int(math.ceil(style.grid_panel_width / columns)))

    def _band_axes(self, panel: Panel, last: bool) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """Title and axes of a band: only the last band shows the column axis."""
        chart, style = self._chart, self._style

        title = {"text": panel.title.upper(), "fontSize": style.band_title_font, "color": style.band_title_colour,
                 "anchor": "start", "offset": 8, "fontWeight": 600}
        columns = {"labelAngle": 0, "title": chart.xlabel, "titlePadding": 16,
                   "titleFontSize": style.band_axis_title_font, "labelFontSize": style.band_label_font}
        rows = {"title": None, "minExtent": style.row_label_width, "maxExtent": style.row_label_width}

        return title, columns if last else None, rows

    def _grid_axes(self, panel: Panel) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        """Title and axes of a panel of a grid."""
        chart, style = self._chart, self._style
        slanted = self._cell_width() < style.slanted_below

        title = {"text": panel.title, "subtitle": panel.subtitle, "fontSize": style.panel_title_font,
                 "anchor": "start", "subtitleColor": style.subtitle_colour, "offset": 8}
        columns = {"labelAngle": style.label_slant if slanted else 0, "title": chart.xlabel, "titlePadding": 10,
                   "labelFontSize": style.label_font}
        rows = {"title": chart.ylabel, "labelFontSize": style.label_font}

        return title, columns, rows

    def _view(self, panel: Panel, legends: bool) -> dict[str, Any]:
        """A panel: its cells, title and axes. The last panel shows the legends for all."""
        chart, style = self._chart, self._style
        title, column_axis, row_axis = self._grid_axes(panel) if self._grid else self._band_axes(panel, legends)

        # Explicit orders: Vega sorts ordinal values as text otherwise.
        x = {"field": "Column", "type": "ordinal", "sort": list(chart.columns), "axis": column_axis}
        y = {"field": "Row", "type": "ordinal", "sort": list(panel.rows), "axis": row_axis}

        return {
            "layer": self._layers(legends),
            "resolve": {"scale": {"color": "independent"}, "legend": {"color": "independent"}},
            "title": title,
            "transform": [{"filter": "datum.Category == %s" % json.dumps(panel.title)}],
            "width": {"step": self._cell_width()},
            "height": {"step": style.cell_height},
            "encoding": {"x": x, "y": y},
        }


def vega_spec(chart: Chart, scheme: str) -> dict[str, Any]:
    """The chart as a Vega-Lite spec."""
    return VegaChart(chart, scheme).spec()
