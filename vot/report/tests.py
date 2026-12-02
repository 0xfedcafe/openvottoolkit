"""Tests for report plotting helpers."""

import typing
import unittest

from vot.report import LinePlot


class TestPlots(unittest.TestCase):
    """Tests for plot axis limit handling."""

    def test_partial_axis_limits_keep_explicit_bound(self):
        """Partial limits should pin the explicit side and auto-scale the open side."""

        plot = LinePlot("partial", "Frame", "Value", None, (0, None), None)

        plot("tracker", [1, 2, 3])

        lower, upper = plot.axes.get_ylim()
        self.assertEqual(lower, 0)
        self.assertGreater(upper, 3)

    def test_complete_axis_limits_are_fixed(self):
        """Complete limits should disable autoscaling for that axis."""

        plot = LinePlot("complete", "Frame", "Value", (0, 10), (0, 1), None)

        plot("tracker", [2, 3, 4])

        self.assertEqual(plot.axes.get_xlim(), (0, 10))
        self.assertEqual(plot.axes.get_ylim(), (0, 1))


class TestExtractPlots(unittest.TestCase):
    """Tests for :func:`vot.report.common.extract_plots`."""

    def test_returns_dict(self):
        """The result is a dict keyed by experiment (not a list)."""
        from vot.report.common import extract_plots
        self.assertEqual(extract_plots([], {}), {})


class TestMeasuresTableColumns(unittest.TestCase):
    """An analysis without results adds no columns to the measures table."""

    def test_missing_results_add_no_header(self) -> None:
        from unittest.mock import MagicMock

        from vot.analysis import Axes, Measure, Sorting
        from vot.report.common import extract_measures_table

        def analysis():
            mock = MagicMock()
            mock.axes = Axes.TRACKERS
            mock.describe.return_value = (Measure("Score", "S", minimal=0, maximal=1, direction=Sorting.DESCENDING),)
            return mock

        present, absent = analysis(), analysis()
        table = extract_measures_table(typing.cast(typing.Any, ["a", "b"]),
                                       typing.cast(typing.Any, {"baseline": {present: [(0.5,), (0.7,)], absent: None}}))

        self.assertEqual(table.header[1], [present])
        self.assertEqual(table.data, {"a": [0.5], "b": [0.7]})
        self.assertEqual(len(table.order), 1)


class TestMeasuresTable(unittest.TestCase):
    """Tests for the ranks of :func:`vot.report.common.extract_measures_table`."""

    TRACKERS = ["a", "b", "c", "d"]

    def _ranks(self, values: list, direction: typing.Any) -> list:
        """Ranks of one measure column with the given value per tracker."""
        from unittest.mock import MagicMock

        from vot.analysis import Axes, Measure
        from vot.report.common import extract_measures_table

        analysis = MagicMock()
        analysis.axes = Axes.TRACKERS
        analysis.describe.return_value = (Measure("Score", "S", minimal=0, maximal=1, direction=direction),)
        results = typing.cast(typing.Any, {"baseline": {analysis: [(value,) for value in values]}})

        trackers = typing.cast(typing.Any, self.TRACKERS)
        ranks = extract_measures_table(trackers, results).order[0]
        assert ranks is not None
        return [ranks[tracker] for tracker in trackers]

    def test_cells_without_a_value_get_no_rank(self):
        """A missing or NaN value is never marked as one of the best, in either direction."""
        import math

        from vot.analysis import Sorting

        values = [0.5, None, 0.7, math.nan]

        self.assertEqual(self._ranks(values, Sorting.DESCENDING), [2, None, 1, None])
        self.assertEqual(self._ranks(values, Sorting.ASCENDING), [1, None, 2, None])

    def test_equal_values_share_a_rank(self):
        from vot.analysis import Sorting

        self.assertEqual(self._ranks([0.5, 0.7, 0.5, 0.1], Sorting.DESCENDING), [2, 1, 2, 4])


def _duck(cls: type) -> typing.Any:
    """Marks a test double as untyped so it can stand in for the toolkit class it mimics."""
    return cls


@_duck
class _FakeSequence:
    """A minimal sequence exposing ``name`` and ``groundtruth()``."""

    def __init__(self, name, boxes=None):
        self.name = name
        self._boxes = boxes or []

    def groundtruth(self, index=None):
        from vot.region import Rectangle
        return [Rectangle(0, 0, w, h) for w, h in self._boxes]


@_duck
class _FakeTracker:
    """A minimal tracker exposing ``reference``, ``label`` and ``metadata()``."""

    def __init__(self, reference, label, category):
        self.reference = reference
        self.label = label
        self._category = category

    def metadata(self, key):
        return self._category


def _video_info(path: typing.Any) -> tuple[int, int, int, float]:
    """Width, height, number of frames and frame rate of a video file."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), float(capture.get(cv2.CAP_PROP_FPS)))
    finally:
        capture.release()


class _CountGrid:
    """Results of a count analysis: a one-value cell per ``(tracker, sequence)``."""

    def __init__(self, cells):
        self._cells = cells

    def __getitem__(self, key):
        return (self._cells[key],)


def _supervised_experiment() -> typing.Any:
    """A supervised experiment named ``exp`` that has results for every sequence."""
    from unittest.mock import MagicMock
    from vot.experiment.multirun import SupervisedExperiment

    experiment = MagicMock(spec=SupervisedExperiment)
    experiment.identifier = "exp"
    experiment.gather.return_value = [object()]
    return experiment


class TestFailureHeatmap(unittest.TestCase):
    """Tests for the failure/crash heatmap report (rendering-independent logic)."""

    def test_size_column_value_rounds_and_merges(self):
        """axis='size' yields the rounded diagonal as the column identity, so near-equal
        slices share one column."""
        from vot.report.heatmap import FailureHeatmap
        report = FailureHeatmap(axis="size", diagonal="mean", decimals=0)

        a = report._column_value(_FakeSequence("a", [(3, 4)]))        # diagonal 5.0
        b = report._column_value(_FakeSequence("b", [(3.1, 4.0)]))    # diagonal ~5.06
        assert a is not None and b is not None
        self.assertEqual(a, (5, "5"))
        self.assertEqual(a[0], b[0])  # same column identity

    def test_name_column_value_captures_factor(self):
        """axis='name' captures the numeric column value from the sequence name."""
        from vot.report.heatmap import FailureHeatmap
        report = FailureHeatmap(axis="name", pattern=r"_speedup_(\d+)x_")
        self.assertEqual(report._column_value(_FakeSequence("forth_speedup_4x_428f")), (4, "4"))
        self.assertIsNone(report._column_value(_FakeSequence("no_factor_here")))

    def test_fractional_values_from_names_keep_their_own_columns(self):
        """Values read from names are exact: 0.25 and 0.5 are not merged into a column 0."""
        from vot.report.heatmap import FailureHeatmap
        report = FailureHeatmap(axis="name", pattern=r"_x([0-9.]+)_")
        columns = [report._column_value(_FakeSequence("seq_x%s_" % factor)) for factor in ("0.25", "0.5", "1", "1.5")]
        self.assertEqual(columns, [(0.25, "0.25"), (0.5, "0.5"), (1, "1"), (1.5, "1.5")])

    def test_category_order_overrides_first_seen(self):
        """``category_order`` reorders the bands; unlisted categories are appended."""
        from vot.report.heatmap import FailureHeatmap
        report = FailureHeatmap(category_order="Siamese, Correlation")
        trackers = [
            _FakeTracker("cf", "KCF", "Correlation"),
            _FakeTracker("sn", "SiamFC", "Siamese"),
            _FakeTracker("ot", "Weird", "Misc"),
        ]
        ordered = [cat for cat, _ in report._ordered_categories(trackers)]
        self.assertEqual(ordered, ["Siamese", "Correlation", "Misc"])

    def test_vega_spec_structure(self):
        """The Vega spec has one band per category, a cell per (tracker, column) and a
        colour domain matching the maximum value."""
        from vot.report.heatgrid import vega_spec
        from vot.report.heatmap import FailureHeatmap
        report = FailureHeatmap()
        t = _FakeTracker("kcf", "KCF", "Correlation")
        categories = [("Correlation", [t])]
        spec = vega_spec(report._chart("Failures", categories, ["5", "8"], {"kcf": [1.0, 3.0]}), report.scheme)

        self.assertEqual(len(spec["vconcat"]), 1)
        self.assertEqual(len(spec["data"]["values"]), 2)
        domain = spec["vconcat"][0]["layer"][0]["encoding"]["color"]["scale"]["domain"]
        self.assertEqual(domain, [0, 3])

    def test_region_diagonal_uses_float_extents_for_rectangles(self):
        """Rectangle diagonals come from the float width/height the groundtruth
        stores; ``bounds()`` quantizes to whole pixels, which shifts the size
        axis at px-scale objects (and can relabel heatmap columns)."""
        import math
        from vot.region import Rectangle, Special, SpecialCode
        from vot.report.heatmap import _region_diagonal

        # int-rounded bounds() would give hypot(4, 4) ~= 5.66 here
        diagonal = _region_diagonal(Rectangle(0.6, 0.6, 4.8, 4.8))
        assert diagonal is not None
        self.assertAlmostEqual(diagonal, math.hypot(4.8, 4.8), places=4)
        self.assertIsNone(_region_diagonal(Special(SpecialCode.UNKNOWN)))

    def test_merged_columns_average_not_sum(self):
        """Sequences sharing a column contribute their mean, not a raw sum — a
        sum scales with the column population (e.g. 4 merged slices) rather than
        tracker behaviour."""
        import asyncio

        from vot.report import VegaSpec
        from vot.report.heatmap import FailureHeatmap

        class _Stubbed(FailureHeatmap):
            async def _single_result(self, analysis, experiment, trackers, sequences):
                if type(analysis).__name__ != "FailureCount":
                    return None
                return _CountGrid({(0, 0): 1.0, (0, 1): 3.0, (0, 2): 5.0})

        report = _Stubbed(axis="name", pattern=r"_(\d+)x")
        sequences = [_FakeSequence("a_1x"), _FakeSequence("b_1x"), _FakeSequence("c_2x")]
        trackers = [_FakeTracker("t0", "T0", "Cat")]

        items = asyncio.run(report.perexperiment(_supervised_experiment(), trackers, sequences))

        spec = next(item for item in items if isinstance(item, VegaSpec)).spec
        cells = {value["Column"]: value["Shade"] for value in spec["data"]["values"]}
        self.assertEqual(cells["1"], 2.0)  # mean of 1 and 3, not the sum 4
        self.assertEqual(cells["2"], 5.0)  # singleton column unchanged

    def _heatmap_items(self, failure_cells, crash_cells):
        """Runs the heatmap for one tracker over two single-sequence columns with the
        given per-sequence counts and returns ``{identifier: {column: value}}`` in
        emission order."""
        import asyncio

        from vot.report import VegaSpec
        from vot.report.heatmap import FailureHeatmap

        cells = {"FailureCount": failure_cells, "CrashCount": crash_cells}

        class _Stubbed(FailureHeatmap):
            async def _single_result(self, analysis, experiment, trackers, sequences):
                return _CountGrid(cells[type(analysis).__name__])

        report = _Stubbed(axis="name", pattern=r"_(\d+)x")
        sequences = [_FakeSequence("a_1x"), _FakeSequence("b_2x")]
        items = asyncio.run(report.perexperiment(_supervised_experiment(), [_FakeTracker("t0", "T0", "Cat")],
                                                 sequences))

        return {item.identifier: {v["Column"]: v["Shade"] for v in item.spec["data"]["values"]}
                for item in items if isinstance(item, VegaSpec)}

    def test_robustness_heatmap_is_failures_plus_crashes(self):
        """With crashes present the report leads with a robustness heatmap whose cells
        are the failures and crashes cells added up."""
        heatmaps = self._heatmap_items({(0, 0): 1.0, (0, 1): 3.0}, {(0, 0): 2.0, (0, 1): 0.0})

        self.assertEqual(list(heatmaps), ["robustness_heatmap_exp", "failures_heatmap_exp", "crashes_heatmap_exp"])
        for column in ("1", "2"):
            self.assertEqual(heatmaps["robustness_heatmap_exp"][column],
                             heatmaps["failures_heatmap_exp"][column] + heatmaps["crashes_heatmap_exp"][column])
        self.assertEqual(heatmaps["robustness_heatmap_exp"], {"1": 3.0, "2": 3.0})

    def test_no_crashes_yields_only_the_failures_heatmap(self):
        """Without crashes robustness equals failures, so a single heatmap is emitted."""
        heatmaps = self._heatmap_items({(0, 0): 1.0, (0, 1): 3.0}, {(0, 0): 0.0, (0, 1): 0.0})

        self.assertEqual(list(heatmaps), ["failures_heatmap_exp"])

    def test_vega_spec_orders_axes_explicitly(self):
        """The Vega spec pins both axis orders: numeric column order (the default
        lexicographic ordinal sort renders '10' before '2') and the registry
        tracker order of the matplotlib twin."""
        from vot.report.heatgrid import vega_spec
        from vot.report.heatmap import FailureHeatmap

        report = FailureHeatmap()
        beta = _FakeTracker("b", "Beta", "Cat")
        alpha = _FakeTracker("a", "Alpha", "Cat")
        labels = ["2", "3", "10"]
        grid = {"b": [0.0, 0.0, 0.0], "a": [0.0, 0.0, 0.0]}

        spec = vega_spec(report._chart("Failures", [("Cat", [beta, alpha])], labels, grid), report.scheme)

        encoding = spec["vconcat"][0]["encoding"]
        self.assertEqual(encoding["x"]["sort"], labels)
        self.assertEqual(encoding["y"]["sort"], ["Beta", "Alpha"])

    def test_mpl_plot_saves_svg(self):
        """The matplotlib twin renders to SVG through the Plot interface."""
        import io
        from vot.report.heatmap import FailureHeatmap
        from vot.report import Plot
        report = FailureHeatmap()
        t = _FakeTracker("kcf", "KCF", "Correlation")
        chart = report._chart("Failures", [("Correlation", [t])], ["5", "8"], {"kcf": [1.0, 3.0]})
        plot = report._pair("id", "Failures heatmap", chart)[1]

        assert isinstance(plot, Plot)
        buffer = io.StringIO()
        plot.save(buffer, "SVG")
        self.assertIn("svg", buffer.getvalue()[:512].lower())


def _FigurePlotType() -> type:
    from vot.report.heatmap import _FigurePlot
    return _FigurePlot


class TestFailureRateHeatmap(unittest.TestCase):
    """Failure rate heatmaps on hand-made counts."""

    @staticmethod
    def _counts(tracked, failed, started=None, crashed=None, totals=None):
        """Counts of one tracker for two size bins and two motion bins; the motion and
        joint counts repeat the size counts."""
        import numpy as np

        from vot.analysis.failurestates import StateCounts

        tracked, failed = np.array(tracked, dtype=float), np.array(failed, dtype=float)
        started = np.array(started if started is not None else [50, 50], dtype=float)
        crashed = np.array(crashed if crashed is not None else [0, 0], dtype=float)
        if totals is None:
            totals = [failed.sum(), 0, crashed.sum(), 0, tracked.sum()]
        failures, unseen_failures, crashes, tracking_crashes, tracked_frames = (float(total) for total in totals)

        return StateCounts(tracked, failed, started, crashed, tracked.copy(), failed.copy(),
                           np.diag(tracked), np.diag(failed), failures, unseen_failures, crashes,
                           tracking_crashes, tracked_frames)

    @staticmethod
    def _report(**settings):
        from vot.report.heatmap import FailureRateHeatmap

        settings = {"size_bins": [10], "motion_bins": [0.5], "joint_size_bins": [10], "minimum": 100, "attempts": 5, **settings}
        return FailureRateHeatmap(**settings)

    @staticmethod
    def _texts(plot):
        """Texts in the cells and headings of a heatmap, and its legend texts."""
        figure = plot._figure
        cells = [text.get_text() for axis in figure.axes for text in axis.texts]
        legend = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        return cells, legend

    def _all(self, counts, **settings):
        """Everything the report emits for the counts, in order."""
        trackers = [_FakeTracker(reference, reference.upper(), "Cat") for reference in counts]
        report = self._report(**settings)
        return report._items("exp", [("Cat", trackers)], counts, report._bins([]), 3)

    def _items(self, counts, **settings):
        """The matplotlib figures, by identifier."""
        from vot.report import Plot

        return {item.identifier: item for item in self._all(counts, **settings) if isinstance(item, Plot)}

    def _specs(self, counts, **settings):
        """The Vega-Lite specs, by identifier."""
        from vot.report import VegaSpec

        return {item.identifier: item.spec for item in self._all(counts, **settings) if isinstance(item, VegaSpec)}

    @staticmethod
    def _cells(spec):
        """The cells of a spec with a row per tracker, as ``{(tracker, column): cell}``."""
        return {(cell["Row"], cell["Column"]): cell for cell in spec["data"]["values"]}

    def test_bin_labels(self):
        from vot.report.failurerates import bin_labels

        self.assertEqual(bin_labels([4, 6, 8.5]), ["<4", "4-6", "6-8.5", "8.5+"])
        self.assertEqual(bin_labels([0.02]), ["<0.02", "0.02+"])
        self.assertEqual(bin_labels([]), ["all"])

    def test_span_drops_sparse_columns_at_the_ends_only(self):
        import numpy as np

        from vot.report.failurerates import span

        # Column 0 is empty, column 1 a quarter full, 2 and 4 full, 3 empty.
        filled = np.zeros((4, 6), dtype=bool)
        filled[0, 1] = True
        filled[:, 2] = filled[:, 4] = True
        self.assertEqual(span(filled, 0.5), [2, 3, 4])      # gaps inside the span stay
        self.assertEqual(span(filled, 0.25), [1, 2, 3, 4])  # one cell of four is a quarter
        self.assertEqual(span(np.zeros((4, 6), dtype=bool), 0.25), [0, 1, 2, 3, 4, 5])
        # Leading axes are pooled: here two panels of two rows.
        self.assertEqual(span(filled.reshape(2, 2, 6), 0.5), [2, 3, 4])

    def test_joint_rows_merge_size_bins(self):
        from vot.report.heatmap import FailureRateHeatmap

        report = FailureRateHeatmap(size_bins=[4, 6, 8, 10, 12, 16, 20, 28, 40, 60], motion_bins=[0.5],
                                    joint_size_bins=[6, 8, 12, 20, 40])
        labels, groups = report._bins([]).joint_rows()
        self.assertEqual(labels, ["<6", "6-8", "8-12", "12-20", "20-40", "40+"])
        self.assertEqual(groups, [[0, 1], [2], [3, 4], [5, 6], [7, 8], [9, 10]])
        # Edges that are not size edges are dropped.
        report = FailureRateHeatmap(size_bins=[4, 8], motion_bins=[0.5], joint_size_bins=[5, 8])
        self.assertEqual(report._bins([]).joint_rows(), (["<8", "8+"], [[0, 1], [2]]))
        # Without joint edges every second size edge starts a row.
        report = FailureRateHeatmap(size_bins=[4, 6, 8, 10], motion_bins=[0.5])
        self.assertEqual(report._bins([]).joint_rows(), (["<6", "6-10", "10+"], [[0, 1], [2, 3], [4]]))

    def test_bins_that_are_not_set_come_from_the_sequences(self):
        from unittest.mock import MagicMock

        from vot.region import Rectangle
        from vot.report.heatmap import FailureRateHeatmap

        def sequence(diagonals):
            # 3:4 boxes that move right by one diagonal per frame.
            boxes = [Rectangle(frame * 100, 0, 0.6 * diagonal, 0.8 * diagonal) for frame, diagonal in enumerate(diagonals)]
            mock = MagicMock()
            mock.objects.return_value = ["target"]
            mock.object.side_effect = lambda _object, frame: boxes[frame]
            mock.__len__ = lambda self: len(boxes)
            return mock

        sequences = [sequence([10, 10, 20, 20]), sequence([30, 30, 40, 40])]

        bins = FailureRateHeatmap(size_bin_count=4, motion_bin_count=2)._bins(typing.cast(typing.Any, sequences))
        # Two frames of the eight in each of the four size bins.
        self.assertEqual(bins.size, [18.0, 25.0, 32.0])
        self.assertEqual(bins.joint_size, [25.0])
        self.assertEqual(len(bins.motion), 1)

        # Edges that are set stay as they are.
        bins = FailureRateHeatmap(size_bins=[12], size_bin_count=4, motion_bin_count=2)._bins(typing.cast(typing.Any, sequences))
        self.assertEqual(bins.size, [12.0])
        self.assertEqual(len(bins.motion), 1)

    def test_rates_are_failures_per_thousand_evaluated_frames(self):
        items = self._items({"a": self._counts(tracked=[950, 9990], failed=[50, 10])})

        self.assertEqual(list(items), ["failure_rate_size_exp", "failure_rate_motion_exp", "failure_rate_size_motion_exp"])
        cells, legend = self._texts(items["failure_rate_size_exp"])
        # 50 of 1000 evaluated frames, and 10 of 10000.
        self.assertIn("50", cells)
        self.assertIn("1.0", cells)
        self.assertEqual(legend, [])
        self.assertEqual([item.kind for item in items.values()], ["Failure rate heatmap"] * 3)

    def test_tracker_that_cannot_start_is_marked_and_has_no_rate(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0]),
                  "b": self._counts(tracked=[900, 9990], failed=[100, 10])}
        items = self._items(counts)

        self.assertEqual(list(items)[-1], "crash_rate_size_exp")
        cells, legend = self._texts(items["failure_rate_size_exp"])
        # The first tracker cannot start on small targets: a cross, no rate. The second keeps its.
        self.assertEqual(cells.count("\u00d7"), 1)
        self.assertNotIn("50", cells)
        self.assertIn("100", cells)
        self.assertEqual(len(legend), 1)
        self.assertTrue(legend[0].startswith("\u00d7") and "cannot start" in legend[0])

        cells, _ = self._texts(items["crash_rate_size_exp"])
        self.assertEqual([cell for cell in cells if cell in ("0", "100")], ["100", "0", "0", "0"])
        self.assertEqual(items["crash_rate_size_exp"].kind, "Crash rate heatmap")

        # In the category panel the first tracker is left out of the small row: 100 of 1000.
        cells, legend = self._texts(items["failure_rate_size_motion_exp"])
        self.assertIn("100", cells)
        self.assertNotIn("\u00d7", cells)

    def test_category_row_is_marked_when_no_tracker_can_start(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0])}
        cells, legend = self._texts(self._items(counts)["failure_rate_size_motion_exp"])
        self.assertEqual(cells.count("\u00d7"), 2)   # both motion columns of the small row
        self.assertTrue(any("no tracker of the category can start" in entry for entry in legend))

    def test_few_start_attempts_do_not_mark_a_tracker(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[4, 0])}
        cells, _ = self._texts(self._items(counts)["failure_rate_size_exp"])
        self.assertNotIn("\u00d7", cells)
        self.assertIn("50", cells)

    def test_cells_with_too_little_data_are_grey_and_explained(self):
        counts = {"a": self._counts(tracked=[40, 9990], failed=[10, 10]),
                  "b": self._counts(tracked=[900, 9990], failed=[100, 10])}
        cells, legend = self._texts(self._items(counts)["failure_rate_size_exp"])
        self.assertNotIn("200", cells)                      # 10 of 50 frames: too few
        self.assertEqual(legend, ["fewer than 100 frames"])

    def test_states_without_data_are_not_drawn(self):
        # No small targets for any tracker: the column is dropped.
        counts = {"a": self._counts(tracked=[0, 9990], failed=[0, 10])}
        plot = self._items(counts)["failure_rate_size_exp"]
        labels = [label.get_text() for label in plot._figure.axes[0].get_xticklabels()]
        self.assertEqual(labels, ["10+"])
        self.assertEqual(self._texts(plot)[1], [])

    def test_failures_out_of_view_are_stated(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], totals=[80, 20, 0, 0, 10940])}
        cells, _ = self._texts(self._items(counts)["failure_rate_size_exp"])
        self.assertTrue(any("25% of all failures happened with the target out of view" in cell for cell in cells))
        self.assertTrue(any("3 sequences" in cell for cell in cells))

    def test_joint_heatmap_can_be_switched_off(self):
        items = self._items({"a": self._counts(tracked=[950, 9990], failed=[50, 10])}, joint=False)
        self.assertEqual(list(items), ["failure_rate_size_exp", "failure_rate_motion_exp"])

    def test_figures_can_be_saved(self):
        import io

        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0])}
        for item in self._items(counts).values():
            for fmt in ("png", "pdf", "svg"):
                output = io.BytesIO()
                item.save(output, fmt)
                self.assertGreater(len(output.getvalue()), 1000, (item.identifier, fmt))

    def test_pictures_are_sharp_enough_to_enlarge(self):
        import io

        from PIL import Image

        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10])}
        figure = self._items(counts)["failure_rate_size_exp"]
        output = io.BytesIO()
        figure.save(output, "png")
        image = Image.open(io.BytesIO(output.getvalue()))
        self.assertEqual(round(image.info["dpi"][0]), 300)
        # About three times the pixels of matplotlib's default 100 dpi.
        self.assertGreater(image.size[0], 2 * 100 * figure._figure.get_size_inches()[0])

    def test_every_heatmap_has_a_live_twin_with_the_same_identifier(self):
        from vot.report import Plot, VegaSpec

        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0])}
        items = self._all(counts)
        # The spec first, then its matplotlib twin.
        self.assertEqual([(type(item), item.identifier) for item in items],
                         [(kind, identifier)
                          for identifier in ("failure_rate_size_exp", "failure_rate_motion_exp",
                                             "failure_rate_size_motion_exp", "crash_rate_size_exp")
                          for kind in (VegaSpec, _FigurePlotType())])
        self.assertTrue(all(isinstance(item, (Plot, VegaSpec)) for item in items))
        self.assertEqual([item.kind for item in items], ["Failure rate heatmap"] * 6 + ["Crash rate heatmap"] * 2)

    def test_spec_holds_the_cells_of_the_figure(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0]),
                  "b": self._counts(tracked=[40, 9990], failed=[10, 10])}
        spec = self._specs(counts)["failure_rate_size_exp"]
        cells = self._cells(spec)

        # Cannot start: a cross, no rate, the counts are kept.
        blocked = cells[("A", "<10")]
        self.assertEqual((blocked["State"], blocked["Text"]), ("blocked", "×"))
        self.assertNotIn("Shade", blocked)
        self.assertIn("cannot start", blocked["Note"])
        self.assertEqual((blocked["Count"], blocked["Total"]), (50, 1000))
        # Too few frames: no rate either.
        self.assertEqual((cells[("B", "<10")]["State"], cells[("B", "<10")]["Note"]), ("nodata", "fewer than 100 frames"))
        # Text as in the figure; the shade is clamped to the scale (3 to 300).
        value = cells[("A", "10+")]
        self.assertEqual((value["State"], value["Text"], value["Shade"], value["Light"]), ("value", "1.0", 3.0, False))
        self.assertEqual((value["Count"], value["Total"], value["Note"]), (10, 10000, ""))

        # One band per category, with explicit sort orders.
        band = spec["vconcat"][0]
        self.assertEqual(band["encoding"]["x"]["sort"], ["<10", "10+"])
        self.assertEqual(band["encoding"]["y"]["sort"], ["A", "B"])
        # Rates on a log scale; special cells have their own colours and legend.
        rates, others = band["layer"][0], band["layer"][1]
        self.assertEqual(rates["encoding"]["color"]["scale"]["type"], "log")
        self.assertEqual(rates["encoding"]["color"]["scale"]["domain"], [3.0, 300.0])
        self.assertEqual(others["encoding"]["color"]["scale"]["range"], ["#D55E00", "#f1f1f1"])
        self.assertEqual(len(others["encoding"]["color"]["scale"]["domain"]), 2)
        self.assertIsNotNone(others["encoding"]["color"]["legend"])
        # Tooltips on cells and on their text; only special cells show a note.
        counted = ["Row", "Column", "Text", "Count", "Total"]
        self.assertEqual([field["field"] for field in rates["encoding"]["tooltip"]], counted)
        self.assertEqual([field["field"] for field in others["encoding"]["tooltip"]], counted + ["Note"])
        self.assertEqual([layer["encoding"]["tooltip"] for layer in band["layer"][2:]],
                         [rates["encoding"]["tooltip"], others["encoding"]["tooltip"]])
        self.assertEqual(spec["title"]["text"], "Track loss by target size")
        self.assertTrue(spec["title"]["subtitle"][0].startswith("failures per 1000 evaluated frames, 3 sequences"))

    def test_crash_heatmap_of_nothing_but_zeros_is_left_out(self):
        # 1 crash in 1000 attempts rounds to zero, and 4 of 4 is too few attempts: no heatmap.
        rare = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[999, 50], crashed=[1, 0])}
        few = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 50], crashed=[4, 0])}
        for counts in (rare, few):
            self.assertNotIn("crash_rate_size_exp", self._items(counts))
            self.assertNotIn("crash_rate_size_exp", self._specs(counts))
        # One crash in 100 start attempts shows as 1 %.
        shown = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[99, 50], crashed=[1, 0])}
        self.assertIn("crash_rate_size_exp", self._items(shown))

    def test_spec_without_special_cells_has_no_layer_for_them(self):
        spec = self._specs({"a": self._counts(tracked=[950, 9990], failed=[50, 10])})["failure_rate_size_exp"]
        marks = [layer["mark"]["type"] for layer in spec["vconcat"][0]["layer"]]
        self.assertEqual(marks, ["rect", "text", "text"])
        self.assertEqual({cell["State"] for cell in spec["data"]["values"]}, {"value"})

    def test_spec_leaves_out_the_columns_the_figure_leaves_out(self):
        spec = self._specs({"a": self._counts(tracked=[0, 9990], failed=[0, 10])})["failure_rate_size_exp"]
        self.assertEqual({cell["Column"] for cell in spec["data"]["values"]}, {"10+"})
        self.assertEqual(spec["vconcat"][0]["encoding"]["x"]["sort"], ["10+"])

    def test_crash_spec_is_a_percentage(self):
        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0])}
        spec = self._specs(counts)["crash_rate_size_exp"]
        cells = self._cells(spec)
        self.assertEqual((cells[("A", "<10")]["Text"], cells[("A", "<10")]["Shade"], cells[("A", "<10")]["Light"]), ("100", 100, True))
        self.assertEqual((cells[("A", "10+")]["Text"], cells[("A", "10+")]["Count"], cells[("A", "10+")]["Total"]), ("0", 0, 40))
        scale = spec["vconcat"][0]["layer"][0]["encoding"]["color"]["scale"]
        self.assertEqual(scale["domain"], [0, 100])
        self.assertNotIn("type", scale)

    def test_joint_spec_has_a_panel_per_category(self):
        import numpy as np

        from vot.report import VegaSpec

        able = self._counts(tracked=[900, 9990], failed=[100, 10])
        unable = self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0])
        trackers = {"a": _FakeTracker("a", "A", "First"), "b": _FakeTracker("b", "B", "First"), "c": _FakeTracker("c", "C", "Second")}
        categories = [("First", [trackers["a"], trackers["b"]]), ("Second", [trackers["c"]])]
        report = self._report()
        items = report._items("exp", categories, {"a": able, "b": unable, "c": unable}, report._bins([]), 3)
        spec = next(item.spec for item in items if isinstance(item, VegaSpec) and item.identifier == "failure_rate_size_motion_exp")

        self.assertEqual([view["title"]["text"] for view in spec["concat"]], ["First", "Second"])
        self.assertEqual(spec["concat"][0]["title"]["subtitle"], "A, B")
        cells = {(cell["Category"], cell["Row"], cell["Column"]): cell for cell in spec["data"]["values"]}
        # First category: the blocked tracker is left out of the small row, so 100 of 1000.
        self.assertEqual((cells[("First", "<10", "<0.5")]["Text"], cells[("First", "<10", "<0.5")]["Total"]), ("100", 1000))
        # On large targets both count: 20 failures in 20000 frames.
        self.assertEqual((cells[("First", "10+", "0.5+")]["Text"], cells[("First", "10+", "0.5+")]["Count"]), ("1.0", 20))
        # The second category has no tracker that can start on small targets.
        self.assertEqual({cells[("Second", "<10", column)]["State"] for column in ("<0.5", "0.5+")}, {"blocked"})
        self.assertTrue(np.isfinite([cell["Total"] for cell in cells.values()]).all())

    def test_specs_are_plain_json(self):
        import json

        counts = {"a": self._counts(tracked=[950, 9990], failed=[50, 10], started=[0, 40], crashed=[40, 0]),
                  "b": self._counts(tracked=[0, 0], failed=[0, 0], started=[0, 0])}
        for identifier, spec in self._specs(counts).items():
            text = json.dumps(spec, allow_nan=False)   # raises on NaN or infinity
            self.assertEqual(json.loads(text), spec, identifier)

    def test_report_sums_the_sequences_of_a_tracker(self):
        import asyncio

        from vot.analysis.failurestates import FailureStates
        from vot.report import Coverage, Plot
        from vot.report.heatmap import FailureRateHeatmap

        def cell(tracked, failed):
            return self._counts(tracked=tracked, failed=failed).result(60)

        class _Grid:
            def __getitem__(self, key):
                # The first tracker has results for two sequences, none for the third.
                return {(0, 0): cell([450, 0], [50, 0]), (0, 1): cell([450, 9990], [50, 10]), (0, 2): None}[key]

        asked = []

        class _Stubbed(FailureRateHeatmap):
            async def _single_result(self, analysis, experiment, trackers, sequences):
                assert isinstance(analysis, FailureStates)
                asked.append((type(analysis).__name__, list(analysis.size_bins), list(analysis.motion_bins), analysis.window))
                return _Grid()

        report = _Stubbed(size_bins=[10], motion_bins=[0.5], joint_size_bins=[10], minimum=100, window=3, sequences="^keep")
        sequences = [_FakeSequence("keep_a"), _FakeSequence("keep_b"), _FakeSequence("keep_c"), _FakeSequence("other")]
        items = asyncio.run(report.perexperiment(_supervised_experiment(), [_FakeTracker("t0", "T0", "Cat")],
                                                 sequences))

        # The analysis gets the bins of the report and the selected sequences.
        self.assertEqual(asked, [("FailureStates", [10.0], [0.5], 3)])
        coverage = [item for item in items if isinstance(item, Coverage)]
        self.assertEqual([(c.experiment, c.sequences) for c in coverage], [("exp", ["keep_a", "keep_b", "keep_c"])])
        # 100 failures in 1000 evaluated frames over the two sequences with results.
        cells, _ = self._texts(next(item for item in items if isinstance(item, Plot)))
        self.assertIn("100", cells)

    def test_only_supervised_experiments_are_compatible(self):
        from unittest.mock import MagicMock

        from vot.experiment.multirun import SupervisedExperiment, UnsupervisedExperiment
        from vot.report.heatmap import FailureRateHeatmap

        supervised = MagicMock(spec=SupervisedExperiment)
        supervised.identifier = "baseline"
        self.assertTrue(FailureRateHeatmap().compatible(supervised))
        self.assertFalse(FailureRateHeatmap(experiments="^other$").compatible(supervised))
        self.assertFalse(FailureRateHeatmap().compatible(MagicMock(spec=UnsupervisedExperiment)))


class TestStackAnalysesTable(unittest.TestCase):
    """Tests for the overview table report's ``experiments`` filter."""

    @_duck
    class _Experiment:
        def __init__(self, identifier):
            self.identifier = identifier

        def compatible_analyses(self):
            return []

    # ``generate`` rejects an empty sequence list; the stubbed ``process`` never reads it.
    _SEQUENCES: list[typing.Any] = [object()]

    def _table(self, **kwargs):
        from vot.report.common import StackAnalysesTable

        class _Stubbed(StackAnalysesTable):
            async def process(self, analyses, experiment, trackers, sequences):
                return []

        return _Stubbed(**kwargs)

    def test_default_is_merged_overview(self):
        """Without a filter all experiments merge into a single Overview table."""
        import asyncio

        experiments = [self._Experiment("baseline"), self._Experiment("size_study")]
        result = asyncio.run(self._table().generate(experiments, [], self._SEQUENCES))

        self.assertEqual(list(result.keys()), ["Overview"])
        self.assertEqual(len(result["Overview"]), 1)

    def test_experiments_filter_splits_into_sections(self):
        """A filtered table lands in its experiment's own section, so one table
        entry per experiment replaces the merged Overview."""
        import asyncio

        experiments = [self._Experiment("baseline"), self._Experiment("size_study")]
        result = asyncio.run(self._table(experiments="^size_study$").generate(experiments, [], self._SEQUENCES))

        self.assertEqual(list(result.keys()), ["size_study"])
        self.assertEqual(len(result["size_study"]), 1)


@_duck
class _SpyExperiment:
    """An experiment stub that counts ``select`` / ``transform`` applications."""

    def __init__(self):
        self.select_calls = 0
        self.transform_calls = 0

    def select(self, sequences):
        self.select_calls += 1
        return list(sequences)

    def transform(self, sequences):
        self.transform_calls += 1
        return list(sequences)


class TestReportTransformOnce(unittest.TestCase):
    """Sequences must be selected and transformed exactly once per report path (the
    ``SeparableReport`` path used to transform twice)."""

    def test_process_selects_and_transforms_once(self):
        """``process`` (the raw-dataset entry point, e.g. the table) transforms once."""
        import asyncio
        from unittest.mock import MagicMock

        from vot.dataset import Sequence
        from vot.report import Report

        report = Report()
        exp = _SpyExperiment()

        async def fake_commit(analyses, experiment, trackers, sequences):
            return iter([])

        report._commit = fake_commit
        asyncio.run(report.process([], exp, [], [MagicMock(spec=Sequence), MagicMock(spec=Sequence)]))
        self.assertEqual(exp.select_calls, 1)
        self.assertEqual(exp.transform_calls, 1)

    def test_single_result_does_not_transform(self):
        """``_single_result`` (the SeparableReport path) never re-transforms."""
        import asyncio
        from unittest.mock import MagicMock

        from vot.analysis import Analysis
        from vot.dataset import Sequence
        from vot.report import Report

        report = Report()
        exp = _SpyExperiment()

        async def fake_commit(analyses, experiment, trackers, sequences):
            return iter(["result"])

        report._commit = fake_commit
        out = asyncio.run(report._single_result(MagicMock(spec=Analysis), exp, [], [MagicMock(spec=Sequence)]))
        self.assertEqual(out, "result")
        self.assertEqual(exp.transform_calls, 0)
        self.assertEqual(exp.select_calls, 0)


@_duck
class _NamedSequence:
    """A sequence with a name and a description, as a serialized report lists it."""

    def __init__(self, name: str) -> None:
        self.name = name

    def describe(self) -> dict[str, str]:
        return {"name": self.name}


class TestSerializedResults(unittest.TestCase):
    """The results document that ``vot analysis`` writes."""

    def test_an_experiment_lists_the_sequences_it_selects(self) -> None:
        import json
        import os
        import tempfile

        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.report import generate_serialized
        from vot.workspace.storage import LocalStorage

        sequences = [_NamedSequence(name) for name in ("ball", "car1", "car2")]
        with tempfile.TemporaryDirectory() as folder:
            storage = LocalStorage(folder)
            # Without transformers: multi-object and without hiding special objects.
            experiment = UnsupervisedExperiment("cars", storage, sequences=["car*"], multiobject=True,
                                                ignore_special=False)
            generate_serialized([], sequences, {experiment: {}}, storage, "json", "results")
            with open(os.path.join(folder, "results.json")) as handle:
                document = json.load(handle)

        self.assertEqual(list(document["sequences"]), ["ball", "car1", "car2"])
        self.assertEqual(document["results"]["cars"]["sequences"], ["car1", "car2"])


class TestLatexReport(unittest.TestCase):
    """Tests for the LaTeX document generator."""

    def test_does_not_write_stray_pdf_to_cwd(self):
        """Report generation must write only through ``storage``, never to the CWD."""
        import os
        import tempfile

        from vot.report import LinePlot
        from vot.report.latex import generate_latex_document
        from vot.workspace.storage import LocalStorage

        with tempfile.TemporaryDirectory() as directory:
            previous_cwd = os.getcwd()
            os.chdir(directory)
            try:
                storage = LocalStorage(os.path.join(directory, "store"))
                plot = LinePlot("plot1", "Frame", "Value", (0, 1), (0, 1), None)
                generate_latex_document([], [], {"Section": [plot]}, storage, multipart=True)
                stray = [name for name in os.listdir(directory) if name.endswith(".pdf")]
                self.assertEqual(stray, [], "no PDF should be written to the working directory")
            finally:
                os.chdir(previous_cwd)


class TestPreviewVideoGroups(unittest.TestCase):
    """How :class:`vot.report.video.PreviewVideos` splits the trackers over its videos."""

    @staticmethod
    def _trackers(count: int) -> list[typing.Any]:
        from vot.stack.tests import _OracleTracker
        return [_OracleTracker("tracker{}".format(index)) for index in range(count)]

    @staticmethod
    def _names(groups: list[list[typing.Any]]) -> list[list[int]]:
        return [[int(tracker.identifier[len("tracker"):]) for tracker in members] for members in groups]

    def test_all_trackers_share_a_video_by_default(self):
        from vot.report.video import PreviewVideos
        self.assertEqual(self._names(PreviewVideos()._groups(self._trackers(13))), [list(range(13))])

    def test_a_limit_that_is_not_exceeded_changes_nothing(self):
        from vot.report.video import PreviewVideos
        self.assertEqual(self._names(PreviewVideos(group=5)._groups(self._trackers(5))), [[0, 1, 2, 3, 4]])

    def test_trackers_are_dealt_out_in_turn(self):
        """Thirteen trackers with at most five per video give three videos, each mixing
        the start, the middle and the end of the report order."""
        from vot.report.video import PreviewVideos
        groups = self._names(PreviewVideos(group=5)._groups(self._trackers(13)))
        self.assertEqual(groups, [[0, 3, 6, 9, 12], [1, 4, 7, 10], [2, 5, 8, 11]])

    def test_consecutive_split(self):
        from vot.report.video import PreviewVideos
        groups = self._names(PreviewVideos(group=5, interleave=False)._groups(self._trackers(13)))
        self.assertEqual(groups, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]])

    def test_listed_groups_replace_the_split(self):
        """Listed trackers form the videos in the listed order; unlisted trackers, unknown
        names and empty groups are dropped."""
        from vot.report.video import PreviewVideos
        report = PreviewVideos(group=2, groups=[["tracker3", "tracker0"], ["missing"], ["tracker1", "missing"]])
        self.assertEqual(self._names(report._groups(self._trackers(5))), [[3, 0], [1]])


class TestPreviewVideoVersions(unittest.TestCase):
    """Two versions of one tracker, as `vot report` finds them among the stored results."""

    def test_each_version_keeps_its_trajectories_key_and_video(self):
        import shutil
        import tempfile
        from pathlib import Path

        import vot.stack.tests as harness
        from vot.experiment import run_experiment
        from vot.report.video import PreviewRun, PreviewVideos, Trajectories, tracker_key

        directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        try:
            first = harness._OracleTracker("oracle", version="v1")
            second = harness._OracleTracker("oracle", miss_every=2, version="v2")
            stack = {"title": "versions", "experiments": {"unsupervised": {
                "type": "unsupervised", "repetitions": 1, "analyses": [{"type": "average_accuracy"}]}}}
            run = harness._StackRun(directory, stack, first, kind="single")
            experiment = next(iter(run.workspace.stack))
            sequences = experiment.transform(experiment.select(list(run.workspace.dataset)))
            run_experiment(experiment, second, sequences)
            sequence = sequences[0]
            obj = sequence.objects()[0]

            trajectories = Trajectories(experiment)
            ones, twos = trajectories.of(first, sequence, obj), trajectories.of(second, sequence, obj)
            assert ones[0] is not None and twos[0] is not None
            self.assertFalse(ones[0].equals(twos[0]))

            self.assertNotEqual(tracker_key(obj, first), tracker_key(obj, second))
            casts = PreviewVideos(separate=True)._casts(experiment, [first, second], sequence, PreviewRun.whole())
            self.assertEqual(len({name for name, _, _ in casts}), 2)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class TestReportWithoutResults(unittest.TestCase):
    """A report for a tracker without results stops at once and leaves nothing running."""

    def test_no_executor_thread_is_left_behind(self):
        import shutil
        import tempfile
        import threading
        from pathlib import Path
        from unittest import mock

        import vot.stack.tests as harness
        from vot.analysis import MissingResultsException
        from vot.analysis.processor import DebugExecutor
        from vot.report import generate_document

        created: list[DebugExecutor] = []

        def debug_executor(debug: bool = False) -> DebugExecutor:
            del debug
            created.append(DebugExecutor())
            return created[-1]

        directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        try:
            stack = {"title": "missing", "experiments": {"unsupervised": {
                "type": "unsupervised", "repetitions": 1, "analyses": [{"type": "average_accuracy"}]}}}
            run = harness._StackRun(directory, stack, harness._OracleTracker("stored"), kind="single")
            before = threading.active_count()
            with mock.patch("vot.analysis.processor.create_executor", debug_executor):
                with self.assertRaises(MissingResultsException):
                    generate_document(run.workspace, [harness._OracleTracker("missing")], "html", "missing")
            alive = [executor for executor in created if executor._thread.is_alive()]
            for executor in alive:
                executor.shutdown(wait=True)
            self.assertEqual(alive, [])
            self.assertEqual(threading.active_count(), before)
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class TestReportOfSelectedSequences(unittest.TestCase):
    """Experiments that run on different sequences, in a report of a few sequences."""

    STACK = {"title": "selections", "experiments": {
        "a": {"type": "unsupervised", "repetitions": 1, "sequences": ["first"],
              "analyses": [{"type": "average_accuracy"}]},
        "b": {"type": "unsupervised", "repetitions": 1, "sequences": ["second"],
              "analyses": [{"type": "average_accuracy"}]}}}

    @classmethod
    def setUpClass(cls) -> None:
        import tempfile
        from pathlib import Path

        import vot.stack.tests as harness

        cls.directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        cls.stack_run = harness._StackRun(cls.directory, cls.STACK, harness._OracleTracker("perfect"), kind="single")

    @classmethod
    def tearDownClass(cls) -> None:
        import shutil
        shutil.rmtree(cls.directory, ignore_errors=True)

    def _report(self, name: str, sequences: list[str]) -> list[typing.Any]:
        """Writes the default report of the given sequences in a thread, so that a report
        that never ends fails the test; returns its text, or the error it stopped with."""
        import threading

        from vot.report import generate_document

        outcome: list[typing.Any] = []

        def write() -> None:
            try:
                generate_document(self.stack_run.workspace, [self.stack_run.tracker], "html", name,
                                  select_sequences=sequences)
                outcome.append((self.directory / "reports" / name / "report.html").read_text())
            except Exception as error:
                outcome.append(error)

        worker = threading.Thread(target=write, daemon=True)
        worker.start()
        worker.join(120)
        return outcome

    def test_an_experiment_without_selected_sequences_is_left_out(self):
        with self.assertLogs("vot", level="WARNING") as logs:
            outcome = self._report("first_only", ["first"])

        self.assertEqual(len(outcome), 1)
        self.assertIsInstance(outcome[0], str)
        self.assertTrue(any("Experiment b has no sequences" in line for line in logs.output))

    def test_a_selection_of_no_sequences_is_an_error(self):
        from vot import ToolkitException

        with self.assertLogs("vot", level="WARNING"):
            outcome = self._report("typo", ["frist"])

        self.assertEqual(len(outcome), 1)
        self.assertIsInstance(outcome[0], ToolkitException)


class TestOverlayRegions(unittest.TestCase):
    """Region data an interactive preview hands to the report page."""

    def test_region_encodings(self):
        import numpy as np

        from vot.region import Point, Special, SpecialCode
        from vot.region.shapes import Mask, Polygon, Rectangle
        from vot.report.overlay import encode_region

        self.assertIsNone(encode_region(None))
        self.assertEqual(encode_region(Special(SpecialCode.FAILURE)), 2)
        self.assertEqual(encode_region(Special(SpecialCode.CRASH)), 3)
        # Rounded to 0.1 px; whole numbers have no fraction.
        self.assertEqual(encode_region(Rectangle(10.04, 12.0, 14.26, 10)), [10, 12, 14.3, 10])
        self.assertEqual(encode_region(Polygon([(0, 0), (4.5, 0), (4.5, 3)])), {"p": [0, 0, 4.5, 0, 4.5, 3]})
        self.assertEqual(encode_region(Point(3, 4.25)), {"c": [3, 4.2]})

        pixels = np.array([[0, 1, 1], [1, 1, 0]], dtype=np.uint8)
        encoded = encode_region(Mask(pixels, offset=(7, 9)))
        self.assertEqual(encoded["m"], [7, 9, 3, 2])
        # Run lengths, row by row and zeros first: 0 | 1 1 1 1 | 0.
        self.assertEqual(encoded["r"], [1, 4, 1])
        # Decoding paints the same pixels.
        painted, position, on = [], 0, False
        for run in encoded["r"]:
            painted += [1 if on else 0] * run
            position, on = position + run, not on
        self.assertEqual(painted, pixels.flatten().tolist())

        self.assertEqual(encode_region(Mask(np.zeros((4, 4), dtype=np.uint8))), {"m": [0, 0, 0, 0], "r": []})

    def test_a_run_is_cut_to_the_frames_it_covers(self):
        """Frames an anchor run never reached (unknown state) are not written."""
        from vot.region import Special, SpecialCode
        from vot.region.shapes import Rectangle
        from vot.report.overlay import encode_run

        unknown = Special(SpecialCode.UNKNOWN)
        regions = [unknown, None, Special(SpecialCode.INITIALIZATION), Rectangle(1, 2, 3, 4),
                   Special(SpecialCode.FAILURE), unknown, Rectangle(5, 6, 7, 8), unknown, unknown]
        self.assertEqual(encode_run(regions), {"s": 2, "r": [1, [1, 2, 3, 4], 2, 0, [5, 6, 7, 8]]})
        self.assertIsNone(encode_run([unknown, None]))
        self.assertIsNone(encode_run(None))

    def test_overlap_with_the_groundtruth_is_stored_per_frame(self):
        """One level per frame of the run, from ``0`` (apart) to ``z`` (the same region),
        and ``-`` where the tracker or the groundtruth has no region to compare."""
        from vot.region import Special, SpecialCode
        from vot.region.shapes import Rectangle
        from vot.report.overlay import encode_run

        truth = [Rectangle(0, 0, 10, 10), Rectangle(0, 0, 10, 10), None, Rectangle(0, 0, 10, 10),
                 Rectangle(0, 0, 10, 10), Rectangle(0, 0, 10, 10)]
        regions = [None, Rectangle(0, 0, 10, 10), Rectangle(0, 0, 10, 10), Special(SpecialCode.FAILURE),
                   Rectangle(50, 50, 10, 10), Rectangle(0, 0, 10, 5)]
        run = encode_run(regions, truth, (100, 100))
        assert run is not None
        self.assertEqual(run["s"], 1)
        # The same region, no groundtruth, a failure, no overlap, half of the groundtruth.
        self.assertEqual(run["o"][:4], "z--0")
        self.assertIn(run["o"][4], "hi")
        self.assertEqual(len(run["o"]), len(run["r"]))
        self.assertNotIn("o", encode_run(regions) or {})


class _ThreeTrackerWorkspace(unittest.TestCase):
    """A workspace with two experiments, two sequences and three trackers (one perfect,
    two that fail regularly), built once per subclass."""

    STACK = {"title": "previews", "experiments": {
        "baseline": {"type": "supervised", "repetitions": 1, "skip_initialize": 5,
                     "analyses": [{"type": "supervised_average_ar", "sensitivity": 30}]},
        "unsupervised": {"type": "unsupervised", "repetitions": 1,
                         "analyses": [{"type": "average_accuracy"}]}}}

    @classmethod
    def setUpClass(cls) -> None:
        import tempfile
        from pathlib import Path

        import vot.stack.tests as harness
        from vot.experiment import run_experiment
        from vot.tracker import Tracker

        cls.directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        cls.trackers: list[Tracker] = [harness._OracleTracker("perfect"),
                                       harness._OracleTracker("misser", miss_every=15),
                                       harness._OracleTracker("worse", miss_every=7)]
        cls.stack_run = harness._StackRun(cls.directory, cls.STACK, cls.trackers[0], kind="single")
        for tracker in cls.trackers[1:]:
            for experiment in cls.stack_run.workspace.stack:
                run_experiment(experiment, tracker, experiment.select(list(cls.stack_run.workspace.dataset)))

    @classmethod
    def tearDownClass(cls) -> None:
        import shutil
        shutil.rmtree(cls.directory, ignore_errors=True)

    def _document(self, name: str, format: str, kind: str, **settings: typing.Any) -> tuple[typing.Any, list[str]]:
        """Writes a report with only the given report type; returns its directory and its
        files by relative path."""
        from vot.report import ReportConfiguration, generate_document

        index = [dict(type=kind, **settings)]
        generate_document(self.stack_run.workspace, self.trackers, format, name, report=ReportConfiguration(index=index))
        directory = self.directory / "reports" / name
        files = sorted(str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file())
        return directory, files


class TestPreviewVideoReports(_ThreeTrackerWorkspace):
    """Preview videos in whole reports."""

    def _report(self, name: str, format: str = "html", **settings: typing.Any) -> tuple[typing.Any, list[str]]:
        """Writes a report with only preview videos; returns its directory and its files."""
        return self._document(name, format, "preview_videos", **settings)

    @staticmethod
    def _size(path: typing.Any) -> tuple[int, int, int]:
        """Width, height and number of frames of a video file."""
        width, height, frames, _ = _video_info(path)
        return width, height, frames

    def test_interactive_preview_stores_frames_once_and_regions_beside_them(self):
        import json

        import vot.stack.tests as harness

        directory, files = self._report("interactive", interactive=True, groundtruth=True)
        # One video per sequence, shared by both experiments; one region script per
        # experiment and sequence.
        self.assertEqual(files, ["baseline/first.overlay.js", "baseline/second.overlay.js", "report.html",
                                 "sequences/first.mp4", "sequences/second.mp4",
                                 "unsupervised/first.overlay.js", "unsupervised/second.overlay.js"])
        # Plain frames only: no legend strip.
        self.assertEqual(self._size(directory / "sequences" / "first.mp4"), (harness.WIDTH, harness.HEIGHT, 60))

        text = (directory / "baseline" / "first.overlay.js").read_text()
        prefix = 'votOverlayData("baseline/first", '
        self.assertTrue(text.startswith(prefix) and text.rstrip().endswith(");"))
        data = json.loads(text.rstrip()[len(prefix):-2])
        self.assertEqual((data["fps"], data["frames"], data["runs"]), (30, 60, ["repetition 1"]))
        self.assertEqual([track["group"] for track in data["tracks"]], ["groundtruth", "perfect", "misser", "worse"])
        self.assertEqual([track["groundtruth"] for track in data["tracks"]], [True, False, False, False])
        colors = [track["color"] for track in data["tracks"]]
        self.assertEqual(len(set(colors)), 4)

        groundtruth, perfect, misser, _ = [track["runs"][0] for track in data["tracks"]]
        self.assertEqual((groundtruth["s"], len(groundtruth["r"])), (0, 60))
        self.assertEqual(groundtruth["r"][4], [12, 12, 14, 10])
        # The perfect tracker reports the groundtruth from the second frame on and never fails.
        self.assertEqual(perfect["r"][0], 1)
        self.assertEqual(perfect["r"][4], groundtruth["r"][4])
        self.assertNotIn(2, perfect["r"])
        # Failures are kept as their code.
        self.assertIn(2, misser["r"])
        # The overlap is stored where both have a region; here always the top level.
        self.assertEqual(len(perfect["o"]), len(perfect["r"]))
        self.assertEqual(set(perfect["o"]), {"-", "z"})
        self.assertNotIn("o", groundtruth)

        html = (directory / "report.html").read_text()
        self.assertEqual(html.count('class="overlay-player"'), 4)
        self.assertEqual(html.count('src="sequences/first.mp4"'), 2)
        self.assertIn('data-source="unsupervised/second.overlay.js"', html)
        self.assertIn("window.votOverlayData", html)

    def test_groundtruth_of_an_interactive_preview_starts_hidden_unless_asked_for(self):
        import json

        directory, _ = self._report("interactive_hidden", interactive=True)
        text = (directory / "unsupervised" / "second.overlay.js").read_text()
        data = json.loads(text[text.index("{"):text.rstrip().rindex(")")])
        self.assertEqual([track["visible"] for track in data["tracks"]], [False, True, True, True])

    def test_grouped_videos_name_their_trackers_under_the_frame(self):
        import vot.stack.tests as harness

        directory, files = self._report("grouped", group=2, groundtruth=True)
        videos = [name for name in files if name.endswith(".mp4")]
        self.assertEqual(videos, ["{}/{}_group{}.mp4".format(experiment, sequence, group)
                                  for experiment in ("baseline", "unsupervised")
                                  for sequence in ("first", "second") for group in (1, 2)])
        width, height, frames = self._size(directory / "baseline" / "first_group1.mp4")
        self.assertEqual((width, frames), (harness.WIDTH, 60))
        # The legend is a strip under the frame, of even height.
        self.assertGreater(height, harness.HEIGHT)
        self.assertEqual(height % 2, 0)
        self.assertNotIn("overlay-player", (directory / "report.html").read_text())

    def test_names_next_to_the_boxes_leave_the_frame_as_it_is(self):
        import vot.stack.tests as harness

        directory, files = self._report("labels", legend=False)
        self.assertEqual([name for name in files if name.endswith(".mp4")],
                         ["baseline/first.mp4", "baseline/second.mp4", "unsupervised/first.mp4", "unsupervised/second.mp4"])
        self.assertEqual(self._size(directory / "baseline" / "first.mp4"), (harness.WIDTH, harness.HEIGHT, 60))

    def test_trackers_of_a_shared_video_have_colours_of_their_own(self):
        """Styles go by position within a video: every video starts from the first style."""
        import asyncio

        from vot.report.annotation import AnnotatedObjectVideo
        from vot.report.video import PreviewVideos

        report = PreviewVideos(groups=[["perfect"], ["misser", "worse"]], groundtruth=True)
        experiment = self.stack_run.experiment("unsupervised")
        sequences = experiment.transform(experiment.select(list(self.stack_run.workspace.dataset)))
        videos = asyncio.run(report.perexperiment(experiment, self.trackers, sequences[:1]))
        self.assertEqual([video.identifier for video in videos],
                         ["unsupervised/first_group1", "unsupervised/first_group2"])
        colours = []
        for video in videos:
            assert isinstance(video, AnnotatedObjectVideo)
            colours.append({key: video._box_label_color(key) for key in video._box_labels})
        self.assertEqual(len(set(colours[1].values())), 3)
        self.assertEqual(colours[0]["_groundtruth_object"], colours[1]["_groundtruth_object"])
        self.assertEqual(colours[0]["object_perfect"], colours[1]["object_misser"])

    def test_outlines_only(self):
        """Without the fill the pixels inside a region stay those of the frame."""
        import asyncio

        import numpy as np

        from vot.report import ObjectVideo
        from vot.report.video import PreviewVideos

        experiment = self.stack_run.experiment("unsupervised")
        sequences = experiment.transform(experiment.select(list(self.stack_run.workspace.dataset)))
        frame = sequences[0].frame(30).image()
        # The target is at x 25 to 39 and y 12 to 22 in this frame.
        inside = (slice(15, 19), slice(28, 36))
        changed = {}
        for fill in (True, False):
            report = PreviewVideos(separate=True, fill=fill)
            video = asyncio.run(report.perexperiment(experiment, self.trackers[:1], sequences[:1]))[0]
            assert isinstance(video, ObjectVideo)
            # The frame with its regions only, no title or counter.
            drawn = ObjectVideo.render(video, 30)
            changed[fill] = bool(np.any(drawn[inside] != frame[inside]))
        self.assertEqual(changed, {True: True, False: False})

    def test_standalone_export_leaves_interactive_previews_out(self):
        _, files = self._report("standalone", format="plots", interactive=True)
        self.assertEqual([name for name in files if name.endswith((".avi", ".gif", ".mp4"))], [])


class TestSpeedPlot(unittest.TestCase):
    """The per-frame speed plot: a smoothed line over faint raw samples, with restarts marked."""

    def test_rolling_median_removes_single_spikes(self):
        import numpy as np

        from vot.report.speedplot import rolling_median

        values = np.array([10.0, 10, 10, 1, 10, 10, 10, 100, 10, 10])
        self.assertEqual(rolling_median(values, 3).tolist(), [10.0] * 10)
        self.assertEqual(rolling_median(values, 1).tolist(), values.tolist())
        self.assertEqual(len(rolling_median(values, 4)), len(values))

    def test_restart_frames_are_left_out_of_the_line(self):
        from vot.report.speedplot import SpeedCurve

        samples = [(frame, 100.0) for frame in range(10)]
        samples[4] = (4, 5.0)
        curve = SpeedCurve.of(samples, restarts=[4])

        frames, fps = curve.smoothed(window=3)
        self.assertNotIn(4.0, frames.tolist())
        self.assertEqual(set(fps.tolist()), {100.0})

    def test_plot_draws_raw_samples_a_line_and_the_restarts(self):
        import matplotlib.colors
        import numpy as np

        from vot.report.speedplot import SpeedCurve, SpeedPlot

        tracker = _FakeTracker("kcf", "KCF", "Correlation")
        plot = SpeedPlot("fps", window=5)
        plot(tracker, SpeedCurve.of([(frame, 50.0 + frame % 7) for frame in range(60)], restarts=[20, 40]))

        raw, line = plot.axes.lines
        self.assertLess(matplotlib.colors.to_rgba(raw.get_color())[3], 1)
        self.assertGreater(line.get_linewidth(), raw.get_linewidth())
        dots = plot.axes.collections[0]
        self.assertEqual(np.asarray(dots.get_offsets())[:, 0].tolist(), [20.0, 40.0])
        # Everything of a tracker carries its id, so the report page can hide it together.
        self.assertEqual({raw.get_gid(), line.get_gid(), dots.get_gid()}, {raw.get_gid()})
        legend = plot.axes.get_legend()
        assert legend is not None
        self.assertEqual([text.get_text() for text in legend.get_texts()], ["tracker restarted"])

    def test_a_window_of_one_draws_the_raw_frame_rates_only(self):
        from vot.report.speedplot import SpeedCurve, SpeedPlot

        plot = SpeedPlot("fps", window=1)
        plot(_FakeTracker("kcf", "KCF", "Correlation"), SpeedCurve.of([(frame, 50.0) for frame in range(10)], restarts=[]))

        self.assertEqual(len(plot.axes.lines), 1)
        self.assertEqual(len(plot.axes.collections), 0)
        self.assertIsNone(plot.axes.get_legend())


class TestSpeedPlotReports(_ThreeTrackerWorkspace):
    """Speed plots of a whole experiment."""

    def test_restarts_of_a_failing_tracker_are_marked(self):
        import asyncio

        import numpy as np

        from vot.report.common import SequenceSpeedPlots

        experiment = self.stack_run.experiment("baseline")
        sequences = experiment.transform(experiment.select(list(self.stack_run.workspace.dataset)))
        report = SequenceSpeedPlots()

        perfect, misser = self.trackers[0], self.trackers[1]
        self.assertEqual(report._restarts(experiment, perfect, sequences[0]), [])
        restarts = report._restarts(experiment, misser, sequences[0])
        self.assertGreater(len(restarts), 0)

        plots = asyncio.run(report.perexperiment(experiment, [perfect, misser], sequences[:1]))
        marked = [x for dots in plots[0].axes.collections for x in np.asarray(dots.get_offsets())[:, 0].tolist()]
        self.assertEqual(marked, [float(frame) for frame in restarts])


class TestSpeedPlotsOfPartialResults(unittest.TestCase):
    """The default report when a tracker has no results in an experiment without analyses."""

    STACK = {"title": "partial", "experiments": {
        "scored": {"type": "unsupervised", "repetitions": 1, "analyses": [{"type": "average_accuracy"}]},
        "unscored": {"type": "unsupervised", "repetitions": 1}}}

    def test_the_report_shows_the_trackers_that_were_evaluated(self):
        import shutil
        import tempfile
        from pathlib import Path

        import vot.stack.tests as harness
        from vot.experiment import run_experiment
        from vot.report import generate_document

        directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        try:
            everywhere, scored_only = harness._OracleTracker("everywhere"), harness._OracleTracker("scored_only")
            run = harness._StackRun(directory, self.STACK, everywhere, kind="single")
            scored = run.experiment("scored")
            run_experiment(scored, scored_only, scored.select(list(run.workspace.dataset)))

            generate_document(run.workspace, [everywhere, scored_only], "plots", "partial")

            files = sorted(path.name for path in (directory / "reports" / "partial").rglob("*.pdf"))
            speed_plots = [name for name in files if "fps_" in name]
            self.assertEqual(len([name for name in speed_plots if "fps_scored_" in name]), 2)
            self.assertEqual(len([name for name in speed_plots if "fps_unscored_" in name]), 2)
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def test_a_sequence_nobody_was_evaluated_on_gets_no_plot(self):
        import asyncio
        import shutil
        import tempfile
        from pathlib import Path

        import vot.stack.tests as harness
        from vot.report.common import SequenceSpeedPlots

        directory = Path(tempfile.mkdtemp(prefix="vot_report_test_"))
        try:
            run = harness._StackRun(directory, self.STACK, harness._OracleTracker("everywhere"), kind="single")
            experiment = run.experiment("unscored")
            sequences = experiment.transform(experiment.select(list(run.workspace.dataset)))
            absent = harness._OracleTracker("absent")

            report = SequenceSpeedPlots()
            self.assertEqual(asyncio.run(report.perexperiment(experiment, [absent], sequences)), [])
            plots = asyncio.run(report.perexperiment(experiment, [absent, run.tracker], sequences))
            self.assertEqual(len(plots), len(sequences))
        finally:
            shutil.rmtree(directory, ignore_errors=True)


class TestFFmpegWriter(unittest.TestCase):
    """The ffmpeg-based writer."""

    def setUp(self) -> None:
        from vot.report.videowriter import VideoWriterFFmpeg
        if VideoWriterFFmpeg.program() is None:
            self.skipTest("the ffmpeg program is not installed")

    @staticmethod
    def _write(path: str, crf: int | None, width: int = 63, height: int = 47, frames: int = 12) -> None:
        import numpy as np

        from vot.report.videowriter import VideoWriterFFmpeg

        random = np.random.RandomState(1)
        writer = VideoWriterFFmpeg(path, fps=25, crf=crf)
        try:
            for _ in range(frames):
                writer(random.randint(0, 255, (height, width, 3), dtype=np.uint8))
        finally:
            writer.close()

    def test_writes_every_frame_with_even_sides(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "video.mp4")
            self._write(path, None)
            width, height, frames, fps = _video_info(path)

            # 63 x 47 is padded to even sides; the frame count is unchanged.
            self.assertEqual((width, height, frames), (64, 48, 12))
            self.assertAlmostEqual(fps, 25.0, places=3)

    def test_a_higher_rate_factor_gives_a_smaller_file(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            sizes = {}
            for crf in (18, 40):
                path = os.path.join(directory, "video{}.mp4".format(crf))
                self._write(path, crf)
                sizes[crf] = os.path.getsize(path)
            self.assertLess(sizes[40], sizes[18])

    def test_a_failure_of_the_program_is_reported(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                self._write(os.path.join(directory, "missing", "video.mp4"), None)


class TestVegaEmbedding(unittest.TestCase):
    """A Vega-Lite spec is inlined into a script of the page."""

    def test_a_label_cannot_end_the_script(self):
        import json
        import re
        import tempfile

        from dominate.tags import div

        from vot.report import VegaSpec
        from vot.report.html import Media
        from vot.workspace.storage import LocalStorage

        label = "</script><script>alert(1)</script> & <b>"
        spec = {"data": {"values": [{"Row": label}]}}

        with tempfile.TemporaryDirectory() as directory:
            with div() as page:
                Media(LocalStorage(directory), videos=0).insert(VegaSpec("heatmap", spec))
            html = page.render()

        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("<script>alert", html)
        embedded = re.search(r"vegaEmbed\('#vega_heatmap', (.*), \{actions: true\}\)", html)
        assert embedded is not None
        self.assertEqual(json.loads(embedded.group(1)), spec)


class TestFailureRateReports(_ThreeTrackerWorkspace):
    """The failure rate heatmaps in whole reports."""

    SETTINGS = dict(minimum=1, attempts=1, size_bins=[20, 40, 80], joint_size_bins=[40])

    def test_html_report_holds_the_heatmaps_of_the_supervised_experiment(self):
        import json

        directory, files = self._document("rates_html", "html", "failure_rate_heatmap", **self.SETTINGS)
        identifiers = ("failure_rate_size_baseline", "failure_rate_motion_baseline", "failure_rate_size_motion_baseline")
        # The page plus a spec file per live heatmap.
        self.assertEqual(files, sorted(["report.html"] + [identifier + ".vl.json" for identifier in identifiers]))
        text = (directory / "report.html").read_text()
        for identifier in identifiers:
            # Once live, once as the static figure.
            self.assertEqual(text.count('data-identifier="%s"' % identifier), 2)
            self.assertIn("vegaEmbed('#vega_%s'" % identifier, text)
            spec = json.loads((directory / (identifier + ".vl.json")).read_text())
            self.assertTrue(spec["data"]["values"])
        # No categories: all three trackers in one band.
        spec = json.loads((directory / "failure_rate_size_baseline.vl.json").read_text())
        self.assertEqual(sorted({cell["Row"] for cell in spec["data"]["values"]}), ["misser", "perfect", "worse"])
        # The unsupervised experiment has no failures to attribute.
        self.assertNotIn("failure_rate_size_unsupervised", text)

    def test_plots_are_written_as_files(self):
        _, files = self._document("rates_plots", "plots", "failure_rate_heatmap", **self.SETTINGS)
        for identifier in ("failure_rate_size_baseline", "failure_rate_motion_baseline", "failure_rate_size_motion_baseline"):
            self.assertIn("baseline_%s.pdf" % identifier, files)
            self.assertIn("baseline_%s.png" % identifier, files)

    def test_alias_resolves_to_the_report(self):
        from vot.report import ReportConfiguration
        from vot.report.heatmap import FailureRateHeatmap

        configuration = ReportConfiguration(index=[dict(type="failure_rate_heatmap", minimum=7)])
        report = configuration.index[0]
        assert isinstance(report, FailureRateHeatmap)
        self.assertEqual(report.minimum, 7)

    def test_totals_agree_with_the_failure_counts(self):
        from vot.analysis.failures import CrashCount, FailureCount
        from vot.analysis.failurestates import FailureStates

        experiment = self.stack_run.experiment("baseline")
        sequences = experiment.select(list(self.stack_run.workspace.dataset))
        failures = {}
        for tracker in self.trackers:
            total = 0.0
            for sequence in sequences:
                states = FailureStates(size_bins=[10, 100], motion_bins=[0.1]).subcompute(experiment, tracker, sequence, [])
                counted = FailureCount().subcompute(experiment, tracker, sequence, [])[0]
                crashed = CrashCount().subcompute(experiment, tracker, sequence, [])[0]
                self.assertEqual(states[8][0], counted)
                self.assertEqual(states[8][2], crashed)
                # Every failure with the target in view has a size, and every tracked frame too.
                self.assertEqual(sum(states[1]), states[8][0] - states[8][1])
                self.assertEqual(sum(states[0]), states[8][4])
                total += states[8][0]
            failures[tracker.identifier] = total
        self.assertEqual(failures["perfect"], 0)
        self.assertGreater(failures["misser"], 0)
        self.assertGreater(failures["worse"], failures["misser"])
