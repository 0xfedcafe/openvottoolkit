"""Tests for the experiment stack module.

Besides loading every integrated stack, each one is run end to end on a small
synthetic dataset with an in-process tracker that follows the ground truth, to catch
experiments and analyses that only break in combination.
"""

import logging
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np
import yaml

from vot.dataset import Frame
from vot.region import Point, Region, Special, SpecialCode, calculate_overlap
from vot.region.io import write_trajectory
from vot.region.shapes import Mask, Rectangle
from vot.tracker import FrameObjects, ObjectStatus, OnlineTrackerRuntime, Tracker
from vot.utilities import Registry, write_properties
from vot.workspace import NullStorage, Workspace
from vot.stack import Stack, list_integrated_stacks, resolve_stack


def setUpModule() -> None:
    """Keeps progress bars and expected warnings out of the test report."""
    logging.getLogger("vot").setLevel(logging.CRITICAL)

class NoWorkspace:
    """Empty workspace, does not save anything."""

    @property
    def storage(self) -> NullStorage:
        """Returns the storage object for the workspace."""
        return NullStorage()

class TestStacks(unittest.TestCase):
    """Tests for the experiment stack utilities."""

    def test_stacks(self) -> None:
        """Test loading integrated stacks."""

        stacks = list_integrated_stacks()
        for stack_name in stacks:
            try:
                stack_path = resolve_stack(stack_name)
                if stack_path is None:
                    self.fail("Stack {} not found".format(stack_name))
                    continue
                with open(stack_path, 'r') as fp:
                    stack_metadata = yaml.load(fp, Loader=yaml.BaseLoader)
                    Stack(stack_name, NoWorkspace(), **stack_metadata)
            except Exception as e:
                self.fail("Stack {}: {}".format(stack_name, e))


WIDTH, HEIGHT = 64, 48


def _same_region(first: Region, second: Region) -> bool:
    """Whether two regions describe the same target."""
    if isinstance(first, Special) or isinstance(second, Special):
        return False
    if isinstance(first, Point) or isinstance(second, Point):
        return isinstance(first, Point) and isinstance(second, Point) \
            and first.x == second.x and first.y == second.y
    return calculate_overlap(first, second) > 0.999


class _OracleRuntime(OnlineTrackerRuntime):
    """In-process tracker runtime that answers every frame with its ground truth.

    Targets are matched by the region their query starts from; a query without a region
    (a text prompt) means the only object. Absent targets are reported as unknown with
    confidence 0. With ``miss_every``, every n-th answer after an initialization is off
    target.
    """

    def __init__(self, tracker: Tracker, miss_every: int = 0) -> None:
        super().__init__(tracker)
        self._miss_every = miss_every
        self._targets: list[str | None] = []
        self._bare = False
        self._answers = 0

    @property
    def multiobject(self) -> bool:
        return True

    def stop(self) -> None:
        self._targets = []

    def restart(self) -> None:
        self._targets = []

    def _identify(self, frame: Frame, status: ObjectStatus) -> str | None:
        for identifier in frame.objects():
            truth = frame.object(identifier)
            if truth is not None and _same_region(status.region, truth):
                return identifier
        if isinstance(status.region, Special) or len(frame.objects()) == 1:
            return None
        raise AssertionError("The query region matches no object of the frame")

    def _answer(self, frame: Frame, target: str | None, miss: bool) -> ObjectStatus:
        truth = frame.groundtruth() if target is None else frame.object(target)
        if truth is None or isinstance(truth, Special):
            return ObjectStatus(Special(SpecialCode.UNKNOWN), {"confidence": 0.0})
        if miss:
            away: Region = Point(0, 0) if isinstance(truth, Point) else Rectangle(0, 0, 1, 1)
            return ObjectStatus(away, {"confidence": 0.1})
        return ObjectStatus(truth, {"confidence": 1.0})

    def _step(self, frame: Frame, new: FrameObjects | None, first: bool) -> tuple[FrameObjects, float]:
        if first:
            self._targets = []
            self._answers = 0
            self._bare = isinstance(new, ObjectStatus)
        else:
            self._answers += 1
        added = [new] if isinstance(new, ObjectStatus) else list(new or [])
        for status in added:
            self._targets.append(self._identify(frame, status))
        miss = not first and self._miss_every > 0 and self._answers % self._miss_every == 0
        statuses = [self._answer(frame, target, miss) for target in self._targets]
        if self._bare:
            return statuses[0], 0.001
        return statuses, 0.001

    def initialize(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        return self._step(frame, new, True)

    def update(self, frame: Frame, new: FrameObjects | None = None) -> tuple[FrameObjects, float]:
        return self._step(frame, new, False)


class _OracleTracker(Tracker):
    """A registry-free tracker whose runtime is :class:`_OracleRuntime`."""

    def __init__(self, identifier: str = "oracle", miss_every: int = 0, version: str | None = None) -> None:
        super().__init__(identifier, "tests", command="none", version=version)
        self._miss_every = miss_every

    def runtime(self, log: bool = False) -> _OracleRuntime:
        del log
        return _OracleRuntime(self, self._miss_every)


def _block(x: int, y: int, width: int = 12, height: int = 10) -> Mask:
    """A filled rectangle as a mask region."""
    return Mask(np.ones((height, width), dtype=np.uint8), offset=(x, y))


_EMPTY = Mask(np.zeros((1, 1), dtype=np.uint8))


def _write_sequence(root: Path, name: str, length: int, objects: dict[str, list[Region]],
                    anchors: dict[int, int] | None = None, tags: dict[str, list[bool]] | None = None,
                    metadata: dict[str, Any] | None = None, raw_groundtruth: list[str] | None = None) -> None:
    """Writes a sequence in the toolkit's own layout.

    :param objects: Ground truth per object id; a single object is stored as
        ``groundtruth.txt``, several as ``groundtruth_<id>.txt``.
    :param anchors: Frame index to +1 (forward anchor) or -1 (backward anchor).
    :param raw_groundtruth: Lines to store as ``groundtruth.txt`` verbatim instead of
        ``objects``, for annotations spelled the way published datasets spell them.
    """
    directory = root / name
    (directory / "color").mkdir(parents=True)
    image = np.random.RandomState(len(name) + length).randint(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    first = directory / "color" / "00000001.jpg"
    cv2.imwrite(str(first), image)
    for index in range(2, length + 1):
        shutil.copyfile(first, directory / "color" / "{:08d}.jpg".format(index))

    if raw_groundtruth is not None:
        (directory / "groundtruth.txt").write_text("\n".join(raw_groundtruth) + "\n")
    elif len(objects) == 1:
        write_trajectory(str(directory / "groundtruth.txt"), next(iter(objects.values())))
    else:
        for identifier, regions in objects.items():
            write_trajectory(str(directory / "groundtruth_{}.txt".format(identifier)), regions)

    if anchors is not None:
        lines = [str(anchors.get(index, 0)) for index in range(length)]
        (directory / "anchor.value").write_text("\n".join(lines) + "\n")
    for tag, flags in (tags or {}).items():
        (directory / (tag + ".tag")).write_text("\n".join("1" if flag else "0" for flag in flags) + "\n")

    properties: dict[str, Any] = {"name": name, "fps": 30, "format": "default",
                                  "channels.color": "color/%08d.jpg"}
    properties.update(metadata or {})
    write_properties(str(directory / "sequence"), properties)


def _write_dataset(root: Path, kind: str) -> None:
    """Writes two sequences of the kind a stack needs.

    ``single``    one target as rectangles, with forward and backward anchors;
    ``late``      one target that is not in view in the first frames and for a few frames
                  later on, annotated with ``nan`` lines;
    ``longterm``  one target that leaves the view, annotated with ``nan`` lines the way
                  the VOT long-term datasets are, including a partly non-finite line;
    ``multi``     three targets as masks, one of which leaves the view for the last
                  twelve frames, an ``_ignore`` area that starts at the ninth frame, and the
                  ``evaluation`` tag on the last third of the frames;
    ``points``    two targets as points;
    ``referral``  one target as masks with two text prompts.
    """
    root.mkdir(parents=True)
    names = []
    for name, length in (("first", 60), ("second", 48)):
        names.append(name)
        last_third = [index >= length - length // 3 for index in range(length)]
        if kind == "single":
            regions: list[Region] = [Rectangle(10 + index / 2, 12, 14, 10) for index in range(length)]
            anchors = {0: 1, 10: 1, length - 1: -1, length - 11: -1}
            _write_sequence(root, name, length, {"object": regions}, anchors=anchors)
        elif kind == "late":
            # The target appears at the seventh frame and is out of view for frames 21 to 23,
            # as in the Anti-UAV benchmarks.
            lines = ["{:.2f},12.00,14.00,10.00".format(10 + index / 2) for index in range(length)]
            for index in list(range(6)) + [21, 22, 23]:
                lines[index] = "nan,nan,nan,nan"
            _write_sequence(root, name, length, {}, raw_groundtruth=lines)
        elif kind == "longterm":
            lines = ["{:.2f},12.00,14.00,10.00".format(10 + index / 2) for index in range(length)]
            for index in range(14, 20):
                lines[index] = "nan,nan,nan,nan"
            lines[20] = "736.65,nan,nan,nan"
            _write_sequence(root, name, length, {}, raw_groundtruth=lines)
        elif kind == "multi":
            steady: list[Region] = [_block(4 + index // 2, 4) for index in range(length)]
            rising: list[Region] = [_block(30, 6 + index // 4) for index in range(length)]
            # Absence is annotated as an empty mask, the way the VOTS datasets do it.
            leaving: list[Region] = [_block(40 - index // 2, 30) if index < length - 12 else _EMPTY
                                     for index in range(length)]
            # The ignore area is an object of its own that starts after the first frame; it
            # must not be handed to the tracker.
            ignored: list[Region] = [Special(SpecialCode.UNKNOWN) if index < 8 else _block(50, 2, 6, 6)
                                     for index in range(length)]
            _write_sequence(root, name, length, {"1": steady, "2": rising, "3": leaving, "_ignore": ignored},
                            tags={"evaluation": last_third})
        elif kind == "points":
            one: list[Region] = [Point(10 + index, 12) for index in range(length)]
            two: list[Region] = [Point(40, 8 + index) for index in range(length)]
            _write_sequence(root, name, length, {"1": one, "2": two})
        elif kind == "referral":
            masks: list[Region] = [_block(6 + index // 2, 8) for index in range(length)]
            _write_sequence(root, name, length, {"object": masks},
                            metadata={"prompts": "the bright block;the block that moves right"})
        else:
            raise ValueError(kind)
    (root / "list.txt").write_text("\n".join(names) + "\n")


def _dataset_kind(stack: Stack) -> str:
    """The kind of synthetic dataset the experiments and analyses of a stack call for."""
    from vot.analysis.longterm import PrecisionRecallCurves, PrecisionRecall, PrecisionRecallCurve, FScoreCurve
    from vot.analysis.point import AveragePointAccuracy, PointAccuracy
    from vot.experiment.multirun import UnsupervisedExperiment
    from vot.experiment.referral import ReferralExperiment

    kinds = set()
    for experiment in stack:
        analyses = list(experiment.analyses)
        if isinstance(experiment, ReferralExperiment):
            kinds.add("referral")
        elif any(isinstance(analysis, (AveragePointAccuracy, PointAccuracy)) for analysis in analyses):
            kinds.add("points")
        elif isinstance(experiment, UnsupervisedExperiment) and experiment._multiobject:
            kinds.add("multi")
        elif any(isinstance(analysis, (PrecisionRecall, PrecisionRecallCurves, PrecisionRecallCurve, FScoreCurve))
                 for analysis in analyses):
            kinds.add("longterm")
    for kind in ("referral", "points", "multi", "longterm"):
        if kind in kinds:
            return kind
    return "single"


def _numbers(value: Any) -> list[float]:
    """Every number in a result row, however nested."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [float(value)]
    if isinstance(value, np.ndarray):
        return [float(item) for item in value.ravel()]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    return []


class _Collector(logging.Handler):
    """Keeps the messages about failed analysis tasks."""

    def __init__(self, messages: list[str]) -> None:
        super().__init__()
        self._messages = messages

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith("Failed task"):
            self._messages.append(message)


class _StackRun(object):
    """A stack run on a synthetic dataset: the workspace, tracker and analysis results."""

    def __init__(self, directory: Path, stack: str | dict[str, Any], tracker: Tracker, kind: str | None = None) -> None:
        """Runs the experiments and the analyses.

        :param stack: Name of an integrated stack, or the definition of a stack to store
            in the workspace.
        :param kind: The kind of dataset to write; by default the one the stack calls for.
        """
        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor, process_stack_analyses
        from vot.analysis.processor import DebugExecutor
        from vot.experiment import run_experiment

        if isinstance(stack, str):
            stack_name, stack_file = stack, resolve_stack(stack)
            assert stack_file is not None
        else:
            stack_name, stack_file = "./stack.yaml", str(directory / "stack.yaml")
            with open(stack_file, "w") as handle:
                yaml.safe_dump(stack, handle, sort_keys=False)
        with open(directory / "config.yaml", "w") as handle:
            yaml.safe_dump({"stack": stack_name, "registry": []}, handle)
        with open(stack_file, "r") as handle:
            self.kind = kind or _dataset_kind(Stack(stack_name, NoWorkspace(), **yaml.load(handle, Loader=yaml.BaseLoader)))
        _write_dataset(directory / "sequences", self.kind)

        self.workspace = Workspace.load(str(directory))
        self.tracker = tracker
        for experiment in self.workspace.stack:
            run_experiment(experiment, tracker, experiment.select(list(self.workspace.dataset)))

        # Analysis errors are only logged; collect them.
        self.errors: list[str] = []
        collector = _Collector(self.errors)
        logger = logging.getLogger("vot")
        handlers, level = logger.handlers, logger.level
        logger.handlers, logger.level = [collector], logging.INFO
        executor = DebugExecutor(strict=False)
        try:
            with AnalysisProcessor(executor, LRUCache(1000)):
                self.results = process_stack_analyses(self.workspace, [tracker])
        finally:
            executor.shutdown()
            logger.handlers, logger.level = handlers, level

    def experiment(self, identifier: str) -> Any:
        return self.workspace.stack.experiments[identifier]

    def rows(self, identifier: str) -> dict[str, Any]:
        """Result row of the tracker per analysis of an experiment, by the analysis name
        (or its class name if it has none)."""
        assert self.results is not None
        found = {}
        for analysis, grid in self.results[self.experiment(identifier)].items():
            assert grid is not None
            found[analysis.name or type(analysis).__name__] = grid[0, 0]
        return found


class _StackTempCase(unittest.TestCase):
    """Base case providing a fresh workspace directory per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vot_stack_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_stack(self, stack: str | dict[str, Any], tracker: Tracker | None = None, kind: str | None = None) -> _StackRun:
        tracker = tracker or _OracleTracker()
        label = stack if isinstance(stack, str) else "custom"
        directory = self.tmp / "{}_{}".format(label.replace("/", "_"), tracker.identifier)
        directory.mkdir()
        return _StackRun(directory, stack, tracker, kind)

    def sequences(self, run: _StackRun, experiment: str) -> list[Any]:
        """The sequences an experiment of the run works on, after its transformers."""
        selected = run.experiment(experiment)
        return selected.transform(selected.select(list(run.workspace.dataset)))


class TestStacksEndToEnd(_StackTempCase):
    """Runs every integrated stack from the first frame to the last analysis."""

    def test_every_stack_runs_and_analyses(self) -> None:
        """Each stack runs all its experiments and all its analyses without an error."""
        for stack_name in list_integrated_stacks():
            with self.subTest(stack=stack_name):
                run = self.run_stack(stack_name)
                self.assertIsNotNone(run.results, "analyses failed: {}".format("; ".join(sorted(set(run.errors)))))
                assert run.results is not None
                for experiment in run.workspace.stack:
                    sequences = experiment.transform(experiment.select(list(run.workspace.dataset)))
                    for sequence in sequences:
                        complete, files, _ = experiment.scan(run.tracker, sequence)
                        self.assertTrue(complete and files, "{}: no results for {}".format(experiment.identifier, sequence.name))
                    expected = [analysis for analysis in experiment.analyses if analysis.compatible(experiment)]
                    self.assertEqual(len(expected), len(list(experiment.analyses)),
                                     "{}: an analysis of the stack does not accept its experiment".format(experiment.identifier))
                    for analysis in expected:
                        self.assertIsNotNone(run.results[experiment].get(analysis),
                                             "{}: no result from {}".format(experiment.identifier, analysis.name))

    def test_longterm_stack_with_published_style_annotations(self) -> None:
        """The long-term stack runs on annotations spelled like the VOT-LT datasets,
        including a partly non-finite line (``736.65,nan,nan,nan``)."""
        run = self.run_stack("vot2022/longterm")
        self.assertIsNotNone(run.results, "; ".join(run.errors))
        rows = run.rows("longterm")
        self.assertEqual(len(rows), 3)
        precision, recall, fscore = rows["average_tpr"]
        for value in (precision, recall, fscore):
            self.assertTrue(math.isfinite(value) and value > 0.9, rows["average_tpr"])
        for name, row in rows.items():
            self.assertTrue(len(_numbers(row)) > 0, name)

        sequence = list(run.workspace.dataset)[0]
        absent = [index for index in range(len(sequence)) if isinstance(sequence.groundtruth(index), Special)]
        self.assertEqual(absent, list(range(14, 21)))

    def test_redetection_experiment_shows_the_moved_target(self) -> None:
        """The re-detection experiment runs for its whole length on the moved target."""
        run = self.run_stack("vot2022/longterm")
        experiment = run.experiment("redetection")
        generated = self.sequences(run, "redetection")
        self.assertEqual(len(generated), 2)
        for sequence in generated:
            self.assertEqual(len(sequence), 200)
            self.assertEqual(sequence.size, (3 * WIDTH, 3 * HEIGHT))
            start, moved = sequence.groundtruth(0), sequence.groundtruth(5)
            assert isinstance(start, Rectangle) and isinstance(moved, Rectangle)
            self.assertTrue(_same_region(start, sequence.groundtruth(4)))
            self.assertTrue(_same_region(moved, sequence.groundtruth(199)))
            self.assertGreater(moved.x, start.x + 3 * WIDTH / 2)
            trajectories = experiment.gather(run.tracker, sequence)
            self.assertEqual([len(trajectory) for trajectory in trajectories], [200])
            # The oracle follows the target to its new place.
            self.assertTrue(_same_region(trajectories[0].region(100), moved))

    def test_multiobject_stack_scores_a_perfect_tracker(self) -> None:
        """A tracker that reproduces the ground truth gets the best VOTS scores."""
        rows = self.run_stack("vots2025/votstval").rows("baseline")
        self.assertEqual(rows["Quality"], (1.0,))
        self.assertEqual(rows["AR"][:2], (1.0, 1.0))
        # Not-reported error, drift-rate error, absence-detection quality.
        self.assertEqual(rows["Auxiliary"], (0.0, 0.0, 1.0))

    def test_multiobject_stack_scores_a_drifting_tracker(self) -> None:
        """Answers away from the target lower the quality and count as drift."""
        rows = self.run_stack("vots2025/votstval", _OracleTracker("drifting", miss_every=2)).rows("baseline")
        self.assertLess(rows["Quality"][0], 0.8)
        self.assertGreater(rows["Quality"][0], 0.2)
        not_reported, drift, _ = rows["Auxiliary"]
        self.assertEqual(not_reported, 0.0)
        self.assertGreater(drift, 0.2)

    def test_multiobject_stack_tracks_targets_only(self) -> None:
        """Every target gets a trajectory in both experiments; the ignored area gets none."""
        run = self.run_stack("vots2025/realtime")
        for identifier in ("baseline", "realtime"):
            experiment = run.experiment(identifier)
            for sequence in self.sequences(run, identifier):
                complete, files, _ = experiment.scan(run.tracker, sequence)
                self.assertTrue(complete)
                self.assertFalse([name for name in files if "_ignore" in name], files)
                for target in ("1", "2", "3"):
                    self.assertTrue([name for name in files if name.startswith("{}_{}_".format(sequence.name, target))])
                trajectories = experiment.gather(run.tracker, sequence, objects=["3"])
                self.assertEqual(len(trajectories), 1)
                self.assertTrue(trajectories[0].region(len(sequence) - 1).is_empty())

    def test_point_stack_scores(self) -> None:
        """Points on the target score 1 at every threshold; points away from it score less."""
        row = self.run_stack("vots2026/point").rows("baseline")
        (accuracy,) = row.values()
        self.assertEqual(accuracy[:6], (1.0,) * 6)
        (missing,) = self.run_stack("vots2026/point", _OracleTracker("drifting", miss_every=2)).rows("baseline").values()
        self.assertGreater(missing[0], 0.3)
        self.assertLess(missing[0], 0.7)

    def test_referral_stack_stores_a_result_per_prompt(self) -> None:
        """The referral experiment runs once per text prompt of a sequence."""
        definition = {"title": "Referral", "experiments": {"baseline": {
            "type": "referral", "analyses": [{"type": "referral_average_accuracy", "name": "accuracy"}]}}}
        for stack in ("vots2026/referral", definition):
            run = self.run_stack(stack, _OracleTracker("oracle" if isinstance(stack, str) else "scored"))
            self.assertIsNotNone(run.results, "; ".join(run.errors))
            experiment = run.experiment("baseline")
            for sequence in self.sequences(run, "baseline"):
                trajectories = experiment.gather(run.tracker, sequence)
                self.assertEqual([len(trajectory) for trajectory in trajectories], [len(sequence)] * 2)
        self.assertEqual(run.rows("baseline")["accuracy"], (1.0,))

    def test_segmentation_stack_scores_a_perfect_tracker(self) -> None:
        """Masks that reproduce the ground truth score 1 on the DAVIS stack."""
        rows = self.run_stack("davis2017val").rows("baseline")
        self.assertEqual(rows, {"J & F": (1.0,), "J": (1.0,), "F": (1.0,)})

    def test_reset_based_stack_counts_failures(self) -> None:
        """A tracker that loses the target every tenth frame is reset where it should be.

        After a reset the experiment skips five frames, so a sequence of 60 frames holds
        four failures (frames 10, 25, 40, 55) and one of 48 frames three.
        """
        definition = {"title": "Reset based", "experiments": {"baseline": {
            "type": "supervised", "repetitions": 3, "skip_initialize": 5, "analyses": [
                {"type": "supervised_average_ar", "name": "ar", "burnin": 2},
                {"type": "supervised_eao_curve", "name": "curve"},
                {"type": "supervised_eao_score", "name": "eao", "low": 5, "high": 20}]}}}
        run = self.run_stack(definition, _OracleTracker("losing", miss_every=10))
        self.assertIsNotNone(run.results, "; ".join(run.errors))
        experiment = run.experiment("baseline")
        failures = {sequence.name: experiment.gather(run.tracker, sequence)[0].failures()
                    for sequence in self.sequences(run, "baseline")}
        self.assertEqual(failures, {"first": [10, 25, 40, 55], "second": [10, 25, 40]})

        accuracy, robustness, failed, crashed = run.rows("baseline")["ar"][:4]
        self.assertEqual(accuracy, 1.0)
        self.assertAlmostEqual(failed, (60 * 4 + 48 * 3) / 108)
        self.assertEqual(crashed, 0.0)
        self.assertEqual(robustness, failed)
        (score,) = run.rows("baseline")["eao"]
        self.assertTrue(0.0 < score < 1.0, score)

    def test_reset_based_stack_starts_where_the_target_appears(self) -> None:
        """The tracker is started, and restarted, on the first frame with a target.

        The target appears at frame 6 and the tracker loses it every tenth frame: the first
        failure is at frame 16, and the restart five frames later would land on frames
        without a target (21 to 23), so it moves on to frame 24.
        """
        definition = {"title": "Reset based", "experiments": {"baseline": {
            "type": "supervised", "repetitions": 1, "skip_initialize": 5, "analyses": [
                {"type": "supervised_average_ar", "name": "ar", "burnin": 2}]}}}
        run = self.run_stack(definition, _OracleTracker("losing", miss_every=10), kind="late")
        self.assertIsNotNone(run.results, "; ".join(run.errors))
        experiment = run.experiment("baseline")
        for sequence in self.sequences(run, "baseline"):
            (trajectory,) = experiment.gather(run.tracker, sequence)
            codes = [region.code if isinstance(region, Special) else None for region in trajectory.regions()]
            self.assertEqual(codes[:6], [SpecialCode.UNKNOWN] * 6)
            self.assertEqual(codes[6], SpecialCode.INITIALIZATION)
            self.assertEqual(codes[16], SpecialCode.FAILURE)
            self.assertEqual(codes[17:24], [SpecialCode.UNKNOWN] * 7)
            self.assertEqual(codes[24], SpecialCode.INITIALIZATION)
            self.assertEqual(trajectory.failures()[:2], [16, 34])
        self.assertEqual(run.rows("baseline")["ar"][0], 1.0)

    def test_anchor_based_stack_scores_a_perfect_tracker(self) -> None:
        """Every anchor run of a perfect tracker lasts to the end of the sequence."""
        definition = {"title": "Anchor based", "experiments": {
            "baseline": {"type": "multistart", "analyses": [
                {"type": "multistart_average_ar", "name": "ar"},
                {"type": "multistart_eao_score", "name": "eao", "low": 5, "high": 20}]},
            "realtime": {"type": "multistart", "realtime": {"grace": 3}, "analyses": [
                {"type": "multistart_eao_score", "name": "eao", "low": 5, "high": 20}]}}}
        run = self.run_stack(definition)
        self.assertIsNotNone(run.results, "; ".join(run.errors))
        experiment = run.experiment("baseline")
        for sequence in self.sequences(run, "baseline"):
            complete, files, _ = experiment.scan(run.tracker, sequence)
            self.assertTrue(complete)
            self.assertEqual(len(experiment.gather(run.tracker, sequence)), 4)
        self.assertEqual(run.rows("baseline")["ar"][1], 1.0)
        self.assertEqual(run.rows("baseline")["eao"], (1.0,))
        self.assertEqual(run.rows("realtime")["eao"], (1.0,))


class TestAnalysisErrors(_StackTempCase):
    """What happens to a stack run when one of its analyses fails."""

    def test_failing_analysis_ends_the_run(self) -> None:
        """An analysis error is reported and does not leave the run hanging."""
        import threading
        from unittest import mock

        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor, process_stack_analyses
        from vot.analysis.longterm import PrecisionRecallCurves
        from vot.analysis.processor import DebugExecutor

        run = self.run_stack("vot2022/longterm")
        outcome: list[Any] = []

        def analyse() -> None:
            executor = DebugExecutor()
            try:
                with AnalysisProcessor(executor, LRUCache(1000)):
                    outcome.append(process_stack_analyses(run.workspace, [run.tracker]))
            finally:
                executor.shutdown()

        with mock.patch.object(PrecisionRecallCurves, "subcompute", side_effect=RuntimeError("broken on purpose")):
            thread = threading.Thread(target=analyse, daemon=True)
            thread.start()
            thread.join(30)
        self.assertFalse(thread.is_alive(), "the analysis run did not end")
        self.assertEqual(outcome, [None])


class TestStackDatasets(unittest.TestCase):
    """Checks what a stack says about its dataset."""

    def test_every_stack_dataset_can_be_resolved(self) -> None:
        """The dataset of a stack is a link or the name of a registered downloader."""
        downloaders = Registry("downloader")
        for stack_name in list_integrated_stacks():
            stack_file = resolve_stack(stack_name)
            assert stack_file is not None
            with open(stack_file, "r") as handle:
                dataset = yaml.load(handle, Loader=yaml.BaseLoader).get("dataset")
            if dataset is None or urlsplit(dataset).scheme in ("http", "https"):
                continue
            with self.subTest(stack=stack_name):
                self.assertIn(dataset, downloaders)
