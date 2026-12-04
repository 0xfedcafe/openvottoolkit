"""Unit tests for the experiment module: the multi-object helper, the sequence
transformers, the run loops of the :class:`UnsupervisedExperiment` and the
:class:`SupervisedExperiment`, and the referral experiment."""

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import cast

import numpy as np


class TestMultiObjectHelper(unittest.TestCase):
    """Tests for :class:`vot.experiment.helpers.MultiObjectHelper`."""

    class _FakeSequence:
        """Minimal sequence exposing only what ``MultiObjectHelper`` reads."""

        name = "fake"

        def __init__(self, trajectories: dict) -> None:
            self._trajectories = trajectories

        def objects(self, index=None):
            return list(self._trajectories.keys())

        def object(self, oid, index=None):
            return self._trajectories.get(oid)

    def _make_helper(self):
        from vot.dataset import Sequence
        from vot.experiment.helpers import MultiObjectHelper
        from vot.region import Rectangle, Special, SpecialCode

        hidden = Special(SpecialCode.UNKNOWN)
        box = Rectangle(0, 0, 4, 4)
        # "a" visible from frame 0, "b" appears at frame 2.
        sequence = self._FakeSequence({
            "a": [box, box, box, box],
            "b": [hidden, hidden, box, box],
        })
        return MultiObjectHelper(cast(Sequence, sequence))

    def test_new_reports_first_visible_frame(self):
        helper = self._make_helper()
        self.assertEqual(helper.new(0), ["a"])
        self.assertEqual(helper.new(1), [])
        self.assertEqual(helper.new(2), ["b"])

    def test_objects_active_at_frame(self):
        helper = self._make_helper()
        self.assertEqual(helper.objects(0), ["a"])
        self.assertEqual(helper.objects(2), ["a", "b"])

    def test_all_objects(self):
        self.assertEqual(self._make_helper().all(), ["a", "b"])

    def test_never_visible_object_raises(self):
        from vot.dataset import Sequence
        from vot.experiment.helpers import MultiObjectHelper
        from vot.region import RegionException, Special, SpecialCode

        sequence = self._FakeSequence({"a": [Special(SpecialCode.UNKNOWN)] * 3})
        with self.assertRaises(RegionException):
            MultiObjectHelper(cast(Sequence, sequence))


class _ExperimentTempCase(unittest.TestCase):
    """Base case providing a fresh temporary storage directory per test."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="vot_experiment_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class TestTransformers(_ExperimentTempCase):
    """Tests for the experiment transformers."""

    def _make_rgb_multichannel(self, length: int = 4, size=(64, 48)):
        """Builds an on-disk two-channel (color, ir) sequence with distinct RGB content
        per channel, so a transformer that confuses channels is detectable."""
        import cv2

        from vot.dataset import load_sequence
        from vot.utilities import write_properties

        width, height = size
        out = self.tmp / "multi"
        # OpenCV writes BGR; red is (0, 0, 200) and blue is (200, 0, 0) in BGR.
        for channel, bgr in (("color", (0, 0, 200)), ("ir", (200, 0, 0))):
            cdir = out / channel
            cdir.mkdir(parents=True, exist_ok=True)
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:] = bgr
            for i in range(1, length + 1):
                cv2.imwrite(str(cdir / "{:08d}.jpg".format(i)), frame)

        (out / "groundtruth.txt").write_text("\n".join("10,10,8,8" for _ in range(length)) + "\n")
        write_properties(str(out / "sequence"), {
            "channels.color": "color/%08d.jpg", "channels.ir": "ir/%08d.jpg",
            "width": width, "height": height, "length": length,
            "fps": 30, "format": "default", "channel.default": "color",
        })
        return load_sequence(str(out))

    def test_redetection_uses_per_channel_images(self):
        """Each generated channel must carry its own image, not the default channel's.

        Regression test: ``Redetection`` previously called ``frame.image()`` without a
        channel argument, so every channel got the default (color) pixels.
        """
        from vot.experiment.transformer import Redetection
        from vot.workspace.storage import LocalStorage

        source = self._make_rgb_multichannel()
        cache = LocalStorage(str(self.tmp / "cache"))

        result = Redetection(cache=cache)(source)[0]
        frame = result.frame(0)
        color = frame.image("color")
        ir = frame.image("ir")

        assert color is not None and ir is not None
        # Distinct channels => distinct pixels. The bug made these identical.
        self.assertFalse(np.array_equal(color, ir))
        self.assertGreater(int(color[..., 0].mean()), int(ir[..., 0].mean()))  # red vs blue

    def test_redetection_lasts_for_its_length_and_moves_the_target(self):
        """The generated sequence shows the original view for ``initialization`` frames and
        the moved target for the rest of ``length`` (regression: it used to end after
        ``initialization`` frames)."""
        from vot.experiment.transformer import Redetection
        from vot.region.shapes import Rectangle
        from vot.workspace.storage import LocalStorage

        source = self._make_rgb_multichannel()
        cache = LocalStorage(str(self.tmp / "cache"))
        transformer = Redetection(cache=cache, length=30, initialization=4, scaling=2)

        result = transformer(source)[0]
        self.assertEqual(len(result), 30)
        self.assertEqual(result.size, (2 * source.size[0], 2 * source.size[1]))

        start, moved = result.groundtruth(0), result.groundtruth(4)
        assert isinstance(start, Rectangle) and isinstance(moved, Rectangle)
        for index in range(4):
            self.assertEqual(str(result.groundtruth(index)), str(start))
        for index in range(4, 30):
            self.assertEqual(str(result.groundtruth(index)), str(moved))
        self.assertGreater(moved.x, start.x)
        self.assertGreater(moved.y, start.y)
        first, later = result.frame(0).image("color"), result.frame(29).image("color")
        assert first is not None and later is not None
        self.assertFalse(np.array_equal(first, later))

        # A second call reads the stored sequence and gives the same result.
        again = transformer(source)[0]
        self.assertEqual((len(again), again.size), (30, result.size))

    def _make_bright_target(self, groundtruth: tuple[int, int, int, int], size=(64, 48)):
        """Builds an on-disk sequence of dark frames with a bright target in the groundtruth box."""
        import cv2

        from vot.dataset import load_sequence
        from vot.utilities import write_properties

        width, height = size
        left, top, target_width, target_height = groundtruth
        out = self.tmp / "target"
        (out / "color").mkdir(parents=True)

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[top:top + target_height, left:left + target_width] = 255
        cv2.imwrite(str(out / "color" / "00000001.jpg"), frame)

        (out / "groundtruth.txt").write_text(",".join(str(value) for value in groundtruth) + "\n")
        write_properties(str(out / "sequence"), {
            "channels.color": "color/%08d.jpg", "width": width, "height": height, "length": 1,
            "fps": 30, "format": "default", "channel.default": "color",
        })
        return load_sequence(str(out))

    def _bright_box(self, image: np.ndarray) -> tuple[int, int, int, int]:
        """The box of the bright pixels of an image, as left, top, width, height."""
        rows, columns = np.nonzero(image[..., 0] > 128)
        left, top = int(columns.min()), int(rows.min())
        return left, top, int(columns.max()) - left + 1, int(rows.max()) - top + 1

    def test_redetection_groundtruth_lands_on_the_moved_target(self):
        """The groundtruth of the moved frames is where the target was pasted. The second
        box has a centre between pixels, so the cut is rounded."""
        from vot.experiment.transformer import Redetection
        from vot.region.shapes import Rectangle
        from vot.workspace.storage import LocalStorage

        for groundtruth in ((20, 12, 8, 8), (20, 12, 9, 7)):
            with self.subTest(groundtruth=groundtruth):
                shutil.rmtree(self.tmp / "target", ignore_errors=True)
                source = self._make_bright_target(groundtruth)
                cache = LocalStorage(str(self.tmp / "cache-{}x{}".format(*groundtruth[2:])))

                result = Redetection(cache=cache, length=10, initialization=4, scaling=2)(source)[0]

                for index in (0, 9):
                    region, image = result.groundtruth(index), result.frame(index).image("color")
                    assert isinstance(region, Rectangle) and image is not None
                    box = (region.x, region.y, region.width, region.height)
                    self.assertEqual(box, self._bright_box(image), "frame {}".format(index))

    def test_redetection_generates_again_for_a_new_version(self):
        """Sequences stored by an earlier version of the transformer are not used."""
        from unittest import mock

        from vot.experiment.transformer import Redetection
        from vot.workspace.storage import LocalStorage

        source = self._make_rgb_multichannel()
        cache = LocalStorage(str(self.tmp / "cache"))
        stored = self.tmp / "cache" / "vot.experiment.transformer.Redetection"

        Redetection(cache=cache)(source)
        Redetection(cache=cache)(source)
        self.assertEqual(len(list(stored.iterdir())), 1)

        with mock.patch.object(Redetection, "GENERATION", Redetection.GENERATION + 1):
            Redetection(cache=cache)(source)
        self.assertEqual(len(list(stored.iterdir())), 2)

    def test_single_object_splits_multi_object_sequence(self):
        from vot.experiment.transformer import SingleObject
        from vot.dataset.dummy import generate_dummy

        sequence = generate_dummy(length=4, objects=3)
        result = SingleObject(cache=None)(sequence)
        self.assertEqual(len(result), 3)

    def test_single_object_passthrough_for_single_object(self):
        from vot.experiment.transformer import SingleObject
        from vot.dataset.dummy import generate_dummy

        sequence = generate_dummy(length=4, objects=1)
        result = SingleObject(cache=None)(sequence)
        self.assertEqual(len(result), 1)
        self.assertIs(result[0], sequence)

    def test_downsample_keeps_every_factor_th_frame(self):
        from vot.experiment.transformer import Downsample
        from vot.dataset.dummy import generate_dummy

        sequence = generate_dummy(length=6, objects=1)
        result = Downsample(cache=None, factor=2)(sequence)[0]
        self.assertEqual(len(result), 3)  # frames 0, 2, 4


class _StubRuntime:
    """In-process tracker runtime that echoes deterministic per-frame results.

    Each frame gets a distinct region and a ``confidence`` property so tests can check
    that per-frame properties survive the experiment's run loop.
    """

    multiobject = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def restart(self) -> None:
        pass

    def run(self, frames, queries):
        from vot.tracker import RunResult, ObjectStatus
        from vot.region import Rectangle

        count = len(frames)
        statuses = [
            ObjectStatus(Rectangle(f, f, 5, 5), {"confidence": 0.5 + 0.1 * f})
            for f in range(count)
        ]
        times = [float(f) + 1.0 for f in range(count)]
        return RunResult([statuses], times)


class _StubTracker:
    """Minimal tracker exposing what the experiment and storage layers touch."""

    identifier = "stub"
    reference = "stub"
    storage = None

    def runtime(self, log: bool = False):
        return _StubRuntime()


class TestUnsupervisedExperiment(_ExperimentTempCase):
    """Tests for :class:`vot.experiment.multirun.UnsupervisedExperiment`."""

    def _make_experiment(self, **kwargs):
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.workspace.storage import LocalStorage

        storage = LocalStorage(str(self.tmp / "workspace"))
        return UnsupervisedExperiment("unsupervised", storage, **kwargs)

    def _stored_runs(self, experiment, tracker, sequence) -> int:
        from vot.tracker import Trajectory

        results = experiment.results(tracker, sequence)
        return sum(1 for i in range(1, 50)
                   if Trajectory.exists(results, "{}_{:03d}".format(sequence.name, i)))

    def test_preserves_per_frame_properties(self):
        """The run loop must keep tracker-reported properties (confidence) and only
        overwrite ``time`` with the accumulated total."""
        from vot.dataset.dummy import generate_dummy
        from vot.tracker import Tracker, Trajectory

        sequence = generate_dummy(length=4, objects=1)
        tracker = cast(Tracker, _StubTracker())
        experiment = self._make_experiment(repetitions=1)

        experiment.execute(tracker, sequence)

        results = experiment.results(tracker, sequence)
        trajectory = Trajectory.read(results, "{}_001".format(sequence.name))

        properties = trajectory.properties(1)
        self.assertIn("confidence", properties)
        self.assertIn("time", properties)
        self.assertAlmostEqual(properties["confidence"], 0.6, places=6)
        self.assertAlmostEqual(properties["time"], 2.0, places=6)  # accumulated times[1]

    def test_early_stop_stops_after_deterministic_runs(self):
        """A deterministic tracker is stored with three identical runs, then stopped."""
        from vot.dataset.dummy import generate_dummy

        from vot.tracker import Tracker

        sequence = generate_dummy(length=4, objects=1)
        tracker = cast(Tracker, _StubTracker())
        experiment = self._make_experiment(repetitions=5, early_stop=True)

        experiment.execute(tracker, sequence)

        self.assertEqual(self._stored_runs(experiment, tracker, sequence), 3)

    def test_early_stop_disabled_stores_all_repetitions(self):
        from vot.dataset.dummy import generate_dummy
        from vot.tracker import Tracker

        sequence = generate_dummy(length=4, objects=1)
        tracker = cast(Tracker, _StubTracker())
        experiment = self._make_experiment(repetitions=5, early_stop=False)

        experiment.execute(tracker, sequence)

        self.assertEqual(self._stored_runs(experiment, tracker, sequence), 5)

    def _crashing(self, crash_at: int):
        """A tracker whose online runtime answers every frame with a box and raises a
        tracker error on the call for frame ``crash_at``; also returns the list that
        records its restarts."""
        from vot.region import Rectangle
        from vot.tracker import ObjectStatus, OnlineTrackerRuntime, Tracker, TrackerException

        restarts: list[int] = []

        class Runtime(OnlineTrackerRuntime):

            def __init__(self, tracker) -> None:
                super().__init__(tracker)
                self._frame = 0

            def stop(self) -> None:
                pass

            def restart(self) -> None:
                restarts.append(self._frame)

            def _answer(self):
                if self._frame == crash_at:
                    raise TrackerException("tracker process died", tracker=self.tracker)
                status = ObjectStatus(Rectangle(self._frame, 0, 5, 5), {"confidence": 0.9})
                self._frame += 1
                return status, 0.5

            def initialize(self, frame, new=None):
                self._frame = 0
                return self._answer()

            def update(self, frame, new=None):
                return self._answer()

        class CrashingTracker:

            identifier = "crashing"
            reference = "crashing"
            storage = None

            def runtime(self, log: bool = False):
                return Runtime(cast(Tracker, self))

        return cast(Tracker, CrashingTracker()), restarts

    def _codes(self, experiment, tracker, sequence) -> list:
        """The stored trajectory as special codes, with ``None`` for an ordinary region."""
        from vot.region import Special
        from vot.tracker import Trajectory

        trajectory = Trajectory.read(experiment.results(tracker, sequence), "{}_001".format(sequence.name))
        return [region.code if isinstance(region, Special) else None for region in trajectory]

    def test_crash_keeps_answered_frames_and_marks_the_crash(self):
        """A tracker error ends the run but not the result: the frames before it are
        stored, its frame is a crash and the rest has no output."""
        from vot.dataset.dummy import generate_dummy
        from vot.region import SpecialCode
        from vot.tracker import Trajectory

        sequence = generate_dummy(length=6, objects=1)
        tracker, restarts = self._crashing(crash_at=3)
        experiment = self._make_experiment(repetitions=1)

        experiment.execute(tracker, sequence)

        self.assertEqual(self._codes(experiment, tracker, sequence), [
            SpecialCode.INITIALIZATION, None, None, SpecialCode.CRASH, SpecialCode.UNKNOWN, SpecialCode.UNKNOWN])
        # The runtime is restarted so that it can serve the next run.
        self.assertEqual(restarts, [3])

        trajectory = Trajectory.read(experiment.results(tracker, sequence), "{}_001".format(sequence.name))
        self.assertAlmostEqual(trajectory.properties(2)["confidence"], 0.9, places=6)
        self.assertAlmostEqual(trajectory.properties(2)["time"], 0.5, places=6)
        self.assertEqual(trajectory.properties(3)["time"], 0)
        self.assertEqual(trajectory.crashes(), [3])

    def test_crash_on_the_first_frame_is_recorded(self):
        from vot.dataset.dummy import generate_dummy
        from vot.region import SpecialCode

        sequence = generate_dummy(length=4, objects=1)
        tracker, _ = self._crashing(crash_at=0)
        experiment = self._make_experiment(repetitions=1)

        experiment.execute(tracker, sequence)

        self.assertEqual(self._codes(experiment, tracker, sequence),
                         [SpecialCode.CRASH] + [SpecialCode.UNKNOWN] * 3)

    def test_a_stored_crash_is_listed_after_every_evaluation(self):
        """A crash is a result, so a later evaluation skips the sequence; the sequence is
        listed so that it can be run again."""
        from vot import get_logger
        from vot.dataset.dummy import generate_dummy
        from vot.experiment import run_experiment

        sequence = generate_dummy(length=6, objects=1)
        tracker, _ = self._crashing(crash_at=3)
        experiment = self._make_experiment(repetitions=1)

        for _ in range(2):
            with self.assertLogs(get_logger(), "WARNING") as logs:
                run_experiment(experiment, tracker, [sequence])
            self.assertIn("hold crashes on 1 sequences", logs.output[-1])
            self.assertIn("--sequences " + sequence.name, logs.output[-1])

    def test_the_crash_warning_names_the_sequence_of_the_dataset(self):
        """A single-object experiment runs a sequence of two targets as two sequences;
        the command in the warning names the one that ``--sequences`` selects."""
        from vot import get_logger
        from vot.dataset.dummy import generate_dummy
        from vot.experiment import run_experiment

        sequence = generate_dummy(length=6, objects=2)
        tracker, _ = self._crashing(crash_at=3)
        experiment = self._make_experiment(repetitions=1)
        self.assertEqual(len(experiment.transform(sequence)), 2)

        with self.assertLogs(get_logger(), "WARNING") as logs:
            run_experiment(experiment, tracker, [sequence])

        self.assertIn("hold crashes on 1 sequences", logs.output[-1])
        self.assertIn("--sequences %s runs" % sequence.name, logs.output[-1])

    def test_results_cut_short_are_listed_and_a_forced_evaluation_mends_them(self):
        """A result file that an interrupted run left incomplete does not stop the
        evaluation: its sequence is listed, and running it again with ``force`` mends it."""
        from vot import get_logger
        from vot.dataset.dummy import generate_dummy
        from vot.experiment import run_experiment
        from vot.tracker.results import UnreadableResults

        sequence = generate_dummy(length=6, objects=1)
        tracker, _ = self._crashing(crash_at=len(sequence))
        experiment = self._make_experiment(repetitions=5, early_stop=True)
        run_experiment(experiment, tracker, [sequence])
        self.assertEqual(self._stored_runs(experiment, tracker, sequence), 3)

        stored = list((self.tmp / "workspace").rglob(sequence.name + "_002.bin"))
        self.assertEqual(len(stored), 1)
        stored[0].write_bytes(stored[0].read_bytes()[:20])
        with self.assertRaises(UnreadableResults):
            experiment.gather(tracker, sequence)

        for _ in range(2):
            with self.assertLogs(get_logger(), "WARNING") as logs:
                run_experiment(experiment, tracker, [sequence])
            self.assertIn("cannot be read on 1 sequences", logs.output[-1])
            self.assertIn("--force --sequences %s runs" % sequence.name, logs.output[-1])

        with self.assertNoLogs(get_logger(), "WARNING"):
            run_experiment(experiment, tracker, [sequence], force=True)
        self.assertEqual(len(experiment.gather(tracker, sequence)), 3)

    def test_a_forced_evaluation_leaves_no_run_of_the_earlier_one(self):
        """Five stored runs with a crash, then a mended tracker that stops after three
        identical runs: the fourth and the fifth run of the earlier evaluation are gone."""
        from vot.dataset.dummy import generate_dummy

        sequence = generate_dummy(length=6, objects=1)
        crashing, _ = self._crashing(crash_at=3)
        self._make_experiment(repetitions=5, early_stop=False).execute(crashing, sequence)
        experiment = self._make_experiment(repetitions=5, early_stop=True)
        self.assertEqual(self._stored_runs(experiment, crashing, sequence), 5)
        self.assertTrue(experiment.crashed(crashing, sequence))

        mended, _ = self._crashing(crash_at=len(sequence))
        experiment.execute(mended, sequence, force=True)

        self.assertEqual(self._stored_runs(experiment, mended, sequence), 3)
        self.assertFalse(experiment.crashed(mended, sequence))

    def test_a_sequence_name_is_no_pattern(self):
        """``seq[1]`` names its own files: a forced evaluation replaces its runs and the
        properties of its runs are read."""
        import shutil

        from vot.dataset import load_sequence
        from vot.dataset.dummy import generate_dummy
        from vot.tracker import Trajectory

        dummy = generate_dummy(length=6, objects=1)
        shutil.copytree(dummy.metadata("root"), self.tmp / "seq[1]")
        sequence = load_sequence(str(self.tmp / "seq[1]"))

        crashing, _ = self._crashing(crash_at=3)
        self._make_experiment(repetitions=5, early_stop=False).execute(crashing, sequence)
        experiment = self._make_experiment(repetitions=5, early_stop=True)
        mended, _ = self._crashing(crash_at=len(sequence))
        experiment.execute(mended, sequence, force=True)

        self.assertEqual(self._stored_runs(experiment, mended, sequence), 3)
        self.assertFalse(experiment.crashed(mended, sequence))
        stored = Trajectory.read(experiment.results(mended, sequence), "seq[1]_001")
        self.assertAlmostEqual(stored.properties(1)["confidence"], 0.9)

    def test_a_forced_evaluation_replaces_identical_stored_runs(self):
        """Three identical stored runs stop an evaluation early, but not one with
        ``force``: the crashed runs that the warning asks to run again are replaced."""
        from vot.dataset.dummy import generate_dummy
        from vot.region import SpecialCode

        sequence = generate_dummy(length=6, objects=1)
        crashing, _ = self._crashing(crash_at=3)
        experiment = self._make_experiment(repetitions=5, early_stop=True)
        experiment.execute(crashing, sequence)
        self.assertEqual(self._stored_runs(experiment, crashing, sequence), 3)

        # The same tracker, mended: it no longer crashes on this sequence.
        mended, _ = self._crashing(crash_at=len(sequence))
        experiment.execute(mended, sequence, force=True)

        self.assertNotIn(SpecialCode.CRASH, self._codes(experiment, mended, sequence))

    def test_a_single_object_experiment_does_not_track_the_ignore_mask(self):
        """The ``_ignore`` object of a sequence is no target of its own: the sequence is
        not split for it, and the mask stays readable for the analyses."""
        from vot.dataset import load_sequence
        from vot.dataset.dummy import generate_dummy

        folder = self.tmp / "ignored"
        shutil.copytree(str(generate_dummy(length=4, objects=2).metadata("root")), folder)
        (folder / "groundtruth_001.txt").rename(folder / "groundtruth__ignore.txt")
        sequence = load_sequence(str(folder))
        self.assertEqual(sorted(sequence.objects()), ["000", "_ignore"])

        transformed = self._make_experiment().transform(sequence)

        self.assertEqual([part.objects() for part in transformed], [["000"]])
        self.assertIsNotNone(transformed[0].object("_ignore", 0))

    def test_every_target_of_a_single_object_experiment_reads_the_ignore_mask(self):
        from vot.dataset import load_sequence
        from vot.dataset.dummy import generate_dummy

        folder = self.tmp / "ignored_two"
        shutil.copytree(str(generate_dummy(length=4, objects=3).metadata("root")), folder)
        (folder / "groundtruth_002.txt").rename(folder / "groundtruth__ignore.txt")
        sequence = load_sequence(str(folder))

        transformed = self._make_experiment().transform(sequence)

        self.assertEqual([part.objects() for part in transformed], [["000"], ["001"]])
        for part in transformed:
            self.assertEqual(part.object("_ignore"), sequence.object("_ignore"))
        # The other target stays hidden.
        self.assertIsNone(transformed[0].object("001"))

    def _late_sequence(self):
        """Four frames with two objects, the second of which appears on frame 2."""
        from vot.dataset import load_sequence
        from vot.dataset.dummy import generate_dummy

        folder = self.tmp / "late"
        shutil.copytree(str(generate_dummy(length=4, objects=2).metadata("root")), folder)
        lines = (folder / "groundtruth_001.txt").read_text().splitlines()
        (folder / "groundtruth_001.txt").write_text("\n".join(["0", "0"] + lines[2:]) + "\n")
        return load_sequence(str(folder))

    def test_a_late_object_of_a_multi_object_run_is_initialized_where_it_appears(self):
        """The initialization marker of an object that appears on frame 2 is on frame 2,
        and the frames before it have no output, as in a single-object run."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker import ObjectStatus, RunResult, Tracker, Trajectory

        sequence = self._late_sequence()

        class Runtime(_StubRuntime):
            multiobject = True

            def run(self, frames, queries):
                # A box in every frame for every object, also before its query.
                statuses = [[ObjectStatus(Rectangle(frame, 0, 5, 5), {}) for frame in range(len(frames))]
                            for _ in queries]
                return RunResult(statuses, [0.5] * len(frames))

        class MultiObjectTracker(_StubTracker):
            def runtime(self, log: bool = False):
                return Runtime()

        tracker = cast(Tracker, MultiObjectTracker())
        experiment = self._make_experiment(repetitions=1, multiobject=True)
        experiment.execute(tracker, sequence)

        results = experiment.results(tracker, sequence)
        codes = {}
        for oid in ("000", "001"):
            trajectory = Trajectory.read(results, "{}_{}_001".format(sequence.name, oid))
            codes[oid] = [region.code if isinstance(region, Special) else None for region in trajectory]
        self.assertEqual(codes["000"], [SpecialCode.INITIALIZATION, None, None, None])
        self.assertEqual(codes["001"], [SpecialCode.UNKNOWN, SpecialCode.UNKNOWN, SpecialCode.INITIALIZATION, None])

    def test_a_realtime_run_takes_a_late_object_only_when_told_to(self):
        """A realtime run of a multi-object tracker stops before its first frame when an
        object appears later, and stores nothing. With ``late_objects`` it runs."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker import ObjectStatus, OnlineTrackerRuntime, Tracker, TrackerException, Trajectory

        sequence = self._late_sequence()
        calls: list[int] = []

        class Runtime(OnlineTrackerRuntime):
            """Answers every object it was given so far with a box."""

            multiobject = True

            def stop(self) -> None:
                pass

            def restart(self) -> None:
                pass

            def _answer(self, objects: int):
                calls.append(objects)
                return [ObjectStatus(Rectangle(0, 0, 5, 5), {}) for _ in range(objects)], 0.01

            def initialize(self, frame, new=None):
                return self._answer(len(new))

            def update(self, frame, new=None):
                return self._answer(calls[-1] + len(new or []))

        class MultiObjectTracker(_StubTracker):
            def runtime(self, log: bool = False):
                return Runtime(cast(Tracker, self))

        tracker = cast(Tracker, MultiObjectTracker())

        strict = self._make_experiment(repetitions=1, multiobject=True, realtime={"grace": 3})
        with self.assertRaisesRegex(TrackerException, "late_objects"):
            strict.execute(tracker, sequence)
        self.assertEqual(calls, [])
        first = "{}_000_001".format(sequence.name)
        self.assertFalse(Trajectory.exists(strict.results(tracker, sequence), first))

        lenient = self._make_experiment(repetitions=1, multiobject=True,
                                        realtime={"grace": 3, "late_objects": True})
        lenient.execute(tracker, sequence)

        self.assertEqual(calls, [1, 1, 2, 2])
        late = Trajectory.read(lenient.results(tracker, sequence), "{}_001_001".format(sequence.name))
        codes = [region.code if isinstance(region, Special) else None for region in late]
        self.assertEqual(codes, [SpecialCode.UNKNOWN, SpecialCode.UNKNOWN, SpecialCode.INITIALIZATION, None])

    def test_crash_is_raised_when_recovery_is_disabled(self):
        from vot.dataset.dummy import generate_dummy
        from vot.tracker import TrackerException

        sequence = generate_dummy(length=6, objects=1)
        tracker, restarts = self._crashing(crash_at=3)
        experiment = self._make_experiment(repetitions=1, recover=False)

        with self.assertRaises(TrackerException) as context:
            experiment.execute(tracker, sequence)

        # The error still carries what the tracker produced before it.
        assert context.exception.partial is not None
        self.assertEqual(len(context.exception.partial.times), 3)
        self.assertEqual(self._stored_runs(experiment, tracker, sequence), 0)
        self.assertEqual(restarts, [])


class TestSupervisedExperiment(_ExperimentTempCase):
    """What a supervised run stores when the tracker fails or crashes, on twelve frames.

    A stored run is spelled with a letter per frame: ``I`` initialization, ``t`` a
    tracked frame, ``F`` failure, ``C`` crash and ``.`` nothing stored."""

    def setUp(self) -> None:
        import logging

        super().setUp()
        # Every recovered crash is a warning; keep them out of the test output.
        logger = logging.getLogger("vot")
        self.addCleanup(logger.setLevel, logger.level)
        logger.setLevel(logging.CRITICAL)

    def _run(self, sequence=None, crash_initialize=(), crash_update=(), miss=(), **options):
        """Runs one repetition with a tracker that crashes or misses in the given frames
        (``crash_initialize=True`` crashes every initialization).

        :returns: The stored run, the number of restarts of the runtime, and a function
            that tells whether a run was stored (for a run that raised)."""
        from vot.dataset.dummy import generate_dummy
        from vot.experiment.multirun import SupervisedExperiment
        from vot.region import Rectangle, Special
        from vot.tracker import ObjectStatus, OnlineTrackerRuntime, Tracker, TrackerException, Trajectory
        from vot.workspace.storage import LocalStorage

        sequence = sequence or generate_dummy(length=12, objects=1)
        restarts: list[int] = []

        class Runtime(OnlineTrackerRuntime):

            def stop(self) -> None:
                pass

            def restart(self) -> None:
                restarts.append(1)

            def initialize(self, frame, new=None):
                if crash_initialize is True or frame.index in crash_initialize:
                    raise TrackerException("tracker process died", tracker=self.tracker, tracker_log="output")
                return ObjectStatus(self._truth(frame), {}), 0.5

            @staticmethod
            def _truth(frame):
                truth = frame.groundtruth()
                assert truth is not None
                return truth

            def update(self, frame, new=None):
                if frame.index in crash_update:
                    raise TrackerException("tracker process died", tracker=self.tracker, tracker_log="output")
                region = Rectangle(0, 0, 1, 1) if frame.index in miss else self._truth(frame)
                return ObjectStatus(region, {}), 0.5

        class FakeTracker:

            identifier = "fake"
            reference = "fake"
            storage = None

            def runtime(self, log: bool = False):
                return Runtime(cast(Tracker, self))

        tracker = cast(Tracker, FakeTracker())
        # Every run gets a storage of its own, so a test can compare two runs.
        self.runs = getattr(self, "runs", 0) + 1
        storage = LocalStorage(str(self.tmp / "workspace{}".format(self.runs)))
        experiment = SupervisedExperiment("supervised", storage, repetitions=1, **options)
        name = "{}_001".format(sequence.name)
        self.stored = lambda: Trajectory.exists(experiment.results(tracker, sequence), name)
        self.restarts = restarts

        experiment.execute(tracker, sequence)

        letters = {0: ".", 1: "I", 2: "F", 3: "C"}
        trajectory = Trajectory.read(experiment.results(tracker, sequence), name)
        return "".join(letters[int(region.code)] if isinstance(region, Special) else "t" for region in trajectory)

    def test_a_failure_restarts_the_tracker_after_the_skipped_frames(self):
        self.assertEqual(self._run(miss={4}, skip_initialize=3), "ItttF..Itttt")
        self.assertEqual(self.restarts, [])

    def test_a_failure_near_the_end_is_the_last_stored_frame(self):
        self.assertEqual(self._run(miss={10}, skip_initialize=5), "ItttttttttF.")

    def test_frames_with_a_skip_tag_are_not_started_on(self):
        from vot.dataset.dummy import generate_dummy
        from vot.dataset.proxy import ProxySequence

        class Tagged(ProxySequence):
            def tags(self, index=None):
                return ["occlusion"] if index in (5, 6) else []

        tagged = Tagged(generate_dummy(length=12, objects=1))
        self.assertEqual(self._run(tagged, miss={4}, skip_initialize=1, skip_tags=["occlusion"]), "ItttF..Itttt")
        # Without the option the tracker is started on the frame after the failure.
        self.assertEqual(self._run(tagged, miss={4}, skip_initialize=1), "ItttFItttttt")

    def test_a_crash_is_marked_and_the_tracker_restarted(self):
        self.assertEqual(self._run(crash_update={4}, skip_initialize=3), "ItttC..Itttt")
        self.assertEqual(len(self.restarts), 1)

    def test_a_crash_while_initializing_is_marked_on_that_frame(self):
        self.assertEqual(self._run(crash_initialize={0}, skip_initialize=3), "C..Itttttttt")

    def test_a_crash_on_the_last_frame_is_stored(self):
        self.assertEqual(self._run(crash_update={11}, skip_initialize=3), "IttttttttttC")

    def test_without_a_limit_every_start_is_tried(self):
        self.assertEqual(self._run(crash_initialize=True, skip_initialize=2), "C.C.C.C.C.C.")
        self.assertEqual(len(self.restarts), 6)

    def test_a_handled_frame_resets_the_count_of_errors(self):
        # Two crashes with a tracked frame between them never exceed a limit of one.
        self.assertEqual(self._run(crash_update={3, 6}, skip_initialize=1, recover_limit=1), "IttCItCItttt")

    def test_the_limit_of_consecutive_errors_gives_the_run_up(self):
        from vot.tracker import TrackerException

        with self.assertLogs("vot", level="WARNING") as logged, self.assertRaises(TrackerException) as raised:
            self._run(crash_initialize=True, skip_initialize=2, recover_limit=2)

        error = raised.exception
        self.assertEqual(str(error), "Tracker exceeded the recovery limit of 2 consecutive errors: tracker process died")
        self.assertIsInstance(error.__cause__, TrackerException)
        self.assertEqual(error.log, "output")
        self.assertFalse(self.stored())
        # The two errors within the limit are recovered from; the third is not announced as such.
        self.assertEqual(len(self.restarts), 2)
        self.assertEqual(sum("recovering" in message for message in logged.output), 2)

    def test_without_recovery_a_crash_is_raised(self):
        from vot.tracker import TrackerException

        with self.assertRaises(TrackerException) as raised:
            self._run(crash_update={4}, recover=False)

        self.assertEqual(str(raised.exception), "tracker process died")
        self.assertEqual(self.restarts, [])
        self.assertFalse(self.stored())


class TestReferralExperiment(_ExperimentTempCase):
    """Tests for :class:`vot.experiment.referral.ReferralExperiment`."""

    def test_stores_a_run_per_prompt_with_a_runtime_that_is_not_online(self):
        """The experiment runs the tracker over the whole sequence once per prompt, so a
        runtime without online communication, such as a folder tracker, can take part."""
        from unittest.mock import patch

        from vot.dataset.dummy import generate_dummy
        from vot.experiment.referral import ReferralExperiment
        from vot.tracker import Tracker
        from vot.workspace.storage import LocalStorage

        sequence = generate_dummy(length=4, objects=1)
        tracker = cast(Tracker, _StubTracker())
        experiment = ReferralExperiment("referral", LocalStorage(str(self.tmp / "workspace")))
        metadata = {"prompts": "the red car;the car on the left"}

        with patch.object(sequence, "metadata", side_effect=lambda name, default=None: metadata.get(name, default)):
            experiment.execute(tracker, sequence)
            stored = experiment.gather(tracker, sequence)

        self.assertEqual(len(stored), 2)
        self.assertTrue(all(trajectory is not None and len(trajectory) == len(sequence) for trajectory in stored))


if __name__ == "__main__":
    unittest.main()
