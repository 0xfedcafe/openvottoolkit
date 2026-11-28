"""Unit tests for the experiment module: the multi-object helper, the sequence
transformers, the :class:`UnsupervisedExperiment` run loop and the referral experiment."""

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
