"""Unit tests for the tracker module."""

import os
import sys
import unittest
from fractions import Fraction
from typing import Any
from unittest import mock

import numpy as np

from vot.dataset.dummy import generate_dummy
from vot.tracker import (ObjectStatus, Tracker, TrackerException, TrackerRuntime, ObjectQuery,
                         OnlineTrackerRuntime, RealtimeTrackerRuntime, Registry)

class TestStacks(unittest.TestCase):
    """Tests for the stacks module."""

    def test_trax_tracker_test(self) -> None:
        """Test tracker runtime with dummy sequence and dummy tracker."""
        from vot.tracker.dummy import DummyTraxTracker

        tracker = DummyTraxTracker
        sequence = generate_dummy(10)

        with tracker.runtime(log=False) as runtime:
            # The dummy trax tracker is an online runtime.
            assert isinstance(runtime, OnlineTrackerRuntime)
            gt = sequence.groundtruth(0)
            assert gt is not None
            runtime.initialize(sequence.frame(0), [ObjectStatus(gt, {})])
            for i in range(1, len(sequence)):
                runtime.update(sequence.frame(i))

    def test_trax_tracker_gets_an_empty_rectangle_for_an_unknown_region(self) -> None:
        """A referral query has no region. TraX cannot send an unknown one, so the tracker
        gets an empty rectangle, and the prompt in the properties."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.dummy import DummyTraxTracker

        sequence = generate_dummy(3)
        query = ObjectStatus(Special(SpecialCode.UNKNOWN), {"prompt": "the red car"})

        with DummyTraxTracker.runtime(log=False) as runtime:
            assert isinstance(runtime, OnlineTrackerRuntime)
            # The dummy tracker answers with the objects it was initialized with.
            status, _ = runtime.initialize(sequence.frame(0), [query])
            runtime.update(sequence.frame(1))

        assert isinstance(status, list)
        region = status[0].region
        assert isinstance(region, Rectangle)
        self.assertEqual((region.x, region.y, region.width, region.height), (0, 0, 0, 0))

    def test_folder_tracker_test(self) -> None:
        """Test folder tracker with dummy sequence and dummy tracker."""
        from vot.tracker.dummy import DummyFolderTracker

        tracker = DummyFolderTracker
        sequence = generate_dummy(10)

        with tracker.runtime(log=False) as runtime:
            gt = sequence.groundtruth(0)
            assert gt is not None
            queries = [ObjectQuery(gt, {}, 0)]
            runtime.run(sequence, queries=queries)

class TestFolderRuntimeErrors(unittest.TestCase):
    """A folder tracker that fails raises a tracker error, which ``--persist`` and the
    crash recovery of the experiments handle."""

    def _run(self, command: str, timeout: int = 30):
        from vot.tracker import TrackerException
        from vot.tracker.folder import TrackerFolderRuntime

        tracker = Tracker("failing", __file__, command, "folder")
        sequence = generate_dummy(4)
        groundtruth = sequence.groundtruth(0)
        assert groundtruth is not None

        runtime = TrackerFolderRuntime(tracker, command, timeout=timeout)
        with self.assertRaises(TrackerException) as raised:
            runtime.run(sequence, queries=[ObjectQuery(groundtruth, {}, 0)])
        self.assertIs(raised.exception.tracker, tracker)
        self.assertIsNone(runtime.folder)
        return raised.exception

    def test_exit_code_and_output_are_reported(self) -> None:
        error = self._run("sh -c 'echo broken; exit 3'")
        self.assertIn("code 3", str(error))
        self.assertIn("broken", error.log or "")

    def test_missing_output_is_reported(self) -> None:
        self.assertIn("Failed to parse tracker output", str(self._run("true")))


class TestFolderRuntimeRuns(unittest.TestCase):
    """A folder runtime runs once for every prompt or repetition of a sequence."""

    def test_a_runtime_runs_again_after_a_run(self) -> None:
        from vot.region import Rectangle
        from vot.tracker.folder import TrackerFolderRuntime

        command = "sh -c 'for frame in 1 2 3 4; do echo 1,2,3,4; done > output_obj0.txt'"
        tracker = Tracker("answering", __file__, command, "folder")
        sequence = generate_dummy(4)
        groundtruth = sequence.groundtruth(0)
        assert groundtruth is not None

        with TrackerFolderRuntime(tracker, command) as runtime:
            for _ in range(2):
                result = runtime.run(sequence, queries=[ObjectQuery(groundtruth, {}, 0)])
                self.assertIsNone(runtime.folder)
                region = result.objects[0][0].region
                assert isinstance(region, Rectangle)
                self.assertEqual((region.x, region.y, region.width, region.height), (1, 2, 3, 4))


class TestPythonRuntimePaths(unittest.TestCase):
    """The ``paths`` of a tracker run with the ``python`` protocol."""

    def test_relative_paths_are_taken_from_the_registry_folder(self) -> None:
        import os

        from vot.tracker.python import PythonRuntime

        source = os.path.join(os.sep, "trackers", "trackers.ini")
        tracker = Tracker("python_tracker", source, "module", "python")
        runtime = PythonRuntime(tracker, "module", paths=os.pathsep.join(["src", os.path.join(os.sep, "lib")]))

        self.assertEqual(runtime._resolved_paths(),
                         [os.path.join(os.sep, "trackers", "src"), os.path.join(os.sep, "lib")])

    def test_multiobject_in_the_registry_overrides_the_tracker(self) -> None:
        import os
        import tempfile

        from vot.tracker.python import PythonRuntime

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with open(os.path.join(folder.name, "multitracker.py"), "w") as module:
            module.write("class Tracker:\n    multiobject = True\n"
                         "    def init(self, *args): pass\n    def update(self, *args): pass\n")

        tracker = Tracker("python_tracker", os.path.join(folder.name, "trackers.ini"), "multitracker", "python")

        for options, expected in (({}, True), ({"multiobject": "false"}, False)):
            runtime = PythonRuntime(tracker, "multitracker", paths=folder.name, **options)
            self.addCleanup(runtime.stop)
            self.assertEqual(runtime.multiobject, expected)


class TestTrajectoryFiles(unittest.TestCase):
    """What a trajectory reads back from a results folder that earlier runs wrote to."""

    def setUp(self) -> None:
        import tempfile

        from vot.tracker.results import Results
        from vot.workspace.storage import LocalStorage

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.results = Results(LocalStorage(folder.name))

    def _write(self, filename: str, x: float) -> None:
        from vot.region import Rectangle
        from vot.region.io import write_trajectory

        with self.results.write(filename) as handle:
            write_trajectory(handle, [Rectangle(x, 0, 10, 10)])

    def test_the_text_file_is_read_when_both_formats_are_stored(self) -> None:
        from vot.region import Rectangle
        from vot.tracker.results import Trajectory

        self._write("seq_001.bin", 1)
        self._write("seq_001.txt", 2)
        region = Trajectory.read(self.results, "seq_001").region(0)
        assert isinstance(region, Rectangle)
        self.assertEqual(region.x, 2)

    def test_the_text_file_is_packed_when_both_formats_are_stored(self) -> None:
        """`vot pack` takes the file that the analysis reads."""
        from vot.tracker.results import Trajectory

        self._write("seq_001.bin", 1)
        self._write("seq_001.txt", 2)
        self.assertEqual(Trajectory.gather(self.results, "seq_001")[0], "seq_001.txt")

    def test_a_property_of_an_earlier_run_is_not_read(self) -> None:
        from vot.region import Rectangle
        from vot.tracker.results import Trajectory

        earlier, later = Trajectory(1), Trajectory(1)
        earlier.set(0, Rectangle(0, 0, 10, 10), {"confidence": 0.5, "time": 0.1})
        later.set(0, Rectangle(0, 0, 10, 10), {"time": 0.2})
        earlier.write(self.results, "seq_001")
        later.write(self.results, "seq_001")

        trajectory = Trajectory.read(self.results, "seq_001")
        self.assertEqual(trajectory.properties(), ("time",))
        self.assertEqual(trajectory.properties(0), {"time": 0.2})


class TestTraxLibraryPath(unittest.TestCase):
    """The library path a TraX tracker is started with."""

    PATHVAR = "PATH" if sys.platform.startswith("win") else "LD_LIBRARY_PATH"

    def _environment(self, **options: Any) -> dict[str, str]:
        from vot.tracker import Tracker
        from vot.tracker.trax import TraxTrackerRuntime

        tracker = Tracker("traxed", "/trackers/trackers.ini", command="run", protocol="trax")
        return TraxTrackerRuntime(tracker, "run", **options)._envvars

    def test_the_inherited_library_path_is_left_alone_without_link_paths(self) -> None:
        with mock.patch.dict(os.environ, {self.PATHVAR: "/opt/cuda/lib"}):
            self.assertNotIn(self.PATHVAR, self._environment())

    def test_link_paths_follow_the_inherited_library_path(self) -> None:
        with mock.patch.dict(os.environ, {self.PATHVAR: "/opt/cuda/lib"}):
            environment = self._environment(linkpaths=["/trackers/lib"])
        self.assertEqual(environment[self.PATHVAR], os.pathsep.join(["/opt/cuda/lib", "/trackers/lib"]))

    def test_link_paths_follow_the_library_path_of_the_tracker(self) -> None:
        environment = self._environment(linkpaths=["/trackers/lib"], envvars={self.PATHVAR: "/own/lib"})
        self.assertEqual(environment[self.PATHVAR], os.pathsep.join(["/own/lib", "/trackers/lib"]))


class TestRealtimeRuntime(unittest.TestCase):
    """The realtime wrapper around an online runtime that tracks several objects."""

    class _Slow(OnlineTrackerRuntime):
        """Answers every object of every call and takes ``seconds`` for it."""

        def __init__(self, seconds: float) -> None:
            super().__init__(mock.MagicMock())
            self.seconds = seconds
            self.updates: list[Any] = []
            self.objects = 0
            self.initialized = False

        @property
        def multiobject(self) -> bool:
            return True

        def stop(self) -> None:
            pass

        def restart(self) -> None:
            pass

        def _answer(self) -> Any:
            from vot.region import Rectangle
            return [ObjectStatus(Rectangle(0, 0, 5, 5), {}) for _ in range(self.objects)], self.seconds

        def initialize(self, frame, new=None):
            self.initialized = True
            self.objects = len(new)
            return self._answer()

        def update(self, frame, new=None):
            self.updates.append(new)
            self.objects += len(new or [])
            return self._answer()

    def _late_queries(self) -> list[ObjectQuery]:
        """Two objects, the second of which appears on frame 2."""
        from vot.region import Rectangle
        return [ObjectQuery(Rectangle(0, 0, 5, 5), {}, 0), ObjectQuery(Rectangle(9, 9, 5, 5), {}, 2)]

    def test_objects_that_appear_later_are_refused_before_the_run(self):
        """As in the official toolkit; the tracker is not started for such a run."""
        from vot.tracker import RealtimeTrackerRuntime

        slow = self._Slow(seconds=0.35)
        runtime = RealtimeTrackerRuntime(slow, grace=0, interval=0.1)

        with self.assertRaisesRegex(TrackerException, "late_objects") as raised:
            runtime.run([mock.MagicMock() for _ in range(5)], self._late_queries())

        self.assertFalse(slow.initialized)
        # Without frames answered before the error, an experiment cannot record a crash.
        self.assertIsNone(raised.exception.partial)

    def test_an_update_with_new_objects_is_refused(self):
        from vot.region import Rectangle
        from vot.tracker import RealtimeTrackerRuntime

        slow = self._Slow(seconds=0.35)
        runtime = RealtimeTrackerRuntime(slow, grace=0, interval=0.1)

        with self.assertRaises(TrackerException):
            runtime.update(mock.MagicMock(), [ObjectStatus(Rectangle(9, 9, 5, 5), {})])

        self.assertEqual(slow.updates, [])

    def test_objects_that_appear_later_are_given_to_the_tracker_on_request(self):
        """A slow tracker skips frames, but not the one where an object appears."""
        from vot.tracker import RealtimeTrackerRuntime

        slow = self._Slow(seconds=0.35)
        runtime = RealtimeTrackerRuntime(slow, grace=0, interval=0.1, late_objects=True)
        queries = self._late_queries()

        result = runtime.run([mock.MagicMock() for _ in range(5)], queries)

        self.assertEqual([len(statuses) for statuses in result.objects], [5, 5])
        # Frame 1 is skipped, frame 2 brings the second object, frames 3 and 4 are skipped.
        self.assertEqual([len(new) for new in slow.updates], [1])

    def test_an_update_without_new_objects_is_passed_on_as_such(self):
        """A Python tracker answers ``None`` with one object and ``[]`` with all of them."""
        from vot.tracker import RealtimeTrackerRuntime

        fast = self._Slow(seconds=0.01)
        runtime = RealtimeTrackerRuntime(fast, grace=0, interval=0.1)
        runtime.update(mock.MagicMock(), [])
        runtime.update(mock.MagicMock())

        self.assertEqual(fast.updates, [[], None])


class TimedOnlineRuntime(OnlineTrackerRuntime):
    """Small online runtime that returns its input frame after a fixed delay."""

    def __init__(self, update_time: float, initialize_time: float = 0) -> None:
        super().__init__(mock.MagicMock())
        self.update_time = update_time
        self.initialize_time = initialize_time
        self.calls: list[Any] = []

    def stop(self) -> None:
        pass

    def restart(self) -> None:
        pass

    def initialize(self, frame, new=None):
        self.calls.append(frame)
        return frame, self.initialize_time

    def update(self, frame, new=None):
        self.calls.append(frame)
        return frame, self.update_time


class TestRealtimeTrackerRuntime(unittest.TestCase):
    """Tests for real-time frame scheduling and overrun grace."""

    def test_carries_fractional_overruns_between_updates(self):
        cases = [
            (0.5, list(range(12))),
            (1.5, [0, 1, 2, 4, 5, 7, 8, 10, 11]),
            (1.99, [0, 1, 2, 4, 6, 8, 10]),
            (2.0, [0, 1, 3, 5, 7, 9, 11]),
            (3.0, [0, 1, 4, 7, 10]),
        ]

        for update_time, expected_frames in cases:
            with self.subTest(update_time=update_time):
                runtime = TimedOnlineRuntime(update_time)
                realtime = RealtimeTrackerRuntime(runtime, grace=0, interval=1.0)
                realtime.initialize(0)

                for frame in range(1, 12):
                    realtime.update(frame)

                self.assertEqual(runtime.calls, expected_frames)

    def test_initialization_overrun_consumes_grace(self):
        runtime = TimedOnlineRuntime(update_time=2.0, initialize_time=2.0)
        realtime = RealtimeTrackerRuntime(runtime, grace=1, interval=1.0)

        realtime.initialize(0)
        status, _ = realtime.update(1)
        skipped_status, skipped_time = realtime.update(2)

        self.assertEqual(runtime.calls, [0, 1])
        self.assertEqual(status, 1)
        self.assertEqual(skipped_status, 1)
        self.assertEqual(skipped_time, 0)

    def test_a_slower_tracker_gets_its_share_of_the_frames(self):
        """A tracker at ``fps`` on a 30 FPS sequence gets min(1, fps / 30) of the frames.
        In 0.9.0 the four slower ones get every frame."""
        sequence_fps = 30
        frames = 10 * sequence_fps
        # Exact fractions, so that no frame turns on a rounding error.
        interval = Fraction(1, sequence_fps)

        for fps in (15, 16, 20, 29, 30, 60):
            with self.subTest(fps=fps):
                call_time = Fraction(1, fps)
                runtime = TimedOnlineRuntime(call_time, initialize_time=call_time)
                realtime = RealtimeTrackerRuntime(runtime, grace=0, interval=interval)
                realtime.initialize(0)

                for frame in range(1, frames):
                    realtime.update(frame)

                share = min(1, Fraction(fps, sequence_fps))
                self.assertEqual(len(runtime.calls), share * frames)

    def test_a_frame_with_new_objects_keeps_the_delay_built_up_before_it(self):
        """With ``late_objects`` that frame is not skipped, but the tracker is still late."""
        from vot.region import Rectangle

        runtime = TimedOnlineRuntime(update_time=3.0)
        realtime = RealtimeTrackerRuntime(runtime, grace=0, interval=1.0, late_objects=True)
        realtime.initialize(0)
        realtime.update(1)
        realtime.update(2, [ObjectStatus(Rectangle(9, 9, 5, 5), {})])

        for frame in range(3, 8):
            realtime.update(frame)

        # Frame 2 starts two intervals late and takes three, so frames 3 to 6 are skipped.
        self.assertEqual(runtime.calls, [0, 1, 2, 7])


class TestTrackerCheck(unittest.TestCase):
    """The check behind ``vot test`` lives outside the test modules."""

    def test_runs_a_folder_tracker_on_the_dummy_sequence(self) -> None:
        from vot.tracker.dummy import DummyFolderTracker
        from vot.tracker.testing import run_tracker_test

        run_tracker_test(DummyFolderTracker.runtime(log=False))

    def test_the_tracker_is_stopped_after_any_error(self) -> None:
        from unittest import mock

        from vot.tracker import OnlineTrackerRuntime, TrackerException
        from vot.tracker.testing import run_tracker_test

        for error, raised in ((AssertionError("not a region"), True), (TrackerException("crashed", tracker=mock.MagicMock()), False)):
            runtime = mock.MagicMock(spec=OnlineTrackerRuntime)
            runtime.multiobject = False
            runtime.initialize.side_effect = error

            if raised:
                with self.assertRaises(AssertionError):
                    run_tracker_test(runtime)
            else:
                with self.assertLogs("vot", level="ERROR"):
                    run_tracker_test(runtime)

            runtime.stop.assert_called_once_with()


class TestTrackerAdapters(unittest.TestCase):
    """Tests for the Matlab and Octave tracker adapters: command and script generation
    only, no Matlab or Octave needed (the runtime is replaced by
    :class:`_RecordingRuntime`)."""

    class _RecordingRuntime(TrackerRuntime):
        """A no-op tracker runtime that records the arguments used to build it.

        It satisfies the ``Callable[..., TrackerRuntime]`` contract the adapters
        expect of their ``constructor`` while never launching a process."""

        def __init__(self, tracker: Tracker, command: str, **kwargs: Any) -> None:
            super().__init__(tracker)
            self.command: str = command
            self.kwargs: dict[str, Any] = kwargs

        def stop(self) -> None:
            """No process to stop."""

    def _tracker(self) -> Tracker:
        """Builds a minimal real tracker rooted at ``/trackers``.

        The adapters only read ``tracker.source`` (to resolve relative paths),
        so a bare manifest-less tracker is enough."""
        return Tracker(_identifier="dummy", _source="/trackers/trackers.ini",
                       command="run_tracker", protocol="trax")

    def test_escape_matlab_path(self) -> None:
        """A single quote in a path is doubled, Matlab/Octave string style."""
        from vot.tracker.adapters import escape_matlab_path

        self.assertEqual(escape_matlab_path("/plain/path"), "/plain/path")
        self.assertEqual(escape_matlab_path("/o'brien/tracker"), "/o''brien/tracker")

    def test_matlab_adapter_builds_command(self) -> None:
        """The Matlab adapter wraps the tracker command in a guarded ``-r`` script."""
        from vot.tracker.adapters import MatlabAdapter

        adapter = MatlabAdapter(self._RecordingRuntime)
        runtime = adapter(self._tracker(), "run_tracker", {}, paths=["/abs/tracker/path"],
                          matlab="/opt/matlab/bin/matlab")

        assert isinstance(runtime, self._RecordingRuntime)
        command = runtime.command
        self.assertTrue(command.startswith("/opt/matlab/bin/matlab "))
        self.assertIn('-r "', command)
        self.assertIn("diary('runtime.log')", command)
        self.assertIn("addpath('/abs/tracker/path')", command)
        self.assertIn("run_tracker", command)
        self.assertIn("getReport(ex)", command)

    def test_matlab_adapter_escapes_quotes_in_paths(self) -> None:
        """A single quote in an added path is escaped so the script stays valid."""
        from vot.tracker.adapters import MatlabAdapter

        adapter = MatlabAdapter(self._RecordingRuntime)
        runtime = adapter(self._tracker(), "run_tracker", {}, paths=["/o'brien/code"],
                          matlab="/opt/matlab/bin/matlab")

        assert isinstance(runtime, self._RecordingRuntime)
        self.assertIn("addpath('/o''brien/code')", runtime.command)

    def test_octave_adapter_builds_command(self) -> None:
        """The Octave adapter wraps the tracker command in a guarded ``--eval`` script."""
        from vot.tracker.adapters import OctaveAdapter

        adapter = OctaveAdapter(self._RecordingRuntime)
        runtime = adapter(self._tracker(), "run_tracker", {}, paths=["/abs/tracker/path"],
                          octave="/usr/bin/octave")

        assert isinstance(runtime, self._RecordingRuntime)
        command = runtime.command
        self.assertTrue(command.startswith("/usr/bin/octave "))
        self.assertIn('--eval "', command)
        self.assertIn("diary('runtime.log')", command)
        self.assertIn("addpath('/abs/tracker/path')", command)
        self.assertIn("run_tracker", command)

    def test_octave_adapter_error_reporter_uses_string_labels(self) -> None:
        """The Octave error reporter prints the literal ``filename``/``line``
        labels — regression test for the single-quoted-literal concatenation
        that turned ``disp('filename')`` into ``disp(filename)``."""
        from vot.tracker.adapters import OctaveAdapter

        adapter = OctaveAdapter(self._RecordingRuntime)
        runtime = adapter(self._tracker(), "run_tracker", {}, octave="/usr/bin/octave")

        assert isinstance(runtime, self._RecordingRuntime)
        command = runtime.command
        self.assertIn("disp('filename')", command)
        self.assertIn("disp('line')", command)
        self.assertNotIn("disp(filename)", command)
        self.assertNotIn("disp(line)", command)

    def test_octave_adapter_escapes_quotes_in_paths(self) -> None:
        """A single quote in an added path is escaped for Octave too."""
        from vot.tracker.adapters import OctaveAdapter

        adapter = OctaveAdapter(self._RecordingRuntime)
        runtime = adapter(self._tracker(), "run_tracker", {}, paths=["/o'brien/code"],
                          octave="/usr/bin/octave")

        assert isinstance(runtime, self._RecordingRuntime)
        self.assertIn("addpath('/o''brien/code')", runtime.command)

    def test_trax_matlab_adapter_socket_bypass(self) -> None:
        """The Matlab TraX adapter forces socket communication on Windows only."""
        from unittest.mock import patch
        from vot.tracker.trax import TraxMatlabAdapter

        # Non-Windows: stdio communication, no socket bypass.
        adapter = TraxMatlabAdapter()
        adapter.constructor = self._RecordingRuntime
        with patch("vot.tracker.trax.sys.platform", "linux"), \
             patch("vot.tracker.adapters.sys.platform", "linux"):
            runtime = adapter(self._tracker(), "run_tracker", {}, matlab="/opt/matlab/bin/matlab")
        assert isinstance(runtime, self._RecordingRuntime)
        self.assertNotIn("socket", runtime.kwargs)

        # Windows: socket bypass injected for the runtime constructor.
        adapter = TraxMatlabAdapter()
        adapter.constructor = self._RecordingRuntime
        with patch("vot.tracker.trax.sys.platform", "win32"), \
             patch("vot.tracker.adapters.sys.platform", "win32"):
            runtime = adapter(self._tracker(), "run_tracker", {}, matlab="C:/matlab/bin/matlab.exe")
        assert isinstance(runtime, self._RecordingRuntime)
        self.assertIs(runtime.kwargs.get("socket"), True)


class TestRegionCodec(unittest.TestCase):
    """Round-trip tests for the region (de)serialization used by ``PythonRuntime``.

    The worker process exchanges regions with the parent over a multiprocessing
    queue, so ``encode_region`` and ``decode_region`` must be exact inverses.
    """

    def test_rectangle_roundtrip(self) -> None:
        """A rectangle survives encode/decode unchanged."""
        from vot.region import Rectangle
        from vot.tracker.helpers import encode_region, decode_region

        decoded = decode_region(encode_region(Rectangle(10, 20, 30, 40)))
        self.assertIsInstance(decoded, Rectangle)
        assert isinstance(decoded, Rectangle)
        self.assertEqual((decoded.x, decoded.y, decoded.width, decoded.height), (10, 20, 30, 40))

    def test_unknown_region_is_sent_as_none(self) -> None:
        """The unknown region of a referral query is sent as ``None``, also when the
        tracker asks for a conversion."""
        from vot.region import Special, SpecialCode
        from vot.tracker.helpers import convert_region, encode_region

        unknown = Special(SpecialCode.UNKNOWN)

        self.assertIsNone(encode_region(unknown))
        self.assertIsNone(encode_region(convert_region(unknown, "rectangle")))

    def test_none_is_decoded_as_the_unknown_region(self) -> None:
        """A tracker can answer ``None``, as it is sent for an unknown region."""
        from vot.region import SpecialCode, is_special
        from vot.tracker.helpers import decode_region

        self.assertTrue(is_special(decode_region(None), SpecialCode.UNKNOWN))

    def test_point_roundtrip(self) -> None:
        """A point survives encode/decode unchanged."""
        from vot.region import Point
        from vot.tracker.helpers import encode_region, decode_region

        decoded = decode_region(encode_region(Point(5, 7)))
        self.assertIsInstance(decoded, Point)
        assert isinstance(decoded, Point)
        self.assertEqual((decoded.x, decoded.y), (5, 7))

    def test_polygon_roundtrip(self) -> None:
        """A polygon survives encode/decode unchanged."""
        from vot.region import Polygon
        from vot.tracker.helpers import encode_region, decode_region

        points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        decoded = decode_region(encode_region(Polygon(points)))
        self.assertIsInstance(decoded, Polygon)
        assert isinstance(decoded, Polygon)
        self.assertEqual(decoded.points(), points)

    def test_mask_roundtrip_preserves_bitmap(self) -> None:
        """The mask bitmap survives encode/decode unchanged."""
        from vot.region import Mask
        from vot.tracker.helpers import encode_region, decode_region

        bitmap = np.array([[0, 1, 0], [1, 1, 0]], dtype=np.uint8)
        decoded = decode_region(encode_region(Mask(bitmap, offset=(0, 0))))
        self.assertIsInstance(decoded, Mask)
        assert isinstance(decoded, Mask)
        np.testing.assert_array_equal(decoded.mask, bitmap)

    def test_mask_roundtrip_preserves_offset(self) -> None:
        """The mask offset survives encode/decode — regression test for the
        offset being silently dropped on decode."""
        from vot.region import Mask
        from vot.tracker.helpers import encode_region, decode_region

        bitmap = np.array([[1, 1], [0, 1]], dtype=np.uint8)
        decoded = decode_region(encode_region(Mask(bitmap, offset=(37, 51))))
        self.assertIsInstance(decoded, Mask)
        assert isinstance(decoded, Mask)
        self.assertEqual(decoded.offset, (37, 51))
        np.testing.assert_array_equal(decoded.mask, bitmap)

    def test_decode_rejects_unknown_data(self) -> None:
        """Decoding an unrecognized payload raises ``ValueError``."""
        from vot.tracker.helpers import decode_region

        with self.assertRaises(ValueError):
            decode_region("not a region")


class TestTraxConversion(unittest.TestCase):
    """Tests for the toolkit <-> TraX region conversion."""

    def test_rectangle_keeps_subpixel_coordinates(self) -> None:
        """Initialization rectangles reach TraX trackers as floats; truncating them
        shifts and shrinks the region, which matters for objects a few pixels wide."""
        from vot.region.shapes import Rectangle
        from vot.tracker.trax import convert_region, convert_traxregion

        converted = convert_traxregion(convert_region(Rectangle(0.6, 1.4, 4.8, 3.2)))
        assert isinstance(converted, Rectangle)
        for actual, expected in zip((converted.x, converted.y, converted.width, converted.height), (0.6, 1.4, 4.8, 3.2)):
            self.assertAlmostEqual(actual, expected, places=5)


class TestRegistry(unittest.TestCase):
    """Tests for tracker reference resolution in :class:`vot.tracker.Registry`."""

    def _registry(self) -> "Registry":
        """Builds a registry from a temporary ``trackers.ini`` with two tagged trackers."""
        import tempfile
        from vot.tracker import Registry

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        with open(self._tmp.name + "/trackers.ini", "w") as fp:
            fp.write("[fast_a]\nlabel = A\nprotocol = python\ncommand = a\ntags = fast\n\n")
            fp.write("[fast_b]\nlabel = B\nprotocol = python\ncommand = b\ntags = fast\n\n")
            fp.write("[slow_c]\nlabel = C\nprotocol = python\ncommand = c\ntags = slow\n")
        return Registry([self._tmp.name])

    def test_resolve_tag_without_results(self) -> None:
        # A '#tag' reference resolves every tagged tracker even when none have been evaluated.
        registry = self._registry()
        resolved = registry.resolve("#fast", storage=None, skip_unknown=False)
        self.assertEqual(sorted(t.identifier for t in resolved), ["fast_a", "fast_b"])

    def test_resolve_tag_unknown(self) -> None:
        # An unmatched tag resolves to nothing rather than raising.
        registry = self._registry()
        self.assertEqual(registry.resolve("#missing", storage=None), [])