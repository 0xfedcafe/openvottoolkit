"""Unit tests for analysis module."""


import typing
import unittest

class Tests(unittest.TestCase):
    """Unit tests for analysis module."""

    @staticmethod
    def _make_trajectory(regions):
        """Builds a :class:`Trajectory` from a list of regions for marker tests."""
        from vot.tracker.results import Trajectory
        trajectory = Trajectory(len(regions))
        for frame, region in enumerate(regions):
            trajectory.set(frame, region)
        return trajectory

    def test_perfect_accuracy(self):
        import numpy as np

        from vot.region import Rectangle, Region, Special, SpecialCode
        from vot.analysis.accuracy import gather_overlaps

        trajectory: list[Region] = [Rectangle(0, 0, 100, 100) for _ in range(30)]
        groundtruth: list[Region] = [Rectangle(0, 0, 100, 100) for _ in range(30)]

        trajectory[0] = Special(SpecialCode.INITIALIZATION)

        overlaps, _ = gather_overlaps(trajectory, groundtruth)

        self.assertEqual(np.mean(overlaps), 1)

    def _run_eao_subcompute(self, trajectory_regions):
        """Run :meth:`EAOCurve.subcompute` on a stubbed experiment that returns the given
        trajectory and return the ``(overlaps, weights, success)`` lists it passes to
        ``compute_eao_curve``."""
        from unittest.mock import MagicMock, patch

        from vot.region import Rectangle
        from vot.experiment.multirun import SupervisedExperiment
        from vot.analysis.supervised import EAOCurve

        trajectory = self._make_trajectory(trajectory_regions)

        groundtruth = [Rectangle(0, 0, 10, 10) for _ in range(len(trajectory_regions))]

        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = [trajectory]

        sequence = MagicMock()
        sequence.groundtruth.return_value = groundtruth
        sequence.name = "seq"
        sequence.size = (100, 100)

        captured: dict = {}

        def fake_curve(overlaps, weights, success, min_length=0):
            captured["overlaps"] = overlaps
            captured["weights"] = weights
            captured["success"] = success
            return [0.0]

        with patch("vot.analysis.supervised.compute_eao_curve", side_effect=fake_curve):
            EAOCurve().subcompute(experiment, MagicMock(), [sequence], [])

        return captured["overlaps"], captured["weights"], captured["success"]

    def test_eao_curve_pairs_well_formed_trajectory(self):
        """Normal trajectory (init-fail-init): one failed run per init/fail pair,
        one successful run for the final init that survives to the end."""
        from vot.region import Rectangle, Special, SpecialCode

        # frames 0..3 tracked, FAILURE at 4, gap, INIT at 6, frames 7..11 tracked
        regions = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.UNKNOWN)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(5)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        self.assertEqual(success_all, [False, True])
        self.assertEqual(weights_all, [1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [4, 6])

    def test_eao_curve_treats_crash_as_run_terminator(self):
        """A CRASH after a successful INIT terminates the tracking run for EAO
        purposes — equivalent to a FAILURE, since either way the tracker
        stopped producing output."""
        from vot.region import Rectangle, Special, SpecialCode

        # Tracker runs from 0..3, crashes at frame 4, recovers at frame 6.
        regions = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]
        regions += [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.UNKNOWN)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(5)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        # Run 0..4 ends at CRASH (failed); run 6..end survives (success).
        self.assertEqual(success_all, [False, True])
        self.assertEqual(weights_all, [1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [4, 6])

    def test_eao_curve_orphan_crash_contributes_length_one_failed_run(self):
        """A CRASH at frame 0 (the very first init crashed) is recorded as a
        length-1 failed run so the incident still drags down the EAO curve,
        equivalent to an ``INIT@0 + FAILURE@1`` pair that fails immediately."""
        from vot.region import Rectangle, Special, SpecialCode

        # First init crashed at frame 0, recovered at frame 1.
        regions = [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(6)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        # Length-1 failed run for the orphan CRASH + length-7 success run for
        # the recovery init.
        self.assertEqual(success_all, [False, True])
        self.assertEqual(weights_all, [1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [1, len(regions) - 1])

    def test_eao_curve_multiple_orphan_crashes_each_contribute_failed_run(self):
        """Three consecutive init crashes before a successful init contribute
        three length-1 failed runs; the run beginning at the successful init
        adds another failed run ending at the eventual FAILURE."""
        from vot.region import Rectangle, Special, SpecialCode

        regions = [Special(SpecialCode.CRASH) for _ in range(3)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(4)]
        regions += [Special(SpecialCode.FAILURE)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        # Three length-1 orphan failed runs + one length-5 tracking-failure run
        # (init at frame 3, failure at frame 8 — half-open slice covers 3..7).
        self.assertEqual(success_all, [False, False, False, False])
        self.assertEqual(weights_all, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [1, 1, 1, 5])

    def test_eao_curve_orphan_crash_between_runs_is_failed_run(self):
        """A CRASH that happens during recovery (between a FAILURE and the
        next successful INIT) is recorded as its own length-1 failed run, so
        the wasted recovery attempt is visible to the curve."""
        from vot.region import Rectangle, Special, SpecialCode

        # Run 0..3 (failed at 4); crash during recovery at 6; recovered at 7.
        regions = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.UNKNOWN)]
        regions += [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        # Three runs: 0..3 failed at FAILURE@4 (length 4), orphan CRASH@6
        # (length 1), 7..end survived (length 4).
        self.assertEqual(success_all, [False, False, True])
        self.assertEqual(weights_all, [1.0, 1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [4, 1, 4])

    def test_eao_curve_failure_and_crash_at_first_frame_are_equivalent(self):
        """Failing right after the first init and crashing on the first frame contribute
        the same to EAO: one wasted frame, then the same five tracked frames."""
        from vot.region import Rectangle, Region, Special, SpecialCode

        rect = Rectangle(0, 0, 10, 10)
        skip = 5
        tracked = 5

        # Scenario A — "considered initialized at frame 0, fails":
        #   INIT@0, FAILURE@1, UNKNOWN@2..5, INIT@6, Rect@7..11.
        regions_a: list[Region] = [Special(SpecialCode.INITIALIZATION)]
        regions_a += [Special(SpecialCode.FAILURE)]
        regions_a += [Special(SpecialCode.UNKNOWN) for _ in range(skip - 1)]
        regions_a += [Special(SpecialCode.INITIALIZATION)]
        regions_a += [rect for _ in range(tracked)]

        # Scenario B — "given first frame, crashes":
        #   CRASH@0, UNKNOWN@1..4, INIT@5, Rect@6..10.
        regions_b: list[Region] = [Special(SpecialCode.CRASH)]
        regions_b += [Special(SpecialCode.UNKNOWN) for _ in range(skip - 1)]
        regions_b += [Special(SpecialCode.INITIALIZATION)]
        regions_b += [rect for _ in range(tracked)]

        # One incident in each case.
        traj_a = self._make_trajectory(regions_a)
        traj_b = self._make_trajectory(regions_b)
        fa, ca = len(traj_a.failures()), len(traj_a.crashes())
        fb, cb = len(traj_b.failures()), len(traj_b.crashes())
        self.assertEqual(fa + ca, fb + cb)
        self.assertEqual(fa + ca, 1)

        # Same contribution: one failed run of length 1, then one successful run of
        # ``tracked + 1`` frames (the +1 is the INIT frame, which scores 0).
        overlaps_a, weights_a, success_a = self._run_eao_subcompute(regions_a)
        overlaps_b, weights_b, success_b = self._run_eao_subcompute(regions_b)

        self.assertEqual(success_a, success_b)
        self.assertEqual(weights_a, weights_b)
        self.assertEqual([len(o) for o in overlaps_a],
                         [len(o) for o in overlaps_b])
        for oa, ob in zip(overlaps_a, overlaps_b):
            self.assertEqual(list(oa), list(ob))
        # Concretely: a failed run of length 1 and a successful run of ``tracked + 1``.
        self.assertEqual(success_a, [False, True])
        self.assertEqual([len(o) for o in overlaps_a], [1, tracked + 1])

    def test_count_failures_only_counts_paired_failures(self):
        """``Trajectory.failures`` counts only FAILURE markers that terminate a
        real tracking run; CRASH markers and unpaired FAILUREs (defensive
        handling for malformed input) are ignored."""
        from vot.region import Rectangle, Region, Special, SpecialCode

        # Two orphan crashes during init, then a successful init, then a real
        # tracking failure, then a crash during recovery, then padding.
        regions: list[Region] = [Special(SpecialCode.CRASH) for _ in range(2)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]
        regions += [Special(SpecialCode.FAILURE)]            # real tracking failure
        regions += [Special(SpecialCode.UNKNOWN) for _ in range(2)]
        regions += [Special(SpecialCode.CRASH)]              # orphan: init crashed during recovery
        regions += [Special(SpecialCode.UNKNOWN) for _ in range(2)]

        trajectory = self._make_trajectory(regions)
        self.assertEqual(len(trajectory.failures()), 1)
        self.assertEqual(len(trajectory), len(regions))

    def test_count_crashes_counts_all_crash_markers(self):
        """``Trajectory.crashes`` reports every CRASH marker — orphan crashes
        during recovery count the same as crashes that terminate a run, since
        both mean the tracker process failed to produce output."""
        from vot.region import Rectangle, Region, Special, SpecialCode

        regions: list[Region] = [Special(SpecialCode.CRASH) for _ in range(2)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(3)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.UNKNOWN) for _ in range(2)]
        regions += [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.UNKNOWN) for _ in range(2)]

        trajectory = self._make_trajectory(regions)
        self.assertEqual(len(trajectory.crashes()), 3)
        self.assertEqual(len(trajectory), len(regions))

    def test_count_failures_pairs_alternating_runs(self):
        """A well-formed init/fail/init/fail trajectory counts one failure per
        terminated run; a trailing init that survives is not counted."""
        from vot.region import Rectangle, Region, Special, SpecialCode

        regions: list[Region] = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]

        trajectory = self._make_trajectory(regions)
        self.assertEqual(len(trajectory.failures()), 2)
        self.assertEqual(len(trajectory), len(regions))

    def test_marker_metrics_return_frame_indices(self):
        """``Trajectory.failures`` / ``crashes`` / ``markers`` report the frame
        positions of each incident, which the cumulative curves depend on."""
        from vot.region import Rectangle, Region, Special, SpecialCode

        # INIT@0, track, FAILURE@3, CRASH@4 (orphan), INIT@5, track, FAILURE@8.
        regions: list[Region] = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]
        regions += [Special(SpecialCode.FAILURE)]

        trajectory = self._make_trajectory(regions)

        self.assertEqual(trajectory.failures(), [3, 8])
        self.assertEqual(trajectory.crashes(), [4])
        init_idxs, failure_idxs, crash_idxs = trajectory.markers()
        self.assertEqual(init_idxs, [0, 5])
        self.assertEqual(failure_idxs, [3, 8])
        self.assertEqual(crash_idxs, [4])

    def test_trajectory_is_split_into_runs(self):
        """A run goes from a start to the next failure or crash; one that no run led to
        is a failed run of a frame, and a trajectory without markers is one failed run."""
        from vot.region import Rectangle, Special, SpecialCode

        box = Rectangle(0, 0, 10, 10)
        init, failure, crash = (Special(code) for code in (SpecialCode.INITIALIZATION, SpecialCode.FAILURE, SpecialCode.CRASH))

        def runs(regions):
            return [tuple(run) for run in self._make_trajectory(regions).runs()]

        self.assertEqual(runs([init, box, failure, box, init, box, box]), [(0, 2, True), (4, 7, False)])
        self.assertEqual(runs([crash, init, box, crash, failure]), [(0, 1, True), (1, 3, True), (4, 5, True)])
        self.assertEqual(runs([box, box, box]), [(0, 3, True)])
        self.assertEqual(runs([]), [(0, 0, True)])

    def test_eao_curve_handles_trajectory_with_no_inits(self):
        """A trajectory where every recovery attempt crashed (no INITIALIZATION
        markers at all) contributes one length-1 failed run per crash, like any other
        orphan crash, so ``compute_eao_curve`` never receives an empty list."""
        from vot.region import Special, SpecialCode

        regions = [Special(SpecialCode.CRASH) for _ in range(5)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        self.assertEqual(success_all, [False] * 5)
        self.assertEqual(weights_all, [1.0] * 5)
        self.assertEqual([len(o) for o in overlaps_all], [1] * 5)

    def test_eao_curve_handles_trajectory_without_markers(self):
        """A trajectory with no marker at all (never run) is still contributed, as a
        single failed run spanning it."""
        from vot.region import Special, SpecialCode

        regions = [Special(SpecialCode.UNKNOWN) for _ in range(5)]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(regions)

        self.assertEqual(success_all, [False])
        self.assertEqual(weights_all, [1.0])
        self.assertEqual([len(o) for o in overlaps_all], [5])

    def test_per_frame_times_keeps_frame_indices_and_drops_zeros(self):
        """``_per_frame_times`` keeps frames with a positive ``time`` at their real frame
        indices and drops the rest (realtime records skipped frames with zero time)."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory
        from vot.analysis.speed import _per_frame_times

        # Realtime-shaped trajectory: init + warmup + sparse live invocations.
        trajectory = Trajectory(10)
        trajectory.set(0, Special(SpecialCode.INITIALIZATION), {"time": 0.001})
        for frame, time in [(1, 2.0), (2, 2.1), (3, 2.05), (4, 2.0)]:
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": time})
        # Skipped frames: cached status replay with time=0.
        for frame in (5, 6, 7, 8):
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.0})
        # One late live invocation at the catch-up point.
        trajectory.set(9, Rectangle(0, 0, 10, 10), {"time": 2.2})

        pairs = _per_frame_times(trajectory)

        # Six live samples (init + 4 warmup + 1 late) with their true indices.
        self.assertEqual([f for f, _ in pairs], [0, 1, 2, 3, 4, 9])
        self.assertAlmostEqual(pairs[0][1], 0.001)
        self.assertAlmostEqual(pairs[-1][1], 2.2)

    def test_compute_speed_curve_preserves_frame_indices(self):
        """``compute_speed`` returns the FPS curve as ``(frame_index, fps)`` pairs;
        ``skip_initial`` applies to the average only."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory
        from vot.analysis.speed import compute_speed

        trajectory = Trajectory(70)
        # init + 5 warmup live frames, ~60 skipped, then one late live frame.
        trajectory.set(0, Special(SpecialCode.INITIALIZATION), {"time": 0.001})
        for frame, time in [(1, 5.0), (2, 2.0), (3, 2.0), (4, 2.0), (5, 2.0)]:
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": time})
        for frame in range(6, 64):
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.0})
        trajectory.set(64, Rectangle(0, 0, 10, 10), {"time": 2.0})

        metrics, per_frame_fps = compute_speed(trajectory, skip_initial=5)

        # The curve includes all seven live frames (init included) at their real indices.
        self.assertEqual([f for f, _ in per_frame_fps], [0, 1, 2, 3, 4, 5, 64])
        # The init frame is never averaged; ``skip_initial=5`` drops the five warmup
        # updates, leaving the late frame: FPS = 1/2.
        self.assertAlmostEqual(metrics.fps, 0.5)
        self.assertAlmostEqual(metrics.fps, 1000.0 / metrics.time_ms)

    def test_sequence_speed_merges_disjoint_trajectories_by_absolute_frame(self):
        """``SequenceSpeed.subcompute`` merges FPS samples by absolute frame index, so
        multistart anchor runs covering different slices stay at their real positions."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle
        from vot.tracker.results import Trajectory
        from vot.experiment.multistart import MultiStartExperiment
        from vot.analysis.speed import SequenceSpeed

        # Trajectory A covers frames 0..2 with 0.5s/frame (= 2 FPS).
        trajectory_a = Trajectory(10)
        for frame in range(3):
            trajectory_a.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.5})

        # Trajectory B covers frames 5..7 with 0.25s/frame (= 4 FPS).
        trajectory_b = Trajectory(10)
        for frame in range(5, 8):
            trajectory_b.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.25})

        experiment = MagicMock(spec=MultiStartExperiment)
        experiment.gather.return_value = [trajectory_a, trajectory_b]

        sequence = MagicMock()
        sequence.__len__ = lambda self: 10
        sequence.name = "seq"

        analysis = SequenceSpeed(skip_initial=0)
        result = analysis.subcompute(experiment, MagicMock(), sequence, [])

        fps, time_ms, per_frame_fps, samples = result
        # The weight of the sequence is its number of timed updates, not its length.
        self.assertEqual(samples, 6)
        # Pooled over both runs: 6 updates in 3 * 0.5 + 3 * 0.25 = 2.25 seconds.
        self.assertAlmostEqual(time_ms, 375.0)
        self.assertAlmostEqual(fps, 6 / 2.25)
        # Disjoint slices → six independent samples at their absolute frames.
        self.assertEqual([f for f, _ in per_frame_fps], [0, 1, 2, 5, 6, 7])
        for frame, fps in per_frame_fps[:3]:
            self.assertAlmostEqual(fps, 2.0)
        for frame, fps in per_frame_fps[3:]:
            self.assertAlmostEqual(fps, 4.0)

    def test_accuracy_robustness_counts_every_interruption(self):
        """Robustness is the number of interruptions, ``R = F + C``: a crash forces a
        reset exactly like a tracking failure, and both stay visible as columns."""
        import math
        from unittest.mock import MagicMock

        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory
        from vot.experiment.multirun import SupervisedExperiment
        from vot.analysis.supervised import AccuracyRobustness

        # 1 tracking failure (FAILURE@4), 2 crashes (CRASH@0 orphan, CRASH@6
        # between runs), one successful tail run.
        regions = [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.UNKNOWN)]
        regions += [Special(SpecialCode.CRASH)]
        regions += [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(2)]

        trajectory = Trajectory(len(regions))
        for frame, region in enumerate(regions):
            trajectory.set(frame, region)

        groundtruth = [Rectangle(0, 0, 10, 10) for _ in range(len(regions))]

        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = [trajectory]

        sequence = MagicMock()
        sequence.groundtruth.return_value = groundtruth
        sequence.name = "seq"
        sequence.size = (100, 100)
        sequence.__len__ = lambda self: len(regions)

        analysis = AccuracyRobustness()
        result = analysis.subcompute(experiment, MagicMock(), sequence, [])

        accuracy, robustness, failures, crashes, ar, frames = result
        self.assertEqual(failures, 1)
        self.assertEqual(crashes, 2)
        self.assertEqual(robustness, 3)
        self.assertEqual(frames, len(regions))
        self.assertAlmostEqual(ar[0], math.exp(-(robustness / len(regions)) * analysis.sensitivity), places=12)
        self.assertEqual(ar[1], accuracy)

        # The columns are described in the order the values are returned.
        names = [d.name for d in analysis.describe() if d is not None]
        self.assertEqual(names, ["Accuracy", "Robustness", "Failures", "Crashes", "AR plot"])

    @staticmethod
    def _supervised_run(length, failures=(), crashes=()):
        """A trajectory as ``SupervisedExperiment`` writes it (``skip_initialize=1``):
        reinitialized on the frame after every interruption, perfect tracking otherwise.
        Failure frames must not directly follow an interruption."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        trajectory = Trajectory(length)
        needs_init = True
        for frame in range(length):
            if frame in crashes:
                trajectory.set(frame, Special(SpecialCode.CRASH))
                needs_init = True
            elif needs_init:
                assert frame not in failures, "a failure cannot fall on an initialization frame"
                trajectory.set(frame, Special(SpecialCode.INITIALIZATION))
                needs_init = False
            elif frame in failures:
                trajectory.set(frame, Special(SpecialCode.FAILURE))
                needs_init = True
            else:
                trajectory.set(frame, Rectangle(0, 0, 10, 10))
        return trajectory

    def _ar_on(self, runs, length):
        """Per-sequence ``AccuracyRobustness`` result for the given repetitions."""
        from unittest.mock import MagicMock

        from vot.analysis.supervised import AccuracyRobustness
        from vot.experiment.multirun import SupervisedExperiment
        from vot.region import Rectangle

        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = runs

        sequence = MagicMock()
        sequence.groundtruth.return_value = [Rectangle(0, 0, 10, 10) for _ in range(length)]
        sequence.size = (100, 100)
        sequence.__len__ = lambda self: length

        return AccuracyRobustness().subcompute(experiment, MagicMock(), sequence, [])

    def test_robustness_is_mean_interruptions_over_repetitions(self):
        """With several repetitions, F and C are means of the per-run counts and R is
        their sum, which is the mean of the per-run interruption counts."""
        runs = [
            self._supervised_run(40, failures=(5, 20), crashes=(30,)),   # 3 interruptions
            self._supervised_run(40, failures=(7,)),                     # 1
            self._supervised_run(40, crashes=(0, 9, 10, 21)),            # 4, two on an init
        ]
        _, robustness, failures, crashes, _, frames = self._ar_on(runs, 40)

        self.assertAlmostEqual(failures, 3 / 3)
        self.assertAlmostEqual(crashes, 5 / 3)
        self.assertEqual(robustness, failures + crashes)
        self.assertAlmostEqual(robustness, (3 + 1 + 4) / 3)
        self.assertEqual(frames, 40)

    def test_robustness_without_crashes_is_the_failure_count(self):
        """A tracker that never crashes gets the robustness of the official toolkit:
        the mean number of FAILURE markers per run."""
        runs = [self._supervised_run(30, failures=(4, 11)), self._supervised_run(30, failures=(8,))]
        _, robustness, failures, crashes, ar, _ = self._ar_on(runs, 30)

        # The official toolkit counts the raw FAILURE markers of every run.
        official = sum(len(run.markers()[1]) for run in runs) / len(runs)
        self.assertEqual(crashes, 0)
        self.assertEqual(robustness, failures)
        self.assertEqual(robustness, official)

    def test_average_accuracy_robustness_is_length_weighted_and_additive(self):
        """Aggregation weights every column by sequence length; ``R = F + C`` still
        holds, equals the weighted mean of the per-sequence robustness, and the AR
        point uses the mean sequence length."""
        import math

        from vot.analysis.supervised import AverageAccuracyRobustness
        from vot.utilities.data import Grid

        short = self._ar_on([self._supervised_run(20, failures=(5,), crashes=(12,))], 20)
        long = self._ar_on([self._supervised_run(100, failures=(10, 40, 70))], 100)

        # One tracker row over two sequences, as the aggregator receives it.
        results = Grid(1, 2)
        results[0, 0] = short
        results[0, 1] = long

        analysis = AverageAccuracyRobustness()
        accuracy, robustness, failures, crashes, ar, length = analysis.aggregate([], results.row(0))

        self.assertAlmostEqual(failures, (20 * 1 + 100 * 3) / 120)
        self.assertAlmostEqual(crashes, (20 * 1 + 100 * 0) / 120)
        self.assertEqual(robustness, failures + crashes)
        self.assertAlmostEqual(robustness, (20 * short[1] + 100 * long[1]) / 120)
        self.assertAlmostEqual(accuracy, (20 * short[0] + 100 * long[0]) / 120)
        self.assertEqual(length, 60)
        self.assertAlmostEqual(ar[0], math.exp(-(robustness / 60) * analysis.analysis.sensitivity), places=12)

        names = [d.name for d in analysis.describe() if d is not None]
        self.assertEqual(names, ["Accuracy", "Robustness", "Failures", "Crashes", "AR plot"])

    def test_failure_curves_add_up_and_end_at_the_counts(self):
        """The cumulative curves satisfy ``R(t) = F(t) + C(t)`` at every frame and end
        at the per-sequence counts."""
        from unittest.mock import MagicMock

        from vot.analysis.failures import SequenceFailureCurve
        from vot.experiment.multirun import SupervisedExperiment

        runs = [self._supervised_run(25, failures=(4, 18), crashes=(10,)),
                self._supervised_run(25, crashes=(6,))]

        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = runs
        sequence = MagicMock()
        sequence.objects.return_value = ["object"]
        sequence.__len__ = lambda self: 25

        robustness, failures, crashes, frames = SequenceFailureCurve().subcompute(experiment, MagicMock(), sequence, [])

        self.assertEqual(frames, 25)
        self.assertEqual(len(robustness), 25)
        for r, f, c in zip(robustness, failures, crashes):
            self.assertEqual(r, f + c)
        self.assertTrue(all(b >= a for a, b in zip(robustness, robustness[1:])))
        self.assertAlmostEqual(failures[-1], 2 / 2)
        self.assertAlmostEqual(crashes[-1], 2 / 2)
        self.assertAlmostEqual(robustness[-1], self._ar_on(runs, 25)[1])

    def test_eao_counts_one_failed_run_per_crash_without_any_init(self):
        """A trajectory that only ever crashed yields one failed run per crash, the
        same as when a successful initialization precedes the crashes. It used to
        collapse into a single run, so adding one working init changed the count."""
        from vot.region import Rectangle, Special, SpecialCode

        crash, unknown = Special(SpecialCode.CRASH), Special(SpecialCode.UNKNOWN)
        only_crashes = [crash, unknown, crash, unknown, crash, unknown]

        overlaps_all, weights_all, success_all = self._run_eao_subcompute(only_crashes)
        self.assertEqual(success_all, [False, False, False])
        self.assertEqual(weights_all, [1.0, 1.0, 1.0])
        self.assertEqual([len(o) for o in overlaps_all], [1, 1, 1])

        # The same three interruptions with one successful initialization before the
        # first of them: still three failed runs.
        prefixed = [Special(SpecialCode.INITIALIZATION), Rectangle(0, 0, 10, 10), crash, unknown] + only_crashes[2:]
        _, _, success_prefixed = self._run_eao_subcompute(prefixed)
        self.assertEqual(success_prefixed, [False, False, False])

    def test_analysis_identifier_depends_on_toolkit_version(self):
        """Cached results are keyed by the analysis identifier; it changes with the
        toolkit version so a new release never reads values cached by an old one."""
        from unittest.mock import patch

        from vot.analysis.supervised import AccuracyRobustness

        current = AccuracyRobustness().identifier
        with patch("vot.analysis.__version__", "0.0.0"):
            other = AccuracyRobustness().identifier
        self.assertNotEqual(current, other)
        self.assertEqual(current, AccuracyRobustness().identifier)

    def test_vos_perfect_masks(self):
        import numpy as np

        from vot.analysis.vos import compute_f, compute_j, compute_jf
        from vot.region import Mask

        mask = Mask(np.ones((10, 10), dtype=np.uint8))

        self.assertEqual(compute_j([mask], [mask], (10, 10)), 1)
        self.assertEqual(compute_f([mask], [mask], (10, 10)), 1)
        self.assertEqual(compute_jf([mask], [mask], (10, 10)), 1)

    def test_vos_imperfect_mask(self):
        import numpy as np

        from vot.analysis.vos import compute_j, compute_jf
        from vot.region import Mask

        groundtruth = Mask(np.ones((10, 10), dtype=np.uint8))
        prediction = Mask(np.zeros((10, 10), dtype=np.uint8))

        self.assertEqual(compute_j([groundtruth], [prediction], (10, 10)), 0)
        self.assertLess(compute_jf([groundtruth], [prediction], (10, 10)), 1)

    def test_vos_input_validation(self):
        from vot.analysis.vos import compute_j

        with self.assertRaises(ValueError):
            compute_j([], [None])

    def test_vos_analyses_on_stubbed_runs(self):
        """``J`` (one sequence) and ``MeanJ`` (all sequences) read trajectories through
        ``MultiRunExperiment.gather`` and score a perfect run as 1."""
        from unittest.mock import MagicMock

        import numpy as np

        from vot.analysis.vos import J, MeanJ
        from vot.experiment.multirun import MultiRunExperiment
        from vot.region import Mask

        regions = [Mask(np.ones((10, 10), dtype=np.uint8)) for _ in range(3)]

        def lookup(oid, index=None):
            if oid != "object1":
                return None
            return regions if index is None else regions[index]

        sequence = MagicMock()
        sequence.__len__.return_value = len(regions)
        sequence.size = (10, 10)
        sequence.objects.return_value = ["object1", "_ignore"]
        sequence.object.side_effect = lookup

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.return_value = [self._make_trajectory(regions)]

        self.assertEqual(J().subcompute(experiment, MagicMock(), sequence, []), (1.0,))
        self.assertEqual(MeanJ().subcompute(experiment, MagicMock(), [sequence], []), (1.0,))

    def test_vos_mean_needs_results_for_every_object(self):
        """``MeanJ`` does not average over the objects that happen to have results."""
        from unittest.mock import MagicMock

        import numpy as np

        from vot.analysis import MissingResultsException
        from vot.analysis.vos import MeanJ
        from vot.experiment.multirun import MultiRunExperiment
        from vot.region import Mask

        regions = [Mask(np.ones((10, 10), dtype=np.uint8)) for _ in range(3)]

        sequence = MagicMock()
        sequence.__len__.return_value = len(regions)
        sequence.size = (10, 10)
        sequence.objects.return_value = ["tracked", "untracked"]
        sequence.object.side_effect = lambda oid, index=None: None if oid == "_ignore" else (regions if index is None else regions[index])

        def gather(tracker, sequence, objects):
            return [self._make_trajectory(regions)] if objects == ["tracked"] else []

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.side_effect = gather

        with self.assertRaises(MissingResultsException):
            MeanJ().subcompute(experiment, MagicMock(), [sequence], [])

    def test_multistart_eao_matches_the_official_toolkit(self):
        """A failed run is padded as the official toolkit pads it: one frame short of
        the zero padding of the definition (``docs/details/limitations.rst``)."""
        from vot.analysis.multistart import compute_eao_partial

        curve, active = compute_eao_partial([[1.0, 0.8, 0.0]], [False], 6)
        self.assertEqual([round(value, 3) for value in curve], [0.0, 0.8, 0.4, 0.4, 0.267, 0.2])
        self.assertEqual(active, [0, 1, 1, 1, 1, 1])
        # A run that did not fail counts only as far as it goes.
        self.assertEqual(compute_eao_partial([[1.0, 0.8, 0.0]], [True], 6)[1], [0, 1, 1, 0, 0, 0])

    def test_multistart_eao_of_a_failed_one_frame_run_is_zero(self):
        import warnings

        from vot.analysis.multistart import compute_eao_partial

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            curve, active = compute_eao_partial([[1.0]], [False], 4)
        self.assertEqual((curve, active), ([0.0, 0.0, 0.0, 0.0], [0, 1, 1, 1]))

    def test_multistart_average_ar_without_tracked_frames_is_zero(self):
        from vot.analysis.multistart import AverageAccuracyRobustness
        from vot.utilities.data import Grid

        # Two sequences on which the tracker failed at once: no tracked frame, so no weight for the accuracy.
        results = Grid(2, 1)
        results[0, 0] = (0.0, 0.0, (0.0, 0.0), 0, 100)
        results[1, 0] = (0.0, 0.0, (0.0, 0.0), 0, 50)

        self.assertEqual(AverageAccuracyRobustness().aggregate([], results), (0.0, 0.0, (0.0, 0.0), 0, 150))
        self.assertEqual(AverageAccuracyRobustness().aggregate([], Grid(0, 1)), (0.0, 0.0, (0.0, 0.0), 0, 0))

    def test_multistart_grace_of_zero_is_rejected(self):
        from attributee import AttributeException

        from vot.analysis.multistart import EAOCurve

        with self.assertRaises(AttributeException):
            EAOCurve(high=10, grace=0)
        self.assertEqual(EAOCurve(high=10, grace=1).curves.grace, 1)

    def test_eao_curve_min_length_pads_failed_runs(self):
        """``compute_eao_curve`` extends failed runs as ``sum/N_s`` (VOT2015 zero padding)
        out to ``min_length`` instead of ending at the longest run."""
        import numpy as np
        from vot.analysis.supervised import compute_eao_curve

        # one failed run: init frame + 32 tracked frames at overlap 0.8
        curve = compute_eao_curve([[1.0] + [0.8] * 32], [1.0], [False], 51)

        self.assertEqual(len(curve), 51)
        self.assertAlmostEqual(float(curve[32]), 0.8, places=5)
        self.assertAlmostEqual(float(curve[50]), 0.8 * 32 / 50, places=5)
        # score over [20, 50]: 0.699 once the decay tail counts, not 0.8
        self.assertAlmostEqual(float(np.nanmean(curve[20:51])), 0.6994, places=3)

    def test_eao_curve_min_length_marks_undefined_columns_nan(self):
        """Columns where no run is active (a never-failing tracker past its
        longest success) are NaN — the definition removes all segments there —
        and must not be silently zeroed."""
        import numpy as np
        from vot.analysis.supervised import compute_eao_curve

        curve = compute_eao_curve([[1.0, 0.9, 0.9]], [1.0], [True], 10)

        self.assertEqual(len(curve), 10)
        self.assertTrue(np.all(np.isnan(curve[3:])))
        self.assertAlmostEqual(float(np.nanmean(curve[0:10])), (1.0 + 0.9 + 0.9) / 3, places=5)

    def test_eao_curve_default_min_length_preserves_behavior(self):
        """Without ``min_length`` the curve is unchanged from the original
        formulation (hand-checked values)."""
        from vot.analysis.supervised import compute_eao_curve

        curve = compute_eao_curve([[1, .5, .5, .5], [1, 0]], [1.0, 1.0], [True, False])

        self.assertEqual(curve.tolist(), [1.0, 0.25, 0.25, 0.25])

    def test_eao_curve_is_divided_in_double_precision(self):
        """The sums are single precision and their quotient is double precision, as in
        the official toolkit, so the scores of the two agree to the last digit."""
        import numpy as np
        from vot.analysis.supervised import compute_eao_curve

        curve = compute_eao_curve([[1, .3], [1, .6], [1, .7]], [1.0, 1.0, 1.0], [False, False, False])

        total = np.float32(.3) + np.float32(.6) + np.float32(.7)
        self.assertEqual(curve.dtype, np.float64)
        self.assertEqual(curve[1], float(total) / 3.0)
        self.assertNotEqual(curve[1], float(total / np.float32(3.0)))

    def test_eao_curve_subcompute_extends_to_sequence_length(self):
        """``EAOCurve`` spans the longest sequence, not the longest run, so a
        score interval is averaged over the same columns for every tracker."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle, Special, SpecialCode
        from vot.experiment.multirun import SupervisedExperiment
        from vot.analysis.supervised import EAOCurve

        regions = [Special(SpecialCode.INITIALIZATION)]
        regions += [Rectangle(0, 0, 10, 10) for _ in range(9)]
        regions += [Special(SpecialCode.FAILURE)]
        regions += [Special(SpecialCode.UNKNOWN) for _ in range(39)]
        trajectory = self._make_trajectory(regions)
        groundtruth = [Rectangle(0, 0, 10, 10) for _ in range(50)]

        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = [trajectory]

        sequence = MagicMock()
        sequence.groundtruth.return_value = groundtruth
        sequence.name = "seq"
        sequence.size = (100, 100)
        sequence.__len__ = lambda self: 50

        curve = EAOCurve().subcompute(experiment, MagicMock(), [sequence], [])[0]

        self.assertEqual(len(curve), 50)
        self.assertAlmostEqual(float(curve[9]), 1.0, places=5)
        # failed run carries 9 perfect frames, zero-padded by definition
        self.assertAlmostEqual(float(curve[49]), 9 / 49, places=5)

    def test_eao_score_skips_undefined_columns(self):
        """``EAOScore`` excludes NaN (undefined-by-definition) curve columns from
        the window mean instead of poisoning it."""
        from unittest.mock import MagicMock

        import numpy as np

        from vot.analysis.supervised import EAOScore
        from vot.utilities.data import Grid

        grid = Grid.scalar((np.array([0.5, 0.5, np.nan, np.nan]),))
        score = EAOScore(low=0, high=3)

        result = score.compute(MagicMock(), [MagicMock()], [], [grid])

        self.assertAlmostEqual(result[0, 0][0], 0.5)

    def test_compute_speed_pooled_fps_matches_frame_time(self):
        """FPS is pooled (samples over total time), not a mean of per-frame
        inverses, so ``fps == 1000 / time_ms`` holds and varying frame times do
        not bias FPS upward."""
        from vot.region import Rectangle
        from vot.tracker.results import Trajectory
        from vot.analysis.speed import compute_speed

        trajectory = Trajectory(3)
        for frame, time in enumerate([1.0, 0.5, 0.5]):
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": time})

        metrics, _ = compute_speed(trajectory, skip_initial=0)

        self.assertAlmostEqual(metrics.fps, 3 / 2.0)          # mean of inverses would be 5/3
        self.assertAlmostEqual(metrics.fps, 1000.0 / metrics.time_ms)

    def test_compute_speed_excludes_reinitialization_frames(self):
        """Every (re)initialization frame times model construction, not an
        update, and stays out of the averages — not just the run's first few
        samples. The per-frame curve still shows them."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory
        from vot.analysis.speed import compute_speed

        trajectory = Trajectory(8)
        trajectory.set(0, Special(SpecialCode.INITIALIZATION), {"time": 5.0})
        for frame in range(1, 4):
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.5})
        trajectory.set(4, Special(SpecialCode.INITIALIZATION), {"time": 5.0})
        for frame in range(5, 8):
            trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.5})

        metrics, per_frame_fps = compute_speed(trajectory, skip_initial=0)

        self.assertAlmostEqual(metrics.fps, 2.0)
        self.assertAlmostEqual(metrics.time_ms, 500.0)
        self.assertEqual(metrics.frames, 6)
        self.assertEqual([f for f, _ in per_frame_fps], list(range(8)))

    def test_sequence_speed_ignores_runs_without_timings(self):
        """A repetition with no usable timings carries no speed information and
        must not dilute the per-sequence average toward zero."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle
        from vot.tracker.results import Trajectory
        from vot.experiment.multirun import MultiRunExperiment
        from vot.analysis.speed import SequenceSpeed

        timed = Trajectory(4)
        for frame in range(4):
            timed.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.5})
        untimed = Trajectory(4)
        for frame in range(4):
            untimed.set(frame, Rectangle(0, 0, 10, 10))

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.return_value = [timed, untimed]
        sequence = MagicMock()
        sequence.__len__ = lambda self: 4

        analysis = SequenceSpeed(skip_initial=0)
        average_fps, average_time_ms, _, _ = analysis.subcompute(experiment, MagicMock(), sequence, [])

        self.assertAlmostEqual(average_fps, 2.0)
        self.assertAlmostEqual(average_time_ms, 500.0)

    def test_the_average_speed_takes_the_options_of_the_sequence_speed(self):
        """A stack can set ``skip_initial`` on ``average_speed``."""
        from vot.analysis.speed import AverageSpeed

        self.assertEqual(AverageSpeed(skip_initial=0).analysis.skip_initial, 0)
        self.assertEqual(AverageSpeed().analysis.skip_initial, 5)

    def test_average_speed_is_pooled_over_sequences(self):
        """The dataset frame time is the mean over every timed update and the frame
        rate its reciprocal. Averaging per-sequence frame rates would report 3 FPS next
        to a 400 ms frame time here."""
        from typing import cast
        from unittest.mock import MagicMock

        from vot.analysis.speed import AverageSpeed
        from vot.utilities.data import Grid

        # 100 updates at 2 FPS (500 ms) and 100 updates at 4 FPS (250 ms): 75 seconds in all.
        slow = (2.0, 500.0, [], 100)
        fast = (4.0, 250.0, [], 100)

        fps, time_ms, _ = AverageSpeed().aggregate([MagicMock(), MagicMock()], cast(Grid, [slow, fast]))

        self.assertAlmostEqual(time_ms, 375.0)
        self.assertAlmostEqual(fps, 200 / 75.0)
        self.assertAlmostEqual(fps, 1000.0 / time_ms)

    def test_average_speed_weights_sequences_by_timed_updates(self):
        """A sequence contributes in proportion to its timed updates, and one without
        timings contributes nothing instead of pulling the averages toward zero."""
        from typing import cast
        from unittest.mock import MagicMock

        from vot.analysis.speed import AverageSpeed
        from vot.utilities.data import Grid

        short = (2.0, 500.0, [], 10)
        long = (4.0, 250.0, [], 30)
        untimed = (0.0, 0.0, [], 0)

        fps, time_ms, _ = AverageSpeed().aggregate([MagicMock()] * 3, cast(Grid, [short, long, untimed]))

        self.assertAlmostEqual(time_ms, (10 * 500.0 + 30 * 250.0) / 40)
        self.assertAlmostEqual(fps, 1000.0 / time_ms)

    def test_sequence_speed_pools_repetitions(self):
        """Repetitions of unequal length are pooled, so FPS and frame time agree."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle
        from vot.tracker.results import Trajectory
        from vot.experiment.multirun import MultiRunExperiment
        from vot.analysis.speed import SequenceSpeed

        first = Trajectory(6)
        for frame in range(6):
            first.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.5})
        second = Trajectory(6)
        for frame in range(2):
            second.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.25})

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.return_value = [first, second]

        fps, time_ms, _, samples = SequenceSpeed(skip_initial=0).subcompute(experiment, MagicMock(), MagicMock(), [])

        self.assertEqual(samples, 8)
        self.assertAlmostEqual(time_ms, 1000.0 * (6 * 0.5 + 2 * 0.25) / 8)
        self.assertAlmostEqual(fps, 1000.0 / time_ms)

    def test_a_backward_multistart_run_skips_its_own_first_updates(self):
        """The warm-up is the first updates the tracker processed, whichever way it ran."""
        from unittest.mock import MagicMock

        from vot.analysis.speed import SequenceSpeed
        from vot.experiment.multistart import MultiStartExperiment
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        def run(order):
            trajectory = Trajectory(30)
            anchor, *updates = order
            trajectory.set(anchor, Special(SpecialCode.INITIALIZATION), {"time": 1.0})
            for step, frame in enumerate(updates):
                trajectory.set(frame, Rectangle(0, 0, 10, 10), {"time": 0.2 if step < 5 else 0.02})
            return trajectory

        for order in (range(30), range(29, -1, -1)):
            experiment = MagicMock(spec=MultiStartExperiment)
            experiment.gather.return_value = [run(list(order))]
            fps, time_ms, _, samples = SequenceSpeed(skip_initial=5).subcompute(experiment, MagicMock(), MagicMock(), [])
            self.assertEqual(samples, 24)
            self.assertAlmostEqual(fps, 50.0)

    def test_a_multi_object_frame_counts_once(self):
        """Every object's trajectory holds the time of the whole frame; a frame on which an
        object is started is left out."""
        from unittest.mock import MagicMock

        from vot.analysis.speed import SequenceSpeed
        from vot.experiment.multirun import MultiRunExperiment
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        times = [1.0, 0.1, 0.5, 0.1, 0.1, 0.1]

        def track(start):
            trajectory = Trajectory(len(times))
            for frame, elapsed in enumerate(times):
                region = Special(SpecialCode.INITIALIZATION) if frame == start else Rectangle(0, 0, 10, 10)
                trajectory.set(frame, region if frame >= start else Special(SpecialCode.UNKNOWN), {"time": elapsed})
            return trajectory

        tracks = {"a": [track(0)], "b": [track(2)]}
        sequence = MagicMock()
        sequence.objects.return_value = ["a", "b"]
        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.side_effect = lambda tracker, sequence, objects=None, pad=False: \
            tracks[objects[0]] if objects else tracks["a"] + tracks["b"]

        fps, time_ms, _, samples = SequenceSpeed(skip_initial=0).subcompute(experiment, MagicMock(), sequence, [])

        self.assertEqual(samples, 4)
        self.assertAlmostEqual(time_ms, 100.0)

    def test_a_tracker_without_timings_has_no_speed(self):
        """Not zero, which would rank it fastest by frame time."""
        from typing import cast
        from unittest.mock import MagicMock

        from vot.analysis.speed import AverageSpeed, SequenceSpeed
        from vot.experiment.multirun import MultiRunExperiment
        from vot.region import Rectangle
        from vot.utilities.data import Grid

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.return_value = [Tests._make_trajectory([Rectangle(0, 0, 10, 10)] * 4)]

        result = SequenceSpeed(skip_initial=0).subcompute(experiment, MagicMock(), MagicMock(), [])
        self.assertEqual(result, (None, None, [], 0))
        self.assertEqual(AverageSpeed().aggregate([MagicMock()], cast(Grid, [result])), (None, None, None))

    def test_extend_crash_to_end_marks_every_frame_after_the_crash(self):
        from vot.region import Rectangle, Special, SpecialCode, is_special
        from vot.analysis.accuracy import _extend_crash_to_end

        box = Rectangle(0, 0, 10, 10)
        unknown = Special(SpecialCode.UNKNOWN)
        regions = [Special(SpecialCode.INITIALIZATION), box, unknown, box, Special(SpecialCode.CRASH), unknown, unknown]

        extended = _extend_crash_to_end(regions)

        crashed = [i for i, region in enumerate(extended) if is_special(region, SpecialCode.CRASH)]
        self.assertEqual(crashed, [4, 5, 6])
        # An unknown state reported by a running tracker is not a crash.
        self.assertTrue(is_special(extended[2], SpecialCode.UNKNOWN))
        # The input is left as it was.
        self.assertTrue(is_special(regions[5], SpecialCode.UNKNOWN))

        # A run without a crash, and one that crashed while starting.
        self.assertEqual(_extend_crash_to_end(regions[:4]), regions[:4])
        started = _extend_crash_to_end([Special(SpecialCode.CRASH), unknown, unknown])
        self.assertTrue(all(is_special(region, SpecialCode.CRASH) for region in started))

    def test_extend_crash_to_end_refuses_a_run_that_went_on(self):
        """A supervised run is started again after a crash, so its later frames are not lost."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.analysis.accuracy import _extend_crash_to_end

        unknown = Special(SpecialCode.UNKNOWN)
        regions = [Special(SpecialCode.INITIALIZATION), Special(SpecialCode.CRASH), unknown,
                   Special(SpecialCode.INITIALIZATION), Rectangle(0, 0, 10, 10)]

        with self.assertRaises(ValueError):
            _extend_crash_to_end(regions)

    def test_initialization_frame_is_scored_alike_wherever_the_object_appears(self):
        """Without ``burnin`` the initialization frame counts with zero overlap, as in the
        official toolkit, for an object of frame 0 and for one that appears later."""
        from vot.analysis.accuracy import gather_overlaps
        from vot.region import Rectangle, Special, SpecialCode

        box = Rectangle(10, 10, 20, 20)
        unknown, initialization = Special(SpecialCode.UNKNOWN), Special(SpecialCode.INITIALIZATION)
        cases = {
            "from frame 0": ([initialization, box, box], [box, box, box]),
            "appears later": ([unknown, unknown, initialization, box, box], [unknown, unknown, box, box, box]),
        }

        for name, (trajectory, groundtruth) in cases.items():
            with self.subTest(name):
                scored, _ = gather_overlaps(trajectory, groundtruth, burnin=0, bounds=(100, 100))
                self.assertEqual(scored.tolist(), [0.0, 1.0, 1.0])
                skipped, _ = gather_overlaps(trajectory, groundtruth, burnin=1, bounds=(100, 100))
                self.assertEqual(skipped.tolist(), [1.0, 1.0])

    def test_gather_overlaps_scores_crashed_frames_as_zero(self):
        """In a one-pass experiment a crash at frame 3 of 6 leaves three frames
        unanswered; they count as zero overlap, so the tracker is not scored on the
        two good frames alone."""
        import numpy as np

        from vot.region import Rectangle, Region, Special, SpecialCode
        from vot.analysis.accuracy import _extend_crash_to_end, gather_overlaps

        box = Rectangle(0, 0, 10, 10)
        groundtruth: list[Region] = [box] * 6
        trajectory: list[Region] = [Special(SpecialCode.INITIALIZATION), box, box, Special(SpecialCode.CRASH),
                                    Special(SpecialCode.UNKNOWN), Special(SpecialCode.UNKNOWN)]

        ignored, frames = gather_overlaps(trajectory, groundtruth, burnin=1)
        self.assertEqual(frames, [1, 2])
        self.assertAlmostEqual(float(np.mean(ignored)), 1.0)

        scored, frames = gather_overlaps(_extend_crash_to_end(trajectory), groundtruth, burnin=1, score_crashes=True)
        self.assertEqual(frames, [1, 2, 3, 4, 5])
        self.assertAlmostEqual(float(np.mean(scored)), 2 / 5)

    def test_gather_overlaps_leaves_out_crashed_frames_without_groundtruth(self):
        """A lost frame is only scored where the object is annotated, and not inside
        the burn-in period."""
        from vot.region import Rectangle, Region, Special, SpecialCode
        from vot.analysis.accuracy import _extend_crash_to_end, gather_overlaps

        box = Rectangle(0, 0, 10, 10)
        groundtruth: list[Region] = [box, box, box, Special(SpecialCode.UNKNOWN), box]
        trajectory: list[Region] = [Special(SpecialCode.INITIALIZATION), Special(SpecialCode.CRASH),
                                    Special(SpecialCode.UNKNOWN), Special(SpecialCode.UNKNOWN),
                                    Special(SpecialCode.UNKNOWN)]

        _, frames = gather_overlaps(_extend_crash_to_end(trajectory), groundtruth, burnin=2, score_crashes=True)

        # Frame 1 is in the burn-in period, frame 3 has no groundtruth.
        self.assertEqual(frames, [2, 4])

    def test_crash_scoring_depends_on_the_experiment(self):
        """Only a one-pass experiment scores the frames lost to a crash; a supervised
        one reinitializes and counts the crash in the robustness measures."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle, Special, SpecialCode, is_special
        from vot.experiment.multirun import SupervisedExperiment, UnsupervisedExperiment
        from vot.analysis.accuracy import scored_regions

        regions = [Special(SpecialCode.INITIALIZATION), Rectangle(0, 0, 10, 10),
                   Special(SpecialCode.CRASH), Special(SpecialCode.UNKNOWN)]

        one_pass, score = scored_regions(MagicMock(spec=UnsupervisedExperiment), regions)
        self.assertTrue(score)
        self.assertTrue(is_special(one_pass[3], SpecialCode.CRASH))

        supervised, score = scored_regions(MagicMock(spec=SupervisedExperiment), regions)
        self.assertFalse(score)
        self.assertTrue(is_special(supervised[3], SpecialCode.UNKNOWN))

    def test_sequence_accuracy_counts_frames_lost_to_a_crash(self):
        """End to end: a tracker that is perfect for half of a one-pass sequence and
        then crashes has half the accuracy, and the lost frames survive tag filtering
        that removes the crash frame itself."""
        from unittest.mock import MagicMock

        from vot.region import Rectangle, Special, SpecialCode
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.analysis.accuracy import SequenceAccuracy

        box = Rectangle(0, 0, 10, 10)
        trajectory = self._make_trajectory(
            [Special(SpecialCode.INITIALIZATION)] + [box] * 4 + [Special(SpecialCode.CRASH)]
            + [Special(SpecialCode.UNKNOWN)] * 3)

        experiment = MagicMock(spec=UnsupervisedExperiment)
        experiment.gather.return_value = [trajectory]

        sequence = MagicMock()
        sequence.objects.return_value = ["object"]
        sequence.object.side_effect = lambda name: [box] * 9 if name == "object" else None
        sequence.size = (100, 100)
        sequence.tag_mask.return_value = None

        accuracy = SequenceAccuracy(burnin=1).subcompute(experiment, MagicMock(), sequence, [])[0]
        self.assertAlmostEqual(accuracy, 4 / 8)

        # A tag filter that drops the crash frame must not revive the frames after it.
        sequence.tag_mask.return_value = [True] * 5 + [False] + [True] * 3
        accuracy = SequenceAccuracy(burnin=1, filter_tag="tag").subcompute(experiment, MagicMock(), sequence, [])[0]
        self.assertAlmostEqual(accuracy, 4 / 7)

    @staticmethod
    def _results_experiment(identifier, present):
        """An experiment stub with one compatible analysis whose ``scan`` reports
        result files for the ``(tracker, sequence)`` names in ``present``."""
        from unittest.mock import MagicMock

        experiment = MagicMock()
        experiment.identifier = identifier
        experiment.compatible_analyses.return_value = [MagicMock()]
        experiment.scan.side_effect = lambda tracker, sequence: (
            True, ["file"] if (tracker.identifier, sequence.name) in present else [], None)
        return experiment

    @staticmethod
    def _named(names, attribute):
        from unittest.mock import MagicMock

        items = []
        for name in names:
            item = MagicMock()
            setattr(item, attribute, name)
            items.append(item)
        return items

    def test_require_results_lists_everything_that_is_missing(self):
        from vot.analysis import MissingResultsException, require_results

        trackers = self._named(["good", "bad"], "identifier")
        sequences = self._named(["a", "b", "c"], "name")
        present = {("good", "a"), ("good", "b"), ("good", "c"), ("bad", "b")}
        experiment = self._results_experiment("baseline", present)

        with self.assertRaises(MissingResultsException) as context:
            require_results([(experiment, sequences)], trackers)

        message = str(context.exception)
        self.assertIn("2 tracker/sequence pairs", message)
        self.assertIn("baseline / bad: 2 of 3 sequences (a, c)", message)
        self.assertNotIn("good", message)

    def test_require_results_passes_when_complete_or_not_analysed(self):
        from vot.analysis import require_results

        trackers = self._named(["good"], "identifier")
        sequences = self._named(["a", "b"], "name")

        require_results([(self._results_experiment("baseline", {("good", "a"), ("good", "b")}), sequences)], trackers)

        # An experiment without a compatible analysis is not analysed, so its results are not required.
        idle = self._results_experiment("idle", set())
        idle.compatible_analyses.return_value = []
        require_results([(idle, sequences)], trackers)

    def test_f_score_is_nan_where_precision_and_recall_are_zero(self):
        """A point of the curve with zero precision and recall has no F-score (0/0), as in
        the official toolkit, and the best F-score comes from the other points."""
        import math
        from unittest.mock import MagicMock

        from vot.analysis.longterm import FScoreCurve, PrecisionRecall
        from vot.utilities.data import Grid

        # Points are (recall, precision).
        curve = [(0.0, 1.0), (0.0, 0.0), (0.5, 0.5)]
        thresholds = [3.0, 2.0, 1.0]
        curves = Grid(1, 1)
        curves[0, 0] = (curve, thresholds)

        f_curve, _ = FScoreCurve().subcompute(MagicMock(), MagicMock(), [], [curves])

        self.assertEqual(f_curve[0], 0.0)
        self.assertTrue(math.isnan(f_curve[1]))
        self.assertAlmostEqual(f_curve[2], 0.5)

        scores = Grid(1, 1)
        scores[0, 0] = (f_curve, thresholds)
        precision, recall, f_score = PrecisionRecall().subcompute(MagicMock(), MagicMock(), [], [curves, scores])

        self.assertEqual((precision, recall, f_score), (0.5, 0.5, 0.5))


class TestFrameCounts(unittest.TestCase):
    """The long-term frame counts of :class:`vot.analysis.longterm.CountFrames`."""

    def test_the_threshold_decides_between_tracking_and_failure(self):
        from unittest.mock import MagicMock

        from vot.analysis.longterm import CountFrames
        from vot.experiment.multirun import MultiRunExperiment
        from vot.region import Rectangle

        groundtruth = [Rectangle(0, 0, 10, 10) for _ in range(3)]
        # Half of the target, an overlap of one third.
        prediction = [Rectangle(5, 0, 10, 10) for _ in range(3)]

        sequence = MagicMock()
        sequence.size = (20, 20)
        sequence.objects.return_value = ["object1"]
        sequence.object.side_effect = lambda oid, index=None: groundtruth if oid == "object1" else None
        sequence.tag_mask.return_value = None

        experiment = MagicMock(spec=MultiRunExperiment)
        experiment.gather.return_value = [Tests._make_trajectory(prediction)]

        counts = CountFrames().subcompute(experiment, MagicMock(), sequence, [])
        self.assertEqual(counts, ([(3, 0, 0, 0, 0)],))
        counts = CountFrames(threshold=0.5).subcompute(experiment, MagicMock(), sequence, [])
        self.assertEqual(counts, ([(0, 3, 0, 0, 0)],))


    def test_a_crash_earns_no_credit_where_the_target_is_absent(self):
        """The frames a crashed tracker never processed are not correct answers."""
        from unittest.mock import MagicMock

        from vot.analysis.longterm import CountFrames
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.region import Rectangle, Special, SpecialCode

        box, absent = Rectangle(0, 0, 10, 10), Rectangle(0, 0, 0, 0)
        groundtruth = [box, box, box, absent, absent, absent]
        # As the one-pass experiment stores a crash: one marker, then nothing.
        stored = [Special(SpecialCode.INITIALIZATION), box, Special(SpecialCode.CRASH)] + \
            [Special(SpecialCode.UNKNOWN)] * 3

        sequence = MagicMock()
        sequence.size = (20, 20)
        sequence.objects.return_value = ["object1"]
        sequence.object.side_effect = lambda oid, index=None: groundtruth if oid == "object1" else None
        sequence.tag_mask.return_value = None

        experiment = MagicMock(spec=UnsupervisedExperiment)
        experiment.gather.return_value = [Tests._make_trajectory(stored)]

        # tracking, failure, miss, hallucination, notice
        counts = CountFrames().subcompute(experiment, MagicMock(), sequence, [])
        self.assertEqual(counts, ([(1, 0, 2, 3, 0)],))

    def test_crash_frames_overlap_zero_in_precision_and_recall(self):
        import math
        from unittest.mock import MagicMock

        from vot.analysis.longterm import PrecisionRecallCurves
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        box, absent = Rectangle(0, 0, 10, 10), Rectangle(0, 0, 0, 0)
        groundtruth = [box, box, absent, absent]
        stored = Trajectory(4)
        stored.set(0, box, {"confidence": 1})
        stored.set(1, box, {"confidence": 1})
        stored.set(2, Special(SpecialCode.CRASH))

        sequence = MagicMock()
        sequence.size = (20, 20)
        sequence.groundtruth.return_value = groundtruth
        sequence.object.return_value = None

        experiment = MagicMock(spec=UnsupervisedExperiment)
        experiment.gather.return_value = [stored]

        curves, _ = PrecisionRecallCurves().subcompute(experiment, MagicMock(), sequence,
                                                        [{(0, 0): ([-math.inf],)}])
        # Two correct frames and two lost ones, of four annotated.
        self.assertEqual(curves, [(0.5, 0.5)])

    def test_unknown_answers_are_left_out_with_ignore_unknown(self):
        import math
        from unittest.mock import MagicMock

        from vot.analysis.longterm import PrecisionRecallCurves
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        box = Rectangle(0, 0, 10, 10)
        groundtruth = [box, box, Special(SpecialCode.UNKNOWN), box]
        # No answer in the last two frames: the target is absent, then lost.
        stored = Trajectory(4)
        stored.set(0, box, {"confidence": 1})
        stored.set(1, box, {"confidence": 1})

        sequence = MagicMock()
        sequence.size = (20, 20)
        sequence.groundtruth.return_value = groundtruth
        sequence.object.return_value = None

        experiment = MagicMock(spec=UnsupervisedExperiment)
        experiment.gather.return_value = [stored]
        thresholds = [{(0, 0): ([-math.inf],)}]

        ignored, _ = PrecisionRecallCurves().subcompute(experiment, MagicMock(), sequence, thresholds)
        self.assertEqual(ignored, [(1.0, 2 / 3)])

        # Counted, the absent frame adds a full overlap to the recall.
        counted, _ = PrecisionRecallCurves(ignore_unknown=False).subcompute(experiment, MagicMock(), sequence, thresholds)
        self.assertEqual(counted, [(0.75, 1.0)])


class TestFScoreCurve(unittest.TestCase):
    """:class:`vot.analysis.longterm.FScoreCurve` weighs recall by ``beta``."""

    def test_beta_weighs_recall(self):
        from unittest.mock import MagicMock

        from vot.analysis.longterm import FScoreCurve
        from vot.utilities.data import Grid

        # One point of the precision/recall curve: recall 0.5, precision 1.
        curve = Grid(1, 1)
        curve[0, 0] = ([(0.5, 1.0)], [0.0])

        f_curve, _ = FScoreCurve(beta=2).subcompute(MagicMock(), MagicMock(), [], [curve])
        # F2 = 5 * P * R / (4 * P + R)
        self.assertAlmostEqual(f_curve[0], 5 * 1.0 * 0.5 / (4 * 1.0 + 0.5))


class TestPointAccuracy(unittest.TestCase):
    """:class:`vot.analysis.point.PointAccuracy` on a one-pass point trajectory."""

    def test_the_frames_lost_to_a_crash_are_misses(self):
        from unittest.mock import MagicMock

        from vot.analysis.point import PointAccuracy
        from vot.experiment.multirun import UnsupervisedExperiment
        from vot.region import Point, Special, SpecialCode

        groundtruth = [Point(10, 10) for _ in range(6)]
        # As a one-pass run stores a crash on frame 3: the rest of the sequence is unknown.
        regions = [Special(SpecialCode.INITIALIZATION), Point(10, 10), Point(10, 10),
                   Special(SpecialCode.CRASH), Special(SpecialCode.UNKNOWN), Special(SpecialCode.UNKNOWN)]

        sequence = MagicMock()
        sequence.__len__.return_value = len(groundtruth)
        sequence.size = (256, 256)
        sequence.objects.return_value = ["object"]
        sequence.frame.side_effect = lambda index: MagicMock(object=lambda oid: groundtruth[index])

        experiment = MagicMock(spec=UnsupervisedExperiment)
        experiment.gather.return_value = [Tests._make_trajectory(regions)]

        score = PointAccuracy().subcompute(experiment, MagicMock(), sequence, [])
        # Frame 1 is skipped as the query frame, frame 2 is on the point and frames 3 to 5
        # are lost.
        self.assertEqual(score, (0.25,) * 6 + (4,))


class TestFailureStates(unittest.TestCase):
    """Failures, crashes and tracked frames by the state of the target."""

    def test_target_state_gives_diagonal_and_recent_largest_shift(self):
        import numpy as np

        from vot.analysis.failurestates import TargetState
        from vot.region import Rectangle, Special, SpecialCode

        # 3 x 4 box (diagonal 5): jumps by its diagonal, leaves the view, comes back twice the size.
        groundtruth = [Rectangle(0, 0, 3, 4), Rectangle(0, 0, 3, 4), Rectangle(5, 0, 3, 4), Rectangle(5, 0, 3, 4),
                       Rectangle(5, 0, 3, 4), Special(SpecialCode.UNKNOWN), Rectangle(100, 100, 6, 8), None]
        state = TargetState.of(groundtruth, 2)

        np.testing.assert_allclose(state.diagonal, [5, 5, 5, 5, 5, np.nan, 10, np.nan])
        # The jump stays the largest shift for two frames. Shifts across a frame without the
        # target are unknown.
        np.testing.assert_allclose(state.motion, [np.nan, 0, 1, 1, 0, 0, np.nan, np.nan])

        # As bins: sizes below and from 8 px, shifts below and from half a diagonal.
        targets = state.binned([8], [0.5])
        self.assertEqual([target.visible for target in targets], [True] * 5 + [False, True, False])
        self.assertEqual([target.moving for target in targets], [False, True, True, True, True, False, False, False])
        self.assertEqual([target.size for target in targets if target.visible], [0, 0, 0, 0, 0, 1])
        self.assertEqual([target.motion for target in targets if target.moving], [0, 1, 1, 0])

    def test_balanced_edges_put_the_same_number_of_frames_into_every_bin(self):
        import numpy as np

        from vot.analysis.failurestates import StateEdges, TargetState

        nan = np.nan
        targets = [TargetState(np.array([1.0, 2.0, 3.0, nan]), np.array([nan, 0.0, 0.5, 9.0])),
                   TargetState(np.array([4.0, 5.0, 6.0, 7.0, 8.0]), np.array([0.0, 0.0, 0.5, 1.0, 1.0]))]

        edges = StateEdges.balanced(targets, sizes=4, motions=2)
        # Eight visible frames, two per size bin; edges fall between the values.
        self.assertEqual(edges.size, [2.8, 4.5, 6.2])
        self.assertEqual(np.histogram([1, 2, 3, 4, 5, 6, 7, 8], bins=[0] + edges.size + [np.inf])[0].tolist(), [2, 2, 2, 2])
        # The motion of a frame without the target does not count; the median of the rest is 0.5.
        self.assertEqual(edges.motion, [0.5])

        # Repeated values give fewer edges, edges at zero are left out, no targets give none.
        still = [TargetState(np.array([5.0] * 6), np.array([0.0] * 6))]
        self.assertEqual(StateEdges.balanced(still, sizes=4, motions=4), StateEdges([5.0], []))
        self.assertEqual(StateEdges.balanced([], sizes=4, motions=4), StateEdges([], []))

    def test_edges_have_to_be_given(self):
        from attributee import AttributeException

        from vot.analysis.failurestates import FailureStates

        with self.assertRaises(AttributeException):
            FailureStates()

    @staticmethod
    def _sequence(groundtruth):
        from unittest.mock import MagicMock

        sequence = MagicMock()
        sequence.objects.return_value = ["target"]
        sequence.object.side_effect = lambda _object, frame: groundtruth[frame]
        sequence.__len__ = lambda self: len(groundtruth)
        return sequence

    @staticmethod
    def _states(trajectories, groundtruth, **settings):
        from unittest.mock import MagicMock

        from vot.analysis.failurestates import FailureStates
        from vot.experiment.multirun import SupervisedExperiment

        settings = {"size_bins": [10], "motion_bins": [0.5], **settings}
        experiment = MagicMock(spec=SupervisedExperiment)
        experiment.gather.return_value = trajectories
        return FailureStates(**settings).subcompute(experiment, MagicMock(), TestFailureStates._sequence(groundtruth), [])

    @staticmethod
    def _run():
        """A run covering every case: a failure on a small fast target, a crash while starting,
        a crash during tracking, a failure out of view and a stray failure marker."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        small, moved, large = Rectangle(0, 0, 3, 4), Rectangle(5, 0, 3, 4), Rectangle(100, 100, 30, 40)
        groundtruth = [small, small, moved, moved, moved, large, large, large, large,
                       Special(SpecialCode.UNKNOWN), Special(SpecialCode.UNKNOWN), None]
        regions = [Special(SpecialCode.INITIALIZATION),   # 0  started on the small target
                   small,                                  # 1  tracked, still
                   moved,                                  # 2  tracked, target just jumped
                   Special(SpecialCode.FAILURE),           # 3  lost the small, fast target
                   Special(SpecialCode.UNKNOWN),           # 4
                   Special(SpecialCode.CRASH),             # 5  crashed while starting on the large target
                   Special(SpecialCode.INITIALIZATION),    # 6  started on the large target
                   large,                                  # 7  tracked
                   Special(SpecialCode.CRASH),             # 8  crashed during tracking
                   Special(SpecialCode.INITIALIZATION),    # 9  started with the target out of view
                   Special(SpecialCode.FAILURE),           # 10 failed with the target out of view
                   Special(SpecialCode.FAILURE)]           # 11 marker outside a run: not a counted failure
        trajectory = Trajectory(len(regions))
        for frame, region in enumerate(regions):
            trajectory.set(frame, region)
        return trajectory, groundtruth

    def test_edges_that_do_not_increase_are_refused(self):
        trajectory, groundtruth = self._run()
        with self.assertRaises(ValueError):
            self._states([trajectory], groundtruth, size_bins=[20, 10], motion_bins=[0.5])

    def test_counts_are_attributed_to_the_state_of_the_frame(self):
        trajectory, groundtruth = self._run()
        result = self._states([trajectory], groundtruth, size_bins=[10], motion_bins=[0.5], window=2)
        (tracked_size, failed_size, started_size, crashed_size, tracked_motion, failed_motion,
         tracked_both, failed_both, totals, length) = result

        self.assertEqual(length, 12)
        # Bins: sizes below and from 10 px, shifts below and from half a diagonal.
        self.assertEqual(tracked_size, [2, 1])
        self.assertEqual(failed_size, [1, 0])
        self.assertEqual(started_size, [1, 1])       # the start out of view has no size
        self.assertEqual(crashed_size, [0, 1])       # only the crash while starting
        self.assertEqual(tracked_motion, [2, 1])
        self.assertEqual(failed_motion, [0, 1])
        self.assertEqual(tracked_both, [[1, 1], [1, 0]])
        self.assertEqual(failed_both, [[0, 1], [0, 0]])
        # failures, of which with the target out of view, crashes, of which during tracking, tracked frames
        self.assertEqual(totals, [2, 1, 2, 1, 3])
        # Same as the trajectory's own counts.
        self.assertEqual(totals[0], len(trajectory.failures()))
        self.assertEqual(totals[2], len(trajectory.crashes()))

    def test_counts_are_averaged_over_repetitions(self):
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker.results import Trajectory

        trajectory, groundtruth = self._run()
        clean = Trajectory(len(groundtruth))
        clean.set(0, Special(SpecialCode.INITIALIZATION))
        for frame in range(1, len(groundtruth)):
            clean.set(frame, Rectangle(0, 0, 3, 4))

        once = self._states([trajectory], groundtruth, size_bins=[10], motion_bins=[0.5], window=2)
        twice = self._states([trajectory, trajectory], groundtruth, size_bins=[10], motion_bins=[0.5], window=2)
        mixed = self._states([trajectory, clean], groundtruth, size_bins=[10], motion_bins=[0.5], window=2)

        self.assertEqual(once, twice)
        # The clean repetition tracks all 8 frames that show the target.
        self.assertEqual(mixed[1], [0.5, 0])
        self.assertEqual(mixed[8], [1.0, 0.5, 1.0, 0.5, (3 + 8) / 2])

    def test_counts_convert_back_from_a_result_and_add_up(self):
        from vot.analysis.failurestates import StateCounts

        trajectory, groundtruth = self._run()
        result = self._states([trajectory], groundtruth, size_bins=[10], motion_bins=[0.5], window=2)

        counts = StateCounts.from_result(result)
        self.assertEqual(counts.result(result[9]), result)
        self.assertEqual((counts.failures, counts.unseen_failures, counts.crashes, counts.tracking_crashes), (2, 1, 2, 1))
        self.assertEqual(counts.start_attempts.tolist(), [1, 2])

        # Twice the sequence, and one without results.
        total = StateCounts.summed([result, None, result], 2, 2)
        self.assertEqual(total.tracked_size.tolist(), [4, 2])
        self.assertEqual(total.failed_both.tolist(), [[0, 2], [0, 0]])
        self.assertEqual((total.failures, total.tracked), (4, 6))

    def test_missing_results_are_reported(self):
        from vot.analysis import MissingResultsException

        _, groundtruth = self._run()
        with self.assertRaises(MissingResultsException):
            self._states([], groundtruth)

    def test_bins_follow_the_edges(self):
        trajectory, groundtruth = self._run()
        result = self._states([trajectory], groundtruth, size_bins=[4, 6, 8, 10, 12, 16, 20, 28, 40, 60],
                              motion_bins=[0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
        # Ten size edges and six motion edges cut eleven and seven bins.
        self.assertEqual((len(result[0]), len(result[4])), (11, 7))
        self.assertEqual((len(result[6]), len(result[6][0])), (11, 7))
        # Diagonal 5 falls into bin 4-6, diagonal 50 into 40-60.
        self.assertEqual([index for index, value in enumerate(result[0]) if value], [1, 9])


def _named(spec, **fields) -> typing.Any:
    """A stand-in for a tracker, a sequence or an experiment with the given fields."""
    from unittest.mock import MagicMock

    mock = MagicMock(spec=spec)
    for name, value in fields.items():
        setattr(mock, name, value)
    return mock


def _toy_analyses() -> typing.Any:
    """Small analyses over sequences that only have a ``weight``."""
    from vot.analysis import SeparableAnalysis, SequenceAggregator, SequenceSeparableAnalysis, TrackerSeparableAnalysis

    class Toy:
        def compatible(self, experiment):
            return True

        def describe(self):
            return (None,)

        @property
        def _title_default(self):
            return type(self).__name__

    class Weight(Toy, SeparableAnalysis):
        """Per tracker and sequence."""
        def subcompute(self, experiment, tracker: typing.Any, sequence: typing.Any, dependencies):
            return (tracker.reference, sequence.weight)

    class TotalWeight(Toy, SequenceAggregator):
        """Per tracker, over all sequences."""
        def dependencies(self):
            return (Weight(),)

        def aggregate(self, sequences, results: typing.Any):
            return (sum(weight for _, weight in results),)

    class Share(Toy, SeparableAnalysis):
        """Per tracker and sequence, but of a total over all sequences."""
        def dependencies(self):
            return (TotalWeight(),)

        def subcompute(self, experiment, tracker: typing.Any, sequence: typing.Any, dependencies):
            return (sequence.weight / dependencies[0][0, 0][0],)

    class Heaviest(Toy, TrackerSeparableAnalysis):
        """Per tracker."""
        def subcompute(self, experiment, tracker: typing.Any, sequence: typing.Any, dependencies):
            return (tracker.reference, max(item.weight for item in sequence))

    class Trackers(Toy, SequenceSeparableAnalysis):
        """Per sequence."""
        def subcompute(self, experiment, tracker: typing.Any, sequence: typing.Any, dependencies):
            return ([item.reference for item in tracker], sequence.weight)

    class HeaviestPerSequence(Toy, TrackerSeparableAnalysis):
        """Per tracker, from results that are per sequence over all trackers."""
        def dependencies(self):
            return (Trackers(),)

        def subcompute(self, experiment, tracker: typing.Any, sequence: typing.Any, dependencies):
            return (tracker.reference, [cell for cell in dependencies[0]])

    return Weight, TotalWeight, Share, Heaviest, Trackers, HeaviestPerSequence


class TestMultiStartRuns(unittest.TestCase):
    """The runs of the multistart experiment, as they are stored and as the analyses read them."""

    #: Settings of the analyses: a run fails after three frames at an overlap of 0.1 or less.
    SETTINGS = {"grace": 3, "threshold": 0.1}

    def setUp(self):
        import tempfile
        from unittest.mock import MagicMock

        from vot.experiment.multistart import MultiStartExperiment
        from vot.workspace.storage import LocalStorage

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.experiment = MultiStartExperiment("multistart", LocalStorage(directory.name))
        self.tracker = MagicMock(storage=None, reference="tracker")

    @staticmethod
    def _sequence(length: int, anchors: dict[int, int], unknown: tuple[int, ...] = ()) -> typing.Any:
        """A box that moves 20 pixels per frame, so a run read in the wrong order misses it.
        ``anchors`` maps frames to anchor values; frames in ``unknown`` have no groundtruth."""
        import numpy as np

        from vot.dataset import InMemorySequence
        from vot.region import Rectangle, Special, SpecialCode

        sequence = InMemorySequence("runs", ["color"])
        image = np.zeros((20, 20 * length, 3), dtype=np.uint8)
        for frame in range(length):
            region = Special(SpecialCode.UNKNOWN) if frame in unknown else Rectangle(20 * frame, 0, 10, 10)
            sequence.append({"color": image}, region, values={"anchor": anchors.get(frame, 0)})
        return sequence

    def _store(self, sequence, anchor: int, reverse: bool = False, misses: tuple[int, ...] = ()) -> None:
        """Stores the run from an anchor. It follows the box, except in the frames of the
        run (counted from the anchor) in ``misses``."""
        from vot.region import Rectangle, Special, SpecialCode
        from vot.tracker import Trajectory

        frames = range(anchor, -1, -1) if reverse else range(anchor, len(sequence))
        trajectory = Trajectory(len(frames))
        trajectory.set(0, Special(SpecialCode.INITIALIZATION))
        for step, frame in enumerate(frames[1:], start=1):
            trajectory.set(step, Rectangle(20 * frame, 10 if step in misses else 0, 10, 10))
        trajectory.write(self.experiment.results(self.tracker, sequence), "runs_%08d" % anchor)

    def _success(self, sequence) -> list[float]:
        """The share of every run before it failed."""
        from vot.analysis.multistart import MultiStartFragments

        success, _ = MultiStartFragments(**self.SETTINGS).subcompute(self.experiment, self.tracker, sequence, [])
        return [value for _, value in success]

    def _accuracy_robustness(self, sequence) -> tuple:
        from vot.analysis.multistart import AccuracyRobustness

        return AccuracyRobustness(**self.SETTINGS).subcompute(self.experiment, self.tracker, sequence, [])

    def test_spans_go_forward_then_backward(self):
        sequence = self._sequence(10, {2: 1, 7: -1, 4: 1})
        spans = self.experiment.spans(sequence)

        self.assertEqual([(span.anchor, span.reverse, span.name) for span in spans],
                         [(2, False, "runs_00000002"), (4, False, "runs_00000004"), (7, True, "runs_00000007")])

        forward, backward = spans[1].proxy(sequence), spans[2].proxy(sequence)
        self.assertEqual((len(forward), len(backward)), (6, 8))
        self.assertEqual(forward.groundtruth(1), sequence.groundtruth(5))
        self.assertEqual(backward.groundtruth(1), sequence.groundtruth(6))

    def test_a_sequence_without_anchors_has_no_spans(self):
        sequence = self._sequence(5, {})

        self.assertEqual(self.experiment.spans(sequence), [])
        with self.assertRaises(RuntimeError):
            self.experiment.validated_spans(sequence)

    def test_a_dip_shorter_than_grace_is_no_failure(self):
        sequence = self._sequence(16, {0: 1})
        self._store(sequence, 0, misses=(5, 6))

        self.assertEqual(self._success(sequence), [1.0])

    def test_a_dip_of_grace_frames_fails_at_its_first_frame(self):
        sequence = self._sequence(16, {0: 1})
        self._store(sequence, 0, misses=(5, 6, 7))

        self.assertEqual(self._success(sequence), [5 / 16])
        self.assertEqual(self._accuracy_robustness(sequence)[3], 5)

    def test_the_anchor_frame_counts_with_overlap_zero(self):
        """See ``docs/details/limitations.rst``: the accuracy includes the anchor frame,
        and two misses after it make three frames in a row."""
        sequence = self._sequence(16, {0: 1, 8: 1})
        self._store(sequence, 0)
        self._store(sequence, 8, misses=(1, 2))

        self.assertEqual(self._success(sequence), [1.0, 0.0])
        accuracy, robustness, _, tracked, _ = self._accuracy_robustness(sequence)
        self.assertEqual((accuracy, robustness, tracked), (15 / 16, 16 / 24, 16))

    def test_a_frame_without_groundtruth_ends_a_dip(self):
        sequence = self._sequence(16, {0: 1}, unknown=(6,))
        self._store(sequence, 0, misses=(5, 6, 7))

        self.assertEqual(self._success(sequence), [1.0])

    def test_a_backward_run_is_read_from_its_anchor_down(self):
        sequence = self._sequence(12, {6: -1, 9: -1})
        self._store(sequence, 6, reverse=True, misses=(2, 3, 4))
        self._store(sequence, 9, reverse=True)

        self.assertEqual(self._success(sequence), [2 / 7, 1.0])
        self.assertEqual(self._accuracy_robustness(sequence)[3], 2 + 10)

    def test_runs_without_anchors_or_results_are_refused(self):
        from vot.analysis import MissingResultsException

        with self.assertRaises(RuntimeError):
            self._success(self._sequence(5, {}))

        sequence = self._sequence(16, {0: 1, 8: 1})
        self._store(sequence, 0)
        with self.assertRaises(MissingResultsException):
            self._success(sequence)

    def test_a_run_has_failed_if_it_ended_early(self):
        from vot.analysis.multistart import AnchorRun

        self.assertFalse(AnchorRun(anchor=0, length=3, overlaps=[0.0, 1.0, 1.0], progress=3).failed)
        self.assertTrue(AnchorRun(anchor=0, length=3, overlaps=[0.0, 1.0, 0.0], progress=2).failed)


class TestSeparableAnalysis(unittest.TestCase):
    """Splitting an analysis into parts and putting their results back together."""

    def setUp(self):
        from vot.dataset import Sequence
        from vot.experiment import Experiment
        from vot.tracker import Tracker

        self.experiment = _named(Experiment, identifier="exp")
        self.trackers = [_named(Tracker, reference="t0"), _named(Tracker, reference="t1")]
        self.sequences = [_named(Sequence, name=name, weight=weight) for name, weight in (("a", 1.0), ("b", 3.0), ("c", 4.0))]

    def test_parts_follow_the_axes(self):
        Weight, _, _, Heaviest, Trackers, _ = _toy_analyses()

        def cells(analysis):
            return [(part.tid, part.sid) for part in analysis.separate(self.trackers, self.sequences)]

        self.assertEqual(cells(Weight()), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
        self.assertEqual(cells(Heaviest()), [(0, None), (1, None)])
        self.assertEqual(cells(Trackers()), [(None, 0), (None, 1), (None, 2)])

        whole = Heaviest().separate(self.trackers, self.sequences)[1]
        self.assertEqual((whole.trackers, whole.sequences), ([self.trackers[1]], self.sequences))

    def test_results_land_in_the_cells_of_their_parts(self):
        Weight, _, _, Heaviest, Trackers, _ = _toy_analyses()

        both = Weight().compute(self.experiment, self.trackers, self.sequences, [])
        self.assertEqual(both.size(), (2, 3))
        self.assertEqual(both[1, 2], ("t1", 4.0))
        self.assertEqual(both[0, 1], ("t0", 3.0))

        per_tracker = Heaviest().compute(self.experiment, self.trackers, self.sequences, [])
        self.assertEqual(per_tracker.size(), (2, 1))
        self.assertEqual(per_tracker[1, 0], ("t1", 4.0))

        per_sequence = Trackers().compute(self.experiment, self.trackers, self.sequences, [])
        self.assertEqual(per_sequence.size(), (1, 3))
        self.assertEqual(per_sequence[0, 1], (["t0", "t1"], 3.0))

    def test_join_needs_a_result_for_every_part(self):
        from vot.utilities.data import Grid

        Weight, _, _, _, _, _ = _toy_analyses()
        with self.assertRaises(ValueError):
            Weight().join(self.trackers, self.sequences, [Grid.scalar((0,))])

    def test_part_gets_its_share_of_a_dependency(self):
        from vot.analysis import SeparableAnalysis
        from vot.utilities.data import Grid

        Weight, TotalWeight, _, Heaviest, Trackers, _ = _toy_analyses()

        both, per_tracker, per_sequence = Grid(2, 3), Grid(2, 1), Grid(1, 3)
        for position in range(6):
            both[position // 3, position % 3] = position
        for tracker in range(2):
            per_tracker[tracker, 0] = both[tracker, 0]
        for sequence in range(3):
            per_sequence[0, sequence] = both[0, sequence]

        def share(meta, data, tracker, sequence):
            return list(SeparableAnalysis.select(meta, data, tracker, sequence))

        # Of results per tracker and sequence: a cell, the row of a tracker, the column of a sequence.
        self.assertEqual(share(Weight(), both, 1, 2), [5])
        self.assertEqual(share(Weight(), both, 1, None), [3, 4, 5])
        self.assertEqual(share(Weight(), both, None, 2), [2, 5])
        # Of results along one axis: the own one, or all if the part covers that axis.
        self.assertEqual(share(Heaviest(), per_tracker, 1, 2), [3])
        self.assertEqual(share(Heaviest(), per_tracker, None, 2), [0, 3])
        self.assertEqual(share(Trackers(), per_sequence, 1, 2), [2])
        self.assertEqual(share(Trackers(), per_sequence, 1, None), [0, 1, 2])

    def test_aggregator_is_computed_per_tracker_from_its_row(self):
        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor, Axes, TrackerSeparableAnalysis

        Weight, TotalWeight, _, _, _, _ = _toy_analyses()
        analysis = TotalWeight()

        self.assertIsInstance(analysis, TrackerSeparableAnalysis)
        self.assertEqual(analysis.axes, Axes.TRACKERS)
        self.assertEqual([(part.tid, part.sid) for part in analysis.separate(self.trackers, self.sequences)],
                         [(0, None), (1, None)])

        # Directly, and through the processor: every tracker sums all three sequences.
        weights = Weight().compute(self.experiment, self.trackers, self.sequences, [])
        direct = analysis.compute(self.experiment, self.trackers, self.sequences, [weights])

        with AnalysisProcessor(cache=LRUCache(100)):
            processed = analysis.run(self.experiment, self.trackers, self.sequences)

        for result in (direct, processed):
            self.assertEqual(result.size(), (2, 1))
            self.assertEqual([result[0, 0], result[1, 0]], [(8.0,), (8.0,)])

    def test_aggregator_needs_one_dependency_per_tracker_and_sequence(self):
        from vot.analysis import SequenceAggregator

        _, TotalWeight, _, Heaviest, _, _ = _toy_analyses()

        class OfPerTracker(TotalWeight):
            def dependencies(self):
                return (Heaviest(),)

        class OfNothing(TotalWeight):
            def dependencies(self):
                return ()

        for broken in (OfPerTracker, OfNothing):
            self.assertTrue(issubclass(broken, SequenceAggregator))
            with self.assertRaises(ValueError):
                broken()

    def test_dependency_along_another_axis_is_used_whole(self):
        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor, Axes
        from vot.analysis.processor import shared_scope

        _, _, _, _, _, HeaviestPerSequence = _toy_analyses()
        analysis = HeaviestPerSequence()

        # Results per sequence are over all trackers, so a part depends on all of them.
        self.assertEqual(analysis.independent, Axes.NONE)
        self.assertEqual(shared_scope(analysis, self.trackers, self.sequences), [{"trackers": self.trackers}])

        with AnalysisProcessor(cache=LRUCache(100)):
            result = analysis.run(self.experiment, self.trackers, self.sequences)

        reference, per_sequence = result[1, 0]
        self.assertEqual(reference, "t1")
        self.assertEqual([weight for _, weight in per_sequence], [1.0, 3.0, 4.0])

    def test_independent_axes_follow_the_dependencies(self):
        from vot.analysis import Axes
        from vot.analysis.longterm import PrecisionRecallCurves
        from vot.analysis.supervised import AccuracyRobustness

        Weight, TotalWeight, Share, Heaviest, Trackers, _ = _toy_analyses()

        self.assertEqual(Weight().independent, Axes.BOTH)
        self.assertEqual(Heaviest().independent, Axes.TRACKERS)
        self.assertEqual(Trackers().independent, Axes.SEQUENCES)
        self.assertEqual(TotalWeight().independent, Axes.TRACKERS)
        # A share of a total over all sequences depends on all of them.
        self.assertEqual(Share().independent, Axes.TRACKERS)

        self.assertEqual(AccuracyRobustness().independent, Axes.BOTH)
        # The thresholds of the curves are taken over all sequences of a tracker.
        self.assertEqual(PrecisionRecallCurves().independent, Axes.TRACKERS)

    def test_cached_part_is_not_reused_among_other_sequences(self):
        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor

        _, _, Share, _, _, _ = _toy_analyses()
        first, second = self.sequences[0], self.sequences[1]
        cache = LRUCache(100)

        def share_of_first(sequences):
            with AnalysisProcessor(cache=cache):
                return Share().run(self.experiment, self.trackers[:1], sequences)[0, 0][0]

        self.assertEqual(share_of_first([first, second]), 0.25)
        self.assertEqual(share_of_first([first]), 1.0)
        # The same sequences again are served from the cache.
        size = len(cache)
        self.assertEqual(share_of_first([first, second]), 0.25)
        self.assertEqual(len(cache), size)

    def test_an_unreadable_cache_file_is_computed_again(self):
        import os
        import tempfile

        from vot.analysis import AnalysisProcessor
        from vot.workspace.storage import Cache, LocalStorage

        _, _, Share, _, _, _ = _toy_analyses()

        with tempfile.TemporaryDirectory() as folder:
            def share() -> float:
                with AnalysisProcessor(cache=Cache(LocalStorage(folder))):
                    return Share().run(self.experiment, self.trackers[:1], self.sequences[:2])[0, 0][0]

            self.assertEqual(share(), 0.25)
            # Every stored result cut short, as by an interrupted run.
            files = [os.path.join(root, name) for root, _, names in os.walk(folder) for name in names]
            self.assertTrue(files)
            for path in files:
                with open(path, "r+b") as handle:
                    handle.truncate(3)

            self.assertEqual(share(), 0.25)

    def test_a_result_that_cannot_be_stored_is_still_delivered(self):
        """A failed write to the cache (a full disk) does not leave the analysis waiting."""
        import tempfile
        import threading

        from vot.analysis import AnalysisProcessor
        from vot.workspace.storage import Cache, LocalStorage

        _, _, Share, _, _, _ = _toy_analyses()

        class FullDisk(Cache):
            def __setitem__(self, key: typing.Any, value: typing.Any) -> None:
                raise OSError(28, "No space left on device")

        outcome: list[float] = []

        with tempfile.TemporaryDirectory() as folder:
            def share() -> None:
                with AnalysisProcessor(cache=FullDisk(LocalStorage(folder))):
                    outcome.append(Share().run(self.experiment, self.trackers[:1], self.sequences[:2])[0, 0][0])

            worker = threading.Thread(target=share, daemon=True)
            worker.start()
            worker.join(60)

        self.assertEqual(outcome, [0.25])

    def test_an_analysis_of_no_sequences_ends(self):
        """Without sequences there are no parts to wait for; the join still gets its argument."""
        import threading

        from cachetools import LRUCache

        from vot.analysis import AnalysisProcessor

        Weight, _, _, _, _, _ = _toy_analyses()
        outcome: list[typing.Any] = []

        def analyse() -> None:
            with AnalysisProcessor(cache=LRUCache(100)):
                try:
                    outcome.append(Weight().run(self.experiment, self.trackers, []).size())
                except Exception as error:
                    outcome.append(error)

        worker = threading.Thread(target=analyse, daemon=True)
        worker.start()
        worker.join(60)

        self.assertEqual(outcome, [(2, 0)])

    def test_experiments_without_sequences_are_left_out(self):
        from vot import ToolkitException
        from vot.analysis import with_sequences
        from vot.experiment import Experiment

        other = _named(Experiment, identifier="other")

        with self.assertLogs("vot", level="WARNING") as logs:
            kept = with_sequences([(self.experiment, self.sequences), (other, [])])

        self.assertEqual(kept, [(self.experiment, self.sequences)])
        self.assertIn("other", logs.output[0])
        self.assertEqual(with_sequences([]), [])

        with self.assertLogs("vot", level="WARNING"), self.assertRaises(ToolkitException):
            with_sequences([(self.experiment, []), (other, [])])

    def test_part_keys_of_standalone_analyses_hold_no_scope(self):
        from vot.analysis.processor import shared_scope

        Weight, _, Share, Heaviest, _, _ = _toy_analyses()

        self.assertEqual(shared_scope(Weight(), self.trackers, self.sequences), [])
        self.assertEqual(shared_scope(Heaviest(), self.trackers, self.sequences), [])
        self.assertEqual(shared_scope(Share(), self.trackers, self.sequences), [{"sequences": self.sequences}])
