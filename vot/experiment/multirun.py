"""Multi-run experiments.

This module contains the implementation of multi-run experiments. Multi-run experiments
are used to run a tracker multiple times on the same sequence.
"""
import glob
import logging
from typing import Callable, Literal, overload

from attributee import Boolean, Integer, Float, List, String

from vot.experiment import Experiment
from vot.tracker import (Tracker, Trajectory, FrameObjects, ObjectQuery, ObjectStatus, OnlineTrackerRuntime,
                         Results, RunResult, TrackerException, TrackerRuntime)
from vot.dataset import Sequence
from vot.region import Special, SpecialCode, calculate_overlap, is_special
from vot.dataset.proxy import FrameMapSequence

logger = logging.getLogger("vot")

class MultiRunExperiment(Experiment):
    """Base class for multi-run experiments.

    Multi-run experiments run a tracker ``repetitions`` times on the same sequence.

    With ``early_stop`` (the default) a sequence is not repeated further once
    :data:`_EARLY_STOP_RUNS` stored repetitions are identical, so a deterministic tracker
    is stored with 3 runs and a stochastic one with all ``repetitions``. An early-stopped
    sequence counts as complete.
    """

    repetitions = Integer(val_min=1, default=1)
    early_stop = Boolean(default=True)

    #: Identical stored repetitions after which a tracker is taken to be deterministic.
    _EARLY_STOP_RUNS = 3

    def _can_stop(self, tracker: Tracker, sequence: Sequence, runs: int | None = None) -> bool:
        """Check whether the experiment can be stopped early.

        True once at least :data:`_EARLY_STOP_RUNS` repetitions are stored for every object
        and they all agree.

        :param tracker: The tracker to be checked.
        :param sequence: The sequence to be checked.
        :param runs: Only the first this many repetitions count: an evaluation with
            ``force`` has rewritten those, while the stored runs after them are old.

        :returns: True if the experiment can be stopped early, False otherwise."""
        if not self.early_stop:
            return False

        for o in sequence.objects():

            stored = self.gather(tracker, sequence, objects=[o], pad=True)[:runs]
            trajectories = [trajectory for trajectory in stored if trajectory is not None]
            if len(trajectories) < self._EARLY_STOP_RUNS:
                return False

            for trajectory in trajectories[1:]:
                if not trajectory.equals(trajectories[0]):
                    return False

        return True

    def _check_multiobject(self, sequence: Sequence) -> bool:
        """Whether ``sequence`` has multiple objects, asserting the experiment allows it."""
        multiobject = len(sequence.objects()) > 1
        assert self._multiobject or not multiobject
        return multiobject

    @staticmethod
    def _result_name(sequence: Sequence, object_id: str, repetition: int, multiobject: bool) -> str:
        """Name of the stored result file for one object/repetition."""
        if multiobject:
            return f"{sequence.name}_{object_id}_{repetition:03d}"
        return f"{sequence.name}_{repetition:03d}"

    def scan(self, tracker: Tracker, sequence: Sequence) -> tuple[bool, list[str], Results]:
        """Scan the results of the experiment for the given tracker and sequence.

        :param tracker: The tracker to be scanned.
        :type tracker: Tracker
        :param sequence: The sequence to be scanned.
        :type sequence: Sequence

        :returns: A tuple containing three elements. The first element is a boolean indicating whether the experiment is complete. The second element is a list of files that are present. The third element is the results object.
        :rtype: [tuple]"""
        
        results = self.results(tracker, sequence)

        files: list[str] = []
        complete = True
        multiobject = self._check_multiobject(sequence)

        for o in sequence.objects():
            for i in range(1, self.repetitions+1):
                name = self._result_name(sequence, o, i, multiobject)
                if Trajectory.exists(results, name):
                    files.extend(Trajectory.gather(results, name))
                elif self._can_stop(tracker, sequence):
                    break
                else:
                    complete = False
                    break

        return complete, files, results

    @overload
    def gather(self, tracker: Tracker, sequence: Sequence,
               objects: list[str] | None = ..., pad: Literal[False] = ...) -> list[Trajectory]: ...
    @overload
    def gather(self, tracker: Tracker, sequence: Sequence,
               objects: list[str] | None, pad: Literal[True]) -> list[Trajectory | None]: ...
    def gather(self, tracker: Tracker, sequence: Sequence,
               objects: list[str] | None = None,
               pad: bool = False) -> list[Trajectory] | list[Trajectory | None]:
        """Gather trajectories for the given tracker and sequence.

        Without ``pad`` only the stored repetitions are returned, so the result holds no
        ``None`` entries (see the overloads). With ``pad`` each missing repetition keeps a
        ``None`` placeholder so the result aligns with ``range(1, repetitions + 1)``.

        :param tracker: The tracker to be used.
        :param sequence: The sequence to be used.
        :param objects: The list of objects to be gathered. Defaults to all objects.
        :param pad: Whether to pad missing trajectories with ``None``. Defaults to False.

        :returns: The list of trajectories (with ``None`` placeholders when ``pad`` is True)."""
        trajectories: list[Trajectory | None] = list()

        multiobject = self._check_multiobject(sequence)
        results = self.results(tracker, sequence)

        if objects is None:
            objects = list(sequence.objects())

        for o in objects:
            for i in range(1, self.repetitions+1):
                name = self._result_name(sequence, o, i, multiobject)
                if Trajectory.exists(results, name):
                    trajectories.append(Trajectory.read(results, name))
                elif pad:
                    trajectories.append(None)
        return trajectories
    
    def crashed(self, tracker: Tracker, sequence: Sequence) -> bool:
        """Whether a stored trajectory of the tracker on the sequence holds a crash."""
        return any(trajectory.crashes() for trajectory in self.gather(tracker, sequence))

    def _discard(self, tracker: Tracker, sequence: Sequence) -> None:
        """Removes the stored runs of a tracker on a sequence, for an evaluation with
        ``force`` to write them anew: it may stop early and leave later runs unwritten."""
        results = self.results(tracker, sequence)

        # The name is escaped: it may hold pattern characters such as ``[``.
        for name in results.find(glob.escape(sequence.name) + "_*"):
            results.delete(name)

    def execute(
        self,
        tracker: Tracker,
        sequence: Sequence,
        force: bool = False,
        callback: Callable[[float], None] | None = None,
    ) -> None:
        raise NotImplementedError("This method should be implemented by subclasses.")

class UnsupervisedExperiment(MultiRunExperiment):
    """Unsupervised experiment.

    This experiment is used to run a tracker multiple times on the same sequence without
    any supervision.

    With ``recover`` a tracker error (crash or timeout) ends the run instead of discarding
    it: the frames before the error are kept, its frame is recorded as
    ``SpecialCode.CRASH`` and the rest of the sequence has no output, which the accuracy
    analyses score as zero overlap. Without ``recover`` the error is raised.
    """

    multiobject = Boolean(default=False)
    recover = Boolean(default=True)

    @property
    def _multiobject(self) -> bool:
        """Whether the experiment is multi-object or not.

        :returns: True if the experiment is multi-object, False otherwise.
        :rtype: bool"""
        return self.multiobject

    def _run(self, runtime: TrackerRuntime, sequence: Sequence, frames: Sequence,
             queries: list[ObjectQuery], offset: int = 0) -> tuple[RunResult, int | None]:
        """Runs the tracker over ``frames`` and handles a tracker error.

        :param runtime: The tracker runtime.
        :param sequence: The sequence being evaluated, for the log message.
        :param frames: The frames to run on (the sequence or a part of it).
        :param queries: The object queries of the run.
        :param offset: Index of the first of ``frames`` in the sequence, for the log message.

        :raises TrackerException: If the tracker fails and ``recover`` is disabled, or the
            runtime cannot report what it produced before the error.
        :returns: The run result and the index (in ``frames``) of the frame the tracker
            failed at, or ``None`` if it answered every frame. After a failure the result
            only holds the frames before it."""
        try:
            return runtime.run(frames, queries), None
        except TrackerException as te:
            if not self.recover or te.partial is None or not isinstance(runtime, OnlineTrackerRuntime):
                raise
            crashed = len(te.partial.times)
            logger.warning(
                "Tracker %s error on sequence %s at frame %d: %s; the remaining %d frames are recorded as lost",
                runtime.tracker.identifier, sequence.name, crashed + offset, te, len(frames) - crashed - 1
            )
            runtime.restart()
            return te.partial, crashed

    def execute(
        self,
        tracker: Tracker,
        sequence: Sequence,
        force: bool = False,
        callback: Callable[[float], None] | None = None,
    ) -> None:
        """Execute the experiment for the given tracker and sequence.

        :param tracker: The tracker to be used.
        :param sequence: The sequence to be used.
        :param force: Whether to force the execution. Defaults to False.
        :param callback: Optional callback called with progress in [0, 1] per repetition.
        """

        from .helpers import MultiObjectHelper

        results = self.results(tracker, sequence)

        multiobject = self._check_multiobject(sequence)

        helper = MultiObjectHelper(sequence)

        # Generate object queries for all objects in the sequence
        queries: list[ObjectQuery] = []
        queries_keys: list[str] = []
        for i in range(len(sequence)):
            for o in helper.new(i):
                state = self._get_initialization(sequence, i, o)
                queries.append(ObjectQuery(state.region, state.properties, i))
                queries_keys.append(o)

        with self._get_runtime(tracker, sequence, self._multiobject) as runtime:

            if force:
                self._discard(tracker, sequence)

            for i in range(1, self.repetitions+1):

                trajectories: dict[str, Trajectory] = {}

                times: list[float] = []

                for o in helper.all(): 
                    trajectories[o] = Trajectory(len(sequence))

                if all([Trajectory.exists(results, self._result_name(sequence, o, i, multiobject)) for o in trajectories.keys()]) and not force:
                    continue

                if self._can_stop(tracker, sequence, i - 1 if force else None):
                    return

                if runtime.multiobject:
                    
                    status, crashed = self._run(runtime, sequence, sequence, queries)
                    answered = len(sequence) if crashed is None else crashed

                    # Every object is initialized on the frame of its query; the frames
                    # before it have no output, as with a single-object tracker.
                    for o, key in enumerate(queries_keys):
                        start = queries[o].offset
                        if start < answered:
                            trajectories[key].set(start, Special(SpecialCode.INITIALIZATION), status.objects[o][start].properties)
                        for frame in range(start + 1, answered):
                            trajectories[key].set(frame, status.objects[o][frame].region, status.objects[o][frame].properties)

                    times = status.times + [0.0] * (len(sequence) - answered)

                    if crashed is not None:
                        # Every object is lost with the tracker; one that was due to
                        # appear later is lost from the frame it appears in.
                        for o, key in enumerate(queries_keys):
                            trajectories[key].set(max(crashed, queries[o].offset), Special(SpecialCode.CRASH), {"time": 0})

                    if callback:
                        callback(float(i) / self.repetitions)
                        
                else:
                    
                    times = [0] * len(sequence)
                    
                    for q, query in enumerate(queries):
                        offset = query.offset
                        
                        proxy = FrameMapSequence(sequence, list(range(offset, len(sequence))))
                        status, crashed = self._run(runtime, sequence, proxy,
                                                    [ObjectQuery(query.state, query.properties, 0)], offset)
                        answered = len(proxy) if crashed is None else crashed

                        trajectory = trajectories[queries_keys[q]]
                        if answered > 0:
                            trajectory.set(offset, Special(SpecialCode.INITIALIZATION), status.objects[0][0].properties)
                        for frame in range(1, answered):
                            trajectory.set(frame + offset, status.objects[0][frame].region, status.objects[0][frame].properties)
                            times[frame + offset] += status.times[frame]
                        if crashed is not None:
                            trajectory.set(crashed + offset, Special(SpecialCode.CRASH), {"time": 0})
                            
                        if callback:
                            callback((float(i-1) / self.repetitions) + \
                                    (float(q) / (self.repetitions * len(trajectories))))
                        
                for o, trajectory in trajectories.items():
                    # Only the time property is updated; ``Trajectory.set`` merges per key, so the
                    # others stay.
                    for frame in range(len(sequence)):
                        trajectory.set(frame, trajectory.region(frame), {"time": times[frame]})

                    trajectory.write(results, self._result_name(sequence, o, i, multiobject))


class SupervisedExperiment(MultiRunExperiment):
    """Supervised experiment. This experiment is used to run a tracker multiple times on
    the same sequence with supervision (reinitialization in case of failure).

    Due to the nature of the experiment, it requires online tracker runtimes and only
    works on single-target sequences. In all other cases the execution will fail with an
    error.

    Initialization (and reinitialization) skips frames without a groundtruth region;
    those stay unknown in the trajectory. While tracking, such a frame is a failure
    unless the tracker reports an empty region (see ``docs/details/limitations.rst``).

    With ``recover`` a tracker error (crash or timeout) does not abort the evaluation: the
    runtime is restarted and the experiment reinitializes after the usual
    ``skip_initialize`` frames. The frame is recorded as ``SpecialCode.CRASH``, to keep
    process failures apart from tracking failures (``SpecialCode.FAILURE``).

    ``recover_limit`` bounds the number of consecutive errors (no frame handled in
    between) before the sequence is given up on; ``0`` disables the bound.
    """

    skip_initialize = Integer(val_min=1, default=1)
    skip_tags = List(String(), default=[])
    failure_overlap = Float(val_min=0, val_max=1, default=0)
    recover = Boolean(default=True)
    recover_limit = Integer(val_min=0, default=0)

    def execute(
        self,
        tracker: Tracker,
        sequence: Sequence,
        force: bool = False,
        callback: Callable[[float], None] | None = None,
    ) -> None:
        """Execute the experiment for the given tracker and sequence.

        :param tracker: The tracker to be used.
        :param sequence: The sequence to be used.
        :param force: Whether to force the execution. Defaults to False.
        :param callback: Optional callback called with progress in [0, 1] per repetition.
        """

        if len(sequence.objects()) != 1:
            raise ValueError("SupervisedExperiment only works on single-target sequences.")

        results = self.results(tracker, sequence)

        with self._get_runtime(tracker, sequence) as runtime:

            if not isinstance(runtime, OnlineTrackerRuntime):
                raise ValueError("SupervisedExperiment requires an online tracker runtime.")

            if force:
                self._discard(tracker, sequence)

            for i in range(1, self.repetitions + 1):
                name = self._result_name(sequence, "", i, multiobject=False)

                if Trajectory.exists(results, name) and not force:
                    continue

                if self._can_stop(tracker, sequence, i - 1 if force else None):
                    return

                trajectory = Trajectory(len(sequence))

                def advance_after_failure(frame: int) -> int:
                    """Frame index to reinitialize at after a failure: skip the
                    ``skip_initialize`` burn-in period and any skip-tagged frames."""
                    frame = frame + self.skip_initialize
                    if self.skip_tags:
                        while frame < len(sequence):
                            if not [t for t in sequence.tags(frame) if t in self.skip_tags]:
                                break
                            frame = frame + 1
                    return frame

                # Consecutive tracker errors with no frame handled in between; bounded by
                # ``recover_limit``.
                consecutive_errors = 0

                def recover_from_error(frame: int, te: TrackerException, phase: str) -> int:
                    """Handle a tracker error: restart the runtime, mark a crash and
                    return the frame index to continue from. Re-raises when recovery is
                    disabled or the consecutive-error bound is exceeded."""
                    nonlocal consecutive_errors
                    if not self.recover:
                        raise te
                    consecutive_errors += 1
                    if self.recover_limit and consecutive_errors > self.recover_limit:
                        raise TrackerException(
                            f"Tracker exceeded the recovery limit of {self.recover_limit} consecutive errors: {te}",
                            tracker=tracker, tracker_log=te.log
                        ) from te
                    logger.warning(
                        "Tracker %s error while %s sequence %s at frame %d: %s; recovering after %d frames",
                        tracker.identifier, phase, sequence.name, frame, te, self.skip_initialize
                    )
                    runtime.restart()
                    trajectory.set(frame, Special(SpecialCode.CRASH), {"time": 0})
                    return advance_after_failure(frame)

                frame = 0
                while frame < len(sequence):

                    # Nothing to initialize on while the target is not annotated (e.g. out of view).
                    if is_special(sequence.groundtruth(frame)) or sequence.groundtruth(frame) is None:
                        frame = frame + 1
                        continue

                    try:
                        _, elapsed = runtime.initialize(sequence.frame(frame), self._get_initialization(sequence, frame))
                    except TrackerException as te:
                        frame = recover_from_error(frame, te, "initializing")
                        continue
                    consecutive_errors = 0

                    trajectory.set(frame, Special(SpecialCode.INITIALIZATION), {"time": elapsed})

                    frame = frame + 1

                    while frame < len(sequence):

                        try:
                            # No ``new`` argument, so ``update`` returns a single ``ObjectStatus``.
                            update_result, elapsed = runtime.update(sequence.frame(frame))
                        except TrackerException as te:
                            frame = recover_from_error(frame, te, "tracking")
                            break
                        consecutive_errors = 0
                        target = _ensure_single_status(update_result)

                        target.properties["time"] = elapsed

                        gt = sequence.groundtruth(frame)
                        if gt is None or calculate_overlap(target.region, gt, sequence.size) <= self.failure_overlap:
                            trajectory.set(frame, Special(SpecialCode.FAILURE), target.properties)
                            frame = advance_after_failure(frame)
                            break
                        trajectory.set(frame, target.region, target.properties)
                        frame = frame + 1

                if callback:
                    callback(i / self.repetitions)

                trajectory.write(results, name)


def _ensure_single_status(status: FrameObjects) -> ObjectStatus:
    """Narrows ``ObjectStatus | list[ObjectStatus]`` to a single :class:`ObjectStatus`."""
    if isinstance(status, list):
        if len(status) != 1:
            raise RuntimeError(
                f"Single-target runtime call returned {len(status)} objects; expected 1"
            )
        return status[0]
    assert status is not None, "Single-target runtime call returned None"
    assert isinstance(status, ObjectStatus)
    return status
