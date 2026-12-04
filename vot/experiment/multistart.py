"""This module implements the multistart experiment."""

from typing import Callable, NamedTuple

from attributee import String

from vot.dataset import Sequence
from vot.dataset.proxy import FrameMapSequence
from vot.region import Special, SpecialCode
from vot.experiment import Experiment
from vot.tracker import ObjectQuery, Results, Tracker, Trajectory


def find_anchors(sequence: Sequence, anchor: str = "anchor") -> tuple[list[int], list[int]]:
    """Find anchor frames in the sequence. Anchor frames are frames where the given
    object is visible and can be used for initialization.

    :param sequence: The sequence to be scanned.
    :param anchor: The name of the object to be used as an anchor. Defaults to ``"anchor"``.

    :returns: ``(forward_anchors, backward_anchors)`` — lists of frame indices."""
    forward: list[int] = []
    backward: list[int] = []
    for frame in range(len(sequence)):
        values = sequence.values(frame)
        if anchor in values:
            if values[anchor] > 0:
                forward.append(frame)
            elif values[anchor] < 0:
                backward.append(frame)
    return forward, backward


class AnchorSpan(NamedTuple):
    """A run of the experiment as it is made and stored: where it starts, which way it
    goes and the name of its trajectory."""

    anchor: int
    """Frame of the sequence the run starts at."""

    reverse: bool
    """The run goes backward, to the first frame of the sequence."""

    name: str
    """Name of the stored trajectory of the run."""

    def indices(self, sequence: Sequence) -> list[int]:
        """The frames of the sequence that the run covers, in the order it covers them."""
        if self.reverse:
            return list(range(self.anchor, -1, -1))
        return list(range(self.anchor, len(sequence)))

    def proxy(self, sequence: Sequence) -> Sequence:
        """The run as a sequence of its own, whose frame 0 is the anchor."""
        return FrameMapSequence(sequence, self.indices(sequence))


class MultiStartExperiment(Experiment):
    """The multistart experiment. The experiment works by utilizing anchor frames in the
    sequence. Anchor frames are frames where the given object is visible and can be used
    for initialization.

    The tracker is then initialized in each anchor frame and run until the end of the
    sequence either forward or backward.

    This experiment assumes that anchor frames are labeled in the sequence with a
    specific value (default is "anchor") and that the value of the object is positive
    for forward anchors and negative for backward anchors. If no anchor information is
    present in the sequence, the experiment will fail with an error. The experiment can
    be run with or without supervision.
    """

    anchor = String(default="anchor")

    def spans(self, sequence: Sequence) -> list[AnchorSpan]:
        """The runs on a sequence: forward from every forward anchor, then backward from
        every backward one. Empty if the sequence has no anchors."""
        forward, backward = find_anchors(sequence, self.anchor)
        anchors = [(anchor, False) for anchor in forward] + [(anchor, True) for anchor in backward]
        return [AnchorSpan(anchor, reverse, f"{sequence.name}_{anchor:08d}") for anchor, reverse in anchors]

    def validated_spans(self, sequence: Sequence) -> list[AnchorSpan]:
        """The runs on a sequence, as :meth:`spans`.

        :raises RuntimeError: If the sequence has no anchors."""
        spans = self.spans(sequence)
        if not spans:
            raise RuntimeError("Sequence does not contain any anchors")
        return spans

    def scan(self, tracker: Tracker, sequence: Sequence) -> tuple[bool, list[str], Results]:
        """Scan the results of the experiment for the given tracker and sequence.

        :param tracker: The tracker to be scanned.
        :type tracker: Tracker
        :param sequence: The sequence to be scanned.
        :type sequence: Sequence

        :returns: A tuple containing three elements. The first element is a boolean indicating whether the experiment is complete. The second element is a list of files that are present. The third element is the results object.
        :rtype: [tuple]"""

        files: list[str] = []
        complete = True

        results = self.results(tracker, sequence)

        for span in self.validated_spans(sequence):
            if Trajectory.exists(results, span.name):
                files.extend(Trajectory.gather(results, span.name))
            else:
                complete = False

        return complete, files, results

    def gather(self, tracker: Tracker, sequence: Sequence, objects: list[str] | None = None, pad: bool = False) -> list[Trajectory | None]:
        """Gather anchor trajectories, remapped to absolute sequence coordinates.

        Anchor runs are stored relative to their anchor frame and cover part of the sequence;
        here every frame is mapped back to its position in ``sequence``, so the result can be
        used like the output of :meth:`MultiRunExperiment.gather`.

        :param tracker: The tracker whose results are gathered.
        :param sequence: The sequence to gather for.
        :param objects: Ignored; the multistart experiment is single-target. Accepted for
            signature compatibility with :meth:`MultiRunExperiment.gather`.
        :param pad: When set, missing anchor results are kept as ``None`` placeholders.

        :returns: One full-length trajectory per anchor, in original sequence coordinates."""
        del objects

        results = self.results(tracker, sequence)

        trajectories: list[Trajectory | None] = []

        for span in self.spans(sequence):
            if not Trajectory.exists(results, span.name):
                if pad:
                    trajectories.append(None)
                continue

            source = Trajectory.read(results, span.name)
            mapped = Trajectory(len(sequence))
            # Frame ``frame`` of the run is frame ``target`` of the sequence.
            for frame, target in enumerate(span.indices(sequence)[:len(source)]):
                mapped.set(target, source.region(frame), source.properties(frame))
            trajectories.append(mapped)

        return trajectories

    def execute(
        self,
        tracker: Tracker,
        sequence: Sequence,
        force: bool = False,
        callback: Callable[[float], None] | None = None,
    ) -> None:
        """Execute the experiment for the given tracker and sequence.

        :param tracker: The tracker to be executed.
        :param sequence: The sequence to be executed.
        :param force: Force re-execution of the experiment. Defaults to False.
        :type force: bool, optional
        :param callback: A callback function that is called with the progress after each anchor. Defaults to None.
        :type callback: Callable, optional

        :raises RuntimeError: If the sequence does not contain any anchors."""

        results = self.results(tracker, sequence)

        spans = self.validated_spans(sequence)
        current = 0

        with self._get_runtime(tracker, sequence) as runtime:

            for span in spans:
                if Trajectory.exists(results, span.name) and not force:
                    continue

                proxy = span.proxy(sequence)

                # Frame 0 of the proxy is the anchor, so the query offset is 0 (not ``i``), and
                # ``ObjectQuery.state`` is the region itself, as in ``MultiRunExperiment``.
                init = self._get_initialization(proxy, 0)
                queries = [ObjectQuery(init.region, init.properties, 0)]
                status = runtime.run(proxy, queries)

                trajectory = Trajectory(len(proxy))

                # ``status.objects`` is indexed [query][frame], but ``status.times``
                # is a flat list with one entry per frame (see RunResult / multirun).
                init_properties = dict(status.objects[0][0].properties)
                init_properties["time"] = status.times[0]
                trajectory.set(0, Special(SpecialCode.INITIALIZATION), init_properties)
                for frame in range(1, len(proxy)):
                    frame_status = status.objects[0][frame]
                    frame_properties = dict(frame_status.properties)
                    frame_properties["time"] = status.times[frame]
                    trajectory.set(frame, frame_status.region, frame_properties)

                trajectory.write(results, span.name)

                current = current + 1
                if  callback:
                    callback(current / len(spans))
