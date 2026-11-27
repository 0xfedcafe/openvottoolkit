"""Preview videos of tracker results.

:class:`PreviewVideos` is the report element. It decides which videos a sequence gets
(:class:`PreviewRun`, :class:`TrackerGroups`) and has them built by
:class:`AnnotatedPreview`, which draws the regions into the frames, or by
:class:`OverlayPreview`, which keeps them as data for the interactive player of the
HTML report.
"""

from collections.abc import MutableMapping
from dataclasses import dataclass, field
from typing import Iterator

from attributee import Boolean, Integer, List, String

from vot.dataset import Sequence
from vot.dataset.proxy import FrameMapSequence
from vot.experiment.multirun import MultiRunExperiment, Experiment
from vot.experiment.multistart import MultiStartExperiment, find_anchors
from vot.region import Region, SpecialCode, is_special
from vot.region.shapes import Mask
from vot.report import SeparableReport, Video
from vot.report.annotation import AnnotatedObjectVideo
from vot.report.overlay import GROUNDTRUTH_COLOR, OverlayVideo, Regions, track_colors
from vot.report.videowriter import VideoWriterFFmpeg
from vot.tracker import Tracker
from vot.tracker.results import Trajectory

#: Experiment types whose ``gather`` returns full-length trajectories in sequence coordinates.
VIDEO_EXPERIMENTS = (MultiRunExperiment, MultiStartExperiment)

#: Smallest size of the cache of decoded frames; it grows to the longest previewed sequence.
IMAGE_CACHE_FRAMES = 512

DEFAULT_FPS = 30
GROUNDTRUTH = "groundtruth"


def sequence_fps(sequence: Sequence) -> int:
    """The frame rate a sequence is played at."""
    fps = sequence.metadata("fps", DEFAULT_FPS) or DEFAULT_FPS
    return int(fps) if isinstance(fps, (int, float, str)) else DEFAULT_FPS


def require_trajectories(experiment: Experiment) -> None:
    """Raises if the experiment cannot hand out the trajectories of a tracker."""
    if not isinstance(experiment, VIDEO_EXPERIMENTS):
        raise TypeError("PreviewVideos requires a MultiRunExperiment or MultiStartExperiment "
                        f"but received {type(experiment).__name__}")


def groundtruth_key(obj: str) -> str:
    """Key of the groundtruth regions of an object in a video."""
    return "_groundtruth_" + obj


def tracker_key(obj: str, tracker: Tracker) -> str:
    """Key of the regions a tracker reported for an object in a video."""
    return obj + "_" + tracker.identifier


@dataclass(frozen=True, slots=True)
class PreviewRun:
    """One run of a tracker over a sequence that gets a preview video of its own.

    A multistart experiment has one run per anchor, trimmed to the frames it covers and
    played in the direction the tracker ran; other experiments have a single run over the
    whole sequence.
    """

    suffix: str
    """Ending of the video identifier that tells the runs apart ("" for a single run)."""

    label: str | None
    """Description of the run, added to the title of its video."""

    frames: tuple[int, ...] | None
    """Sequence frames the video shows, in play order; ``None`` for all of them."""

    index: int | None
    """Position of the run in the trajectories of ``gather``; ``None`` draws all of them."""

    @classmethod
    def whole(cls) -> "PreviewRun":
        return cls(suffix="", label=None, frames=None, index=None)

    @classmethod
    def forward(cls, anchor: int, last: int, index: int) -> "PreviewRun":
        """A run from an anchor to the end of the sequence."""
        return cls(suffix="_anchor{:08d}_forward".format(anchor), label="forward from anchor {}".format(anchor),
                   frames=tuple(range(anchor, last + 1)), index=index)

    @classmethod
    def backward(cls, anchor: int, index: int) -> "PreviewRun":
        """A run from an anchor back to the start of the sequence."""
        return cls(suffix="_anchor{:08d}_backward".format(anchor), label="backward from anchor {}".format(anchor),
                   frames=tuple(range(anchor, -1, -1)), index=index)

    @classmethod
    def of(cls, experiment: Experiment, sequence: Sequence) -> list["PreviewRun"]:
        """The runs of an experiment on a sequence, in the order of ``gather``: forward
        anchors first, then backward ones."""
        if not isinstance(experiment, MultiStartExperiment):
            return [cls.whole()]

        forward, backward = find_anchors(sequence, experiment.anchor)
        last = len(sequence) - 1

        runs = [cls.forward(anchor, last, index) for index, anchor in enumerate(forward)]
        runs += [cls.backward(anchor, len(forward) + index) for index, anchor in enumerate(backward)]
        return runs

    def title(self, name: str) -> str:
        """Title of the video of this run for a tracker or a sequence of the given name."""
        return name if self.label is None else "{} - {}".format(name, self.label)

    def frames_of(self, sequence: Sequence) -> list[int]:
        return list(range(len(sequence))) if self.frames is None else list(self.frames)


@dataclass(frozen=True)
class TrackerGroups:
    """How the trackers of a report are split into the sets that share a video."""

    size: int = 0
    """Largest number of trackers in a video; 0 puts all of them into one."""

    interleave: bool = True
    """Deal the trackers out in turn, so that every video mixes trackers from the start
    and the end of the report order; otherwise every video takes the next ones."""

    listed: tuple[tuple[str, ...], ...] = ()
    """Tracker identifiers for every video, in place of the split by size."""

    def split(self, trackers: list[Tracker]) -> list[list[Tracker]]:
        """Splits the trackers, which come in the order of the report."""
        if self.listed:
            return self._listed(trackers)

        if self.size <= 0 or len(trackers) <= self.size:
            return [list(trackers)]

        if self.interleave:
            videos = -(-len(trackers) // self.size)
            return [list(trackers[first::videos]) for first in range(videos)]

        return [list(trackers[first:first + self.size]) for first in range(0, len(trackers), self.size)]

    def _listed(self, trackers: list[Tracker]) -> list[list[Tracker]]:
        """The listed sets; names that match no tracker and empty sets are dropped."""
        known: dict[str, Tracker] = {}
        for tracker in trackers:
            known.setdefault(tracker.identifier, tracker)
            known.setdefault(tracker.reference, tracker)

        groups = [[known[name] for name in names if name in known] for names in self.listed]
        return [members for members in groups if members]


@dataclass(frozen=True)
class PreviewOptions:
    """The settings of :class:`PreviewVideos` that the builders of the videos need."""
    groundtruth: bool
    separate: bool
    legend: bool
    fill: bool
    crf: int


@dataclass
class FrameMarks:
    """Video frames at which something happened to the tracker of a single-tracker video."""
    failures: set[int] = field(default_factory=set)
    crashes: set[int] = field(default_factory=set)
    losses: set[int] = field(default_factory=set)     # an empty mask was reported
    cached: set[int] = field(default_factory=set)     # a realtime runtime replayed its answer

    def show(self, video: AnnotatedObjectVideo) -> None:
        """Has the video draw a running tally of every kind of mark that occurs."""
        if self.failures:
            video.set_failures(sorted(self.failures))
        if self.crashes:
            video.set_crashes(sorted(self.crashes))
        if self.losses:
            video.set_losses(sorted(self.losses))
        if self.cached:
            video.set_cached_frames(sorted(self.cached))


class Trajectories:
    """The trajectories of an experiment, read once per tracker, sequence and object.

    The anchor runs of a multistart experiment each get a video, and every one of them
    asks for the same trajectories."""

    def __init__(self, experiment: Experiment) -> None:
        require_trajectories(experiment)
        self._experiment = experiment
        self._gathered: dict[tuple[str, str, str], list[Trajectory | None]] = {}

    def of(self, tracker: Tracker, sequence: Sequence, obj: str) -> list[Trajectory | None]:
        """The trajectories of an object, one per run; ``None`` where a run is not stored."""
        key = (sequence.name, tracker.identifier, obj)

        if key not in self._gathered:
            assert isinstance(self._experiment, VIDEO_EXPERIMENTS)
            # ``pad`` keeps the list aligned with the order of the runs.
            self._gathered[key] = list(self._experiment.gather(tracker, sequence, objects=[obj], pad=True))

        return self._gathered[key]


def _replayed(trajectory: Trajectory, frame: int) -> bool:
    """Whether a realtime runtime did not run the tracker on a frame: no time was spent."""
    properties = trajectory.properties(frame)
    time = properties.get("time") if isinstance(properties, dict) else None

    try:
        elapsed = float(time) if time is not None else 0.0
    except (TypeError, ValueError):
        elapsed = 0.0

    return elapsed <= 0


def _empty_mask(region: Region) -> bool:
    return isinstance(region, Mask) and (region.mask.size == 0 or int(region.mask.sum()) == 0)


class AnnotatedPreview:
    """Builds preview videos with the regions drawn into the frames.

    A video shared by several trackers names each of them; a video of one tracker shows
    running tallies of its failures instead."""

    def __init__(self, experiment: Experiment, options: PreviewOptions, frame_cache: MutableMapping) -> None:
        self._options = options
        self._frame_cache = frame_cache
        self._trajectories = Trajectories(experiment)
        self._realtime = getattr(experiment, "realtime", None) is not None

    def build(self, trackers: list[Tracker], sequence: Sequence, run: PreviewRun, identifier: str,
              label: str | None = None) -> AnnotatedObjectVideo:
        """Builds the video of a run for a set of trackers.

        :param label: Title drawn on every frame; by default the tracker if there is only
            one, otherwise the sequence.
        """
        options = self._options
        frames = run.frames_of(sequence)

        if label is None:
            label = trackers[0].identifier if len(trackers) == 1 else sequence.name

        video = AnnotatedObjectVideo(
            identifier, FrameMapSequence(sequence, frames), fps=sequence_fps(sequence), label=label,
            abs_frames=frames, image_cache=self._frame_cache, cache_key=sequence.name,
            legend=options.legend and not options.separate, fill=None if options.fill else False)
        video.crf = options.crf

        if not options.separate:
            self._pin_styles(video, trackers, sequence)
        if options.groundtruth:
            self._draw_groundtruth(video, sequence, frames)

        marks = FrameMarks()
        for tracker in trackers:
            for obj in sequence.objects():
                self._draw_tracker(video, tracker, sequence, obj, run, frames, marks)

        if options.separate:
            marks.show(video)

        return video

    @staticmethod
    def _pin_styles(video: AnnotatedObjectVideo, trackers: list[Tracker], sequence: Sequence) -> None:
        """Gives every key a style by its position in the video: the groundtruth of the
        objects first, then the trackers. Colours are then distinct within a video and do
        not depend on what other videos have drawn."""
        objects = list(sequence.objects())
        keys = [groundtruth_key(obj) for obj in objects]
        keys += [tracker_key(obj, tracker) for tracker in trackers for obj in objects]

        for number, key in enumerate(keys):
            video.style(key, number)

    def _draw_groundtruth(self, video: AnnotatedObjectVideo, sequence: Sequence, frames: list[int]) -> None:
        for obj in sequence.objects():
            key = groundtruth_key(obj)
            drawn = False

            for frame, sequence_frame in enumerate(frames):
                region = sequence.object(obj, sequence_frame)
                if region is None or is_special(region):
                    continue
                video(frame, key, region)
                drawn = True

            if drawn and not self._options.separate:
                video.set_box_label(key, GROUNDTRUTH)

    def _draw_tracker(self, video: AnnotatedObjectVideo, tracker: Tracker, sequence: Sequence, obj: str,
                      run: PreviewRun, frames: list[int], marks: FrameMarks) -> None:
        key = tracker_key(obj, tracker)
        trajectories = self._trajectories.of(tracker, sequence, obj)

        if run.index is None:
            selected = [trajectory for trajectory in trajectories if trajectory is not None]
        else:
            chosen = trajectories[run.index] if run.index < len(trajectories) else None
            selected = [chosen] if chosen is not None else []

        drawn = [self._draw_trajectory(video, key, trajectory, frames, marks) for trajectory in selected]

        if any(drawn) and not self._options.separate:
            video.set_box_label(key, tracker.identifier)

    def _draw_trajectory(self, video: AnnotatedObjectVideo, key: str, trajectory: Trajectory,
                         frames: list[int], marks: FrameMarks) -> bool:
        """Draws the regions of a trajectory and notes its failures; returns whether any
        region was drawn."""
        drawn = False

        for frame, sequence_frame in enumerate(frames):
            region = trajectory.region(sequence_frame)

            replayed = self._realtime and _replayed(trajectory, sequence_frame)
            if replayed:
                marks.cached.add(frame)

            if is_special(region):
                if is_special(region, SpecialCode.FAILURE):
                    marks.failures.add(frame)
                elif is_special(region, SpecialCode.CRASH):
                    marks.crashes.add(frame)
                continue

            # The badge already marks a replayed frame.
            if replayed:
                continue

            if _empty_mask(region):
                marks.losses.add(frame)
                continue

            video(frame, key, region)
            drawn = True

        return drawn


class OverlayPreview:
    """Builds interactive previews: the plain frames of a sequence plus the groundtruth
    and the regions of every tracker in every run (the repetitions, or the anchor runs of
    a multistart experiment)."""

    def __init__(self, experiment: Experiment, options: PreviewOptions) -> None:
        self._experiment = experiment
        self._options = options
        self._trajectories = Trajectories(experiment)
        self._multistart = isinstance(experiment, MultiStartExperiment)

    def build(self, trackers: list[Tracker], sequence: Sequence) -> OverlayVideo:
        objects = list(sequence.objects())
        gathered = [self._trajectories.of(tracker, sequence, obj) for tracker in trackers for obj in objects]

        # Only runs that some tracker has a trajectory for are offered.
        count = max((len(trajectories) for trajectories in gathered), default=0)
        stored = [run for run in range(count)
                  if any(run < len(trajectories) and trajectories[run] is not None for trajectories in gathered)]

        identifier = self._experiment.identifier + "/" + sequence.identifier
        video = OverlayVideo(identifier, sequence, self._source(sequence), fps=sequence_fps(sequence),
                             runs=self._run_names(sequence, count, stored), fallback=not self._multistart)
        video.crf = self._options.crf

        truth = self._add_groundtruth(video, sequence, objects)
        self._add_trackers(video, trackers, sequence, objects, stored, truth)

        return video

    def _source(self, sequence: Sequence) -> str:
        """Name of the video file of the frames. Experiments that do not change their
        sequences share it."""
        if len(self._experiment.transformers) == 0:
            return "sequences/" + sequence.identifier

        return "{}/{}_frames".format(self._experiment.identifier, sequence.identifier)

    def _run_names(self, sequence: Sequence, count: int, stored: list[int]) -> list[str]:
        if self._multistart:
            names = [run.label or "" for run in PreviewRun.of(self._experiment, sequence)]
        else:
            names = ["repetition {}".format(run + 1) for run in range(count)]

        return [names[run] if run < len(names) else "run {}".format(run + 1) for run in stored]

    def _add_groundtruth(self, video: OverlayVideo, sequence: Sequence, objects: list[str]) -> dict[str, Regions]:
        """Adds a track per object and returns their regions, by object."""
        truth: dict[str, Regions] = {}

        for obj in objects:
            regions: Regions = []
            for frame in range(len(sequence)):
                region = sequence.object(obj, frame)
                regions.append(None if region is None or is_special(region) else region)

            label = GROUNDTRUTH if len(objects) == 1 else "{} {}".format(GROUNDTRUTH, obj)
            video.track(GROUNDTRUTH, label, GROUNDTRUTH_COLOR, [regions],
                        visible=self._options.groundtruth, groundtruth=True)
            truth[obj] = regions

        return truth

    def _add_trackers(self, video: OverlayVideo, trackers: list[Tracker], sequence: Sequence, objects: list[str],
                      stored: list[int], truth: dict[str, Regions]) -> None:
        size = sequence.size
        bounds = (int(size[0]), int(size[1])) if size is not None and len(size) == 2 else None
        colors = track_colors(trackers, len(objects))
        frames = range(len(sequence))

        for position, tracker in enumerate(trackers):
            for index, obj in enumerate(objects):
                trajectories = self._trajectories.of(tracker, sequence, obj)

                runs: list[Regions | None] = []
                for run in stored:
                    trajectory = trajectories[run] if run < len(trajectories) else None
                    runs.append(None if trajectory is None else [trajectory.region(frame) for frame in frames])

                label = tracker.label if len(objects) == 1 else "{} {}".format(tracker.label, obj)
                video.track(tracker.identifier, label, colors[position][index], runs,
                            reference=truth[obj], bounds=bounds)


class PreviewVideos(SeparableReport):
    """A report that generates video previews for the tracker results."""

    groundtruth = Boolean(default=False, description="If set, the groundtruth is shown with the tracker output.")
    separate = Boolean(default=False, description="If set, each tracker is shown in a separate video.")
    interactive = Boolean(default=False, description="If set, the HTML report stores one video of the plain "
                          "frames per sequence and its page draws the regions over it, with a switch for every "
                          "tracker.")
    legend = Boolean(default=True, description="If set, a video shared by several trackers names them in a strip "
                     "under the frame; otherwise next to every box.")
    fill = Boolean(default=True, description="If set, regions are filled with their colour; unset it to draw "
                   "outlines only, which keeps small targets visible.")
    crf = Integer(default=VideoWriterFFmpeg.DEFAULT_CRF, val_min=0, val_max=51, description="Constant rate factor "
                  "of the H.264 encoder when the ffmpeg program writes the videos: a lower value keeps more detail "
                  "in a larger file.")
    group = Integer(default=0, val_min=0, description="The largest number of trackers drawn in one video; 0 draws "
                    "all of them in one.")
    interleave = Boolean(default=True, description="If set, the trackers are dealt out to the videos in turn, so "
                         "that every video mixes trackers from the start and the end of the report order; "
                         "otherwise every video takes the next trackers in that order.")
    groups = List(List(String()), default=[], description="Tracker identifiers for every video, in place of the "
                  "split by size. Trackers that are not listed are left out.")

    def compatible(self, experiment: Experiment) -> bool:
        """Restrict this report element to experiments that expose gathered trajectories."""
        return isinstance(experiment, VIDEO_EXPERIMENTS)

    def _options(self) -> PreviewOptions:
        return PreviewOptions(groundtruth=self.groundtruth, separate=self.separate, legend=self.legend,
                              fill=self.fill, crf=self.crf)

    def _groups(self, trackers: list[Tracker]) -> list[list[Tracker]]:
        """Splits the trackers into the sets that share a video."""
        listed = tuple(tuple(names) for names in self.groups)
        return TrackerGroups(self.group, self.interleave, listed).split(trackers)

    def _casts(self, experiment: Experiment, trackers: list[Tracker], sequence: Sequence,
               run: PreviewRun) -> Iterator[tuple[str, str | None, list[Tracker]]]:
        """Identifier, title and trackers of every video of a run.

        Videos are stored under their experiment, so that several experiments of a stack
        do not overwrite each other's files."""
        name = "{}/{}{}".format(experiment.identifier, sequence.identifier, run.suffix)

        if self.separate:
            for tracker in trackers:
                yield name + "_" + tracker.identifier, run.title(tracker.identifier), [tracker]
            return

        groups = self._groups(trackers)
        for position, members in enumerate(groups):
            # A single video keeps its plain name; several are numbered.
            number = "_group{}".format(position + 1) if len(groups) > 1 else ""
            title = run.title(sequence.name) if run.label is not None else None
            yield name + number, title, members

    async def perexperiment(self, experiment: Experiment, trackers: list[Tracker],
                            sequences: list[Sequence]) -> list[Video]:
        """Generate per-sequence videos, optionally split per tracker; for a multistart
        experiment one video per anchor run."""
        from cachetools import LRUCache

        if self.interactive:
            overlay = OverlayPreview(experiment, self._options())
            return [overlay.build(trackers, sequence) for sequence in sequences]

        # Overlapping videos decode each frame once: the cache holds the longest sequence.
        longest = max((len(sequence) for sequence in sequences), default=0)
        frame_cache: MutableMapping = LRUCache(maxsize=max(longest, IMAGE_CACHE_FRAMES))
        annotated = AnnotatedPreview(experiment, self._options(), frame_cache)

        videos: list[Video] = []
        for sequence in sequences:
            for run in PreviewRun.of(experiment, sequence):
                for identifier, title, members in self._casts(experiment, trackers, sequence, run):
                    videos.append(annotated.build(members, sequence, run, identifier, title))

        return videos
