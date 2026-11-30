"""The ``vot sequences`` command: utilities that list, import and derive sequences,
each an action of its own."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Sequence, TextIO

import colorama

from vot import get_logger

from .base import Command, add_workspace_option, sequences_directory

if TYPE_CHECKING:
    from vot.dataset.preparation import SequenceInfo

logger = get_logger()

JPEG_QUALITIES = [1, 2, 3, 4, 5]


@dataclass(frozen=True)
class Painter:
    """Wraps text in ANSI styles, or leaves it as it is when colours are off."""

    enabled: bool

    @classmethod
    def for_stream(cls, stream: TextIO) -> "Painter":
        """A painter that colours only if the stream is a terminal."""
        return cls(stream.isatty())

    def paint(self, text: str, *styles: str) -> str:
        """Returns the text in the given styles."""
        if not self.enabled:
            return text

        return "".join(styles) + text + colorama.Style.RESET_ALL


class SequenceListPrinter:
    """Prints a sequence listing: name, channels, frame count and groundtruth status.

    A frame count that the metadata does not declare is shown as inferred from disk,
    marked with ``~`` and explained in a footnote.
    """

    INDENT: ClassVar[str] = "  "
    SEPARATOR: ClassVar[str] = "   "
    NO_CHANNELS: ClassVar[str] = "-"
    FOOTNOTE: ClassVar[str] = ("~ frame count inferred from groundtruth.txt or channel images "
                               "(not declared in sequence metadata)")

    def __init__(self, sequences_dir: str, infos: Sequence["SequenceInfo"], painter: Painter) -> None:
        self._sequences_dir = sequences_dir
        self._infos = infos
        self._painter = painter

        self._name_width = max(len(info.name) for info in infos)
        self._channels_width = max(len(self._channels_text(info)) for info in infos)

    def print(self) -> None:
        """Prints the listing to the standard output."""
        title = "Sequences in {} ({})".format(self._sequences_dir, len(self._infos))

        print()
        print(self._painter.paint(title, colorama.Style.BRIGHT))
        print()

        for info in self._infos:
            print(self._row(info))
        print()

        if any(self._is_inferred(info) for info in self._infos):
            print(self._painter.paint(self.INDENT + self.FOOTNOTE, colorama.Style.DIM))
            print()

    def _row(self, info: "SequenceInfo") -> str:
        """The line of one sequence."""
        name = self._painter.paint(info.name.ljust(self._name_width), colorama.Style.BRIGHT, colorama.Fore.CYAN)
        channels = self._painter.paint(self._channels_text(info).ljust(self._channels_width), colorama.Fore.YELLOW)

        columns = [name, channels, self._length(info), self._status(info)]
        return self.INDENT + self.SEPARATOR.join(columns)

    def _channels_text(self, info: "SequenceInfo") -> str:
        """The channels of a sequence, or a dash if it has none."""
        return ", ".join(info.channels) if info.channels else self.NO_CHANNELS

    @staticmethod
    def _is_inferred(info: "SequenceInfo") -> bool:
        """Whether the frame count shown for the sequence is inferred from disk."""
        return info.length is None and info.inferred_length is not None

    def _length(self, info: "SequenceInfo") -> str:
        """The frame count: declared, inferred (``~``) or unknown (``?``)."""
        if info.length is not None:
            return "{:>6} frames".format(info.length)

        if info.inferred_length is not None:
            return self._painter.paint("~{:>5} frames".format(info.inferred_length), colorama.Style.DIM)

        return self._painter.paint("     ? frames", colorama.Style.DIM)

    def _status(self, info: "SequenceInfo") -> str:
        """Whether the sequence is there and has a groundtruth."""
        if not info.present:
            return self._painter.paint("missing directory", colorama.Fore.RED)

        if info.has_groundtruth:
            return self._painter.paint("groundtruth", colorama.Fore.GREEN)

        return self._painter.paint("no groundtruth", colorama.Fore.RED)


# -- actions ----------------------------------------------------------------------------

def add_fps_option(parser: argparse.ArgumentParser) -> None:
    """Adds the frame rate at which a video is read."""
    parser.add_argument("--fps", type=float, default=None, help="Target FPS (default: keep source rate)")


def add_quality_option(parser: argparse.ArgumentParser) -> None:
    """Adds the JPEG quality of extracted frames."""
    parser.add_argument("--quality", type=int, choices=JPEG_QUALITIES, default=2,
                        help="JPEG quality (1 = best, 5 = worst)")


def add_frame_range_options(parser: argparse.ArgumentParser) -> None:
    """Adds the first and the last frame of the part of a sequence to use."""
    parser.add_argument("--start-frame", type=int, default=0, help="First frame (0-based, default: 0)")
    parser.add_argument("--end-frame", type=int, default=None, help="Last frame (0-based, default: last)")


class ExtractFrames(Command):
    """Extracts the frames of a video file into a directory."""

    name = "extract-frames"
    help = "Extract frames from a video file using ffmpeg"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("video", help="Input video file (MP4/MOV/AVI/...)")
        parser.add_argument("output_dir", help="Output directory for extracted frames")
        add_fps_option(parser)
        parser.add_argument("--start-frame", type=int, default=1, help="Starting frame number")
        add_quality_option(parser)
        parser.add_argument("--channel", default="color",
                            help="Channel subdirectory to nest frames under (e.g. color -> color/%%08d.jpg). "
                                 "Empty string writes frames flat.")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import extract_frames

        extract_frames(args.video, args.output_dir, fps=args.fps, start_frame=args.start_frame,
                       quality=args.quality, channel=args.channel)


class ImportVideo(Command):
    """Imports a video file as a new sequence of the workspace."""

    name = "import-video"
    help = "Import a video file as a new sequence in the workspace"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("video", help="Input video file (MP4/MOV/AVI/...)")
        parser.add_argument("--name", default=None,
                            help="Sequence/folder name (default: video filename without extension)")
        add_fps_option(parser)
        add_quality_option(parser)
        parser.add_argument("--channel", default="color",
                            help="Channel subdirectory to nest frames under (e.g. color -> "
                                 "channels.color=color/%%08d.jpg). Empty string writes a flat sequence.")
        add_workspace_option(parser, help="Workspace path (default: current directory)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import import_video

        import_video(args.video, sequences_directory(args.workspace), name=args.name, fps=args.fps,
                     quality=args.quality, channel=args.channel)


class RemoveSequence(Command):
    """Removes a sequence from the workspace, after asking."""

    name = "remove"
    help = "Remove a sequence from the workspace (its directory and list.txt entry)"

    CONFIRMATIONS: ClassVar[tuple[str, ...]] = ("y", "yes")

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("name", help="Sequence name to remove")
        parser.add_argument("--force", "-f", action="store_true", help="Do not ask for confirmation")
        add_workspace_option(parser, help="Workspace path (default: current directory)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import remove_sequence

        directory = sequences_directory(args.workspace)

        if not args.force and not self._confirmed(args.name, directory):
            logger.info("Aborted")
            return

        remove_sequence(directory, args.name)

    def _confirmed(self, name: str, directory: str) -> bool:
        """Asks the user whether the sequence may be removed."""
        answer = input("Remove sequence '{}' from {}? [y/N] ".format(name, directory))
        return answer.strip().lower() in self.CONFIRMATIONS


class ListSequences(Command):
    """Lists the sequences of the workspace."""

    name = "list"
    help = "List sequences in the workspace"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        add_workspace_option(parser, help="Workspace path (default: current directory)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import collect_sequence_info

        directory = sequences_directory(args.workspace)
        infos = collect_sequence_info(directory)

        if not infos:
            logger.info("No sequences found in %s", directory)
            return

        SequenceListPrinter(directory, infos, Painter.for_stream(sys.stdout)).print()


class YoloToVot(Command):
    """Converts a directory of YOLO frames and labels to a sequence."""

    name = "yolo-to-vot"
    help = "Convert a YOLO-format directory to a VOT sequence"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source directory with .png + .txt YOLO pairs")
        parser.add_argument("destination", help="Destination directory for the VOT sequence")
        parser.add_argument("--fps", type=int, default=30, help="Frame rate to record in metadata (default: 30)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import yolo_to_vot

        yolo_to_vot(args.source, args.destination, fps=args.fps)


class GenerateAnchors(Command):
    """Writes the anchor files of sequences."""

    name = "anchors"
    help = "Generate anchor.value files for one or more sequences"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("sequences", nargs="+", help="Sequence directories to process")
        parser.add_argument("--force", action="store_true", help="Overwrite existing anchor.value files")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import generate_anchors_for_sequence

        for directory in args.sequences:
            generate_anchors_for_sequence(directory, force=args.force)


class WriteMetadata(Command):
    """Writes the metadata files of sequences."""

    name = "metadata"
    help = "Generate sequence metadata files for one or more sequences"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("sequences", nargs="+", help="Sequence directories to process")
        parser.add_argument("--fps", type=float, default=30, help="Frame rate (default: 30)")
        parser.add_argument("--width", type=int, default=None, help="Frame width (auto-detected if omitted)")
        parser.add_argument("--height", type=int, default=None, help="Frame height (auto-detected if omitted)")
        parser.add_argument("--length", type=int, default=None, help="Explicit frame count")
        parser.add_argument("--force", action="store_true", help="Overwrite existing sequence files")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import write_sequence_metadata

        for directory in args.sequences:
            write_sequence_metadata(directory, fps=args.fps, width=args.width, height=args.height,
                                    length=args.length, force=args.force)


class ReverseSequence(Command):
    """Writes a sequence with its frames in reverse order."""

    name = "reverse"
    help = "Reverse a VOT sequence (frame order + annotations)"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("destination", help="Destination directory for the reversed sequence")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import reverse_sequence

        reverse_sequence(args.source, args.destination)


class DelayedInit(Command):
    """Writes variants of a sequence that start later and later."""

    name = "delayed-init"
    help = "Generate delayed-init variants by stripping leading frames"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("--count", "-c", type=int, default=50,
                            help="Frames to strip per repetition (default: 50)")
        parser.add_argument("--repetitions", "-r", type=int, default=10,
                            help="Number of variants to produce (default: 10)")
        parser.add_argument("--output-base", default=None,
                            help="Parent directory for the variants (default: source parent)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import delayed_init_variants

        delayed_init_variants(args.source, count=args.count, repetitions=args.repetitions,
                              output_base=args.output_base)


class _DerivedSequence(Command):
    """A command that writes one new sequence and adds it to the list of its directory."""

    @staticmethod
    def _register(sequence: Path) -> None:
        """Adds a written sequence to the ``list.txt`` of its parent directory."""
        from vot.dataset.layout import SequenceList

        SequenceList(sequence.parent).append(sequence.name)


class SliceSequence(_DerivedSequence):
    """Copies a range of frames into a new sequence."""

    name = "slice"
    help = "Copy a frame slice into a new sequence directory"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("output_dir", help="Destination directory for the slice")
        parser.add_argument("begin_frame", type=int, help="First frame to include (1-based)")
        parser.add_argument("end_frame", type=int, help="Last frame to include (1-based, inclusive)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import take_slice

        self._register(take_slice(args.source, args.begin_frame, args.end_frame, args.output_dir))


class SubsampleSequence(_DerivedSequence):
    """Writes a sequence with every step-th frame of another."""

    name = "subsample"
    help = "Keep every step-th frame of a sequence"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("output_dir", help="Destination directory for the subsampled sequence")
        parser.add_argument("step", type=int, help="Subsampling step (2 = every 2nd frame)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import subsample_sequence

        self._register(subsample_sequence(args.source, args.step, args.output_dir))


@dataclass(frozen=True)
class SizeRange:
    """A range of object sizes with a label, given as ``min:max:label``."""

    minimum: float
    maximum: float
    label: str

    @classmethod
    def parse(cls, text: str) -> "SizeRange":
        """Parses a ``min:max:label`` argument."""
        parts = text.split(":")
        if len(parts) != 3:
            raise argparse.ArgumentTypeError("Invalid size range '{}'; expected min:max:label".format(text))

        minimum, maximum, label = parts
        return cls(float(minimum), float(maximum), label)

    def as_tuple(self) -> tuple[float, float, str]:
        """Returns the range as a ``(min, max, label)`` tuple."""
        return (self.minimum, self.maximum, self.label)


class SizeSlices(Command):
    """Cuts slices of a sequence in which the object has a size in a given range."""

    name = "size-slices"
    help = "Create test slices by object size range"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("output_dir", help="Directory where slices are written")
        parser.add_argument("--size-range", dest="size_ranges", action="append", required=True,
                            help="Size range as min:max:label (repeatable)")
        parser.add_argument("--target-frames", type=int, default=100, help="Target slice length (default: 100)")
        parser.add_argument("--min-bbox-movements", type=float, default=1.5,
                            help="Movement threshold (default: 1.5)")
        parser.add_argument("--allow-speedup", action="store_true",
                            help="Pick sped-up windows if they have a higher quality score")
        parser.add_argument("--initial-size-only", action="store_true",
                            help="Only require the first frame to be in the size range")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import create_size_slices

        size_ranges = [SizeRange.parse(text).as_tuple() for text in args.size_ranges]

        create_size_slices(args.source, size_ranges, args.output_dir, target_frames=args.target_frames,
                           min_bbox_movements=args.min_bbox_movements, prefer_no_speedup=not args.allow_speedup,
                           check_initial_size_only=args.initial_size_only)


class SpeedupVariants(Command):
    """Writes temporally subsampled variants of a sequence."""

    name = "speedup"
    help = "Generate temporally-subsampled speedup variants"

    DEFAULT_FACTORS: ClassVar[list[int]] = [2, 3, 4, 5]

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("output_dir", help="Parent directory for the generated variants")
        parser.add_argument("--factors", nargs="+", type=int, default=self.DEFAULT_FACTORS,
                            help="Speedup factors (default: 2 3 4 5)")
        add_frame_range_options(parser)
        parser.add_argument("--prefix", default=None,
                            help="Prefix for variant directory names (default: source folder name)")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import create_speedup_experiments

        create_speedup_experiments(args.source, args.output_dir, speedup_factors=args.factors,
                                   start_frame=args.start_frame, end_frame=args.end_frame,
                                   sequence_prefix=args.prefix)


class BaselineSlice(Command):
    """Writes a slice at the original frame rate, optionally followed by another sequence."""

    name = "baseline"
    help = "Create a 1x baseline slice, optionally concatenating a second sequence"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source VOT sequence directory")
        parser.add_argument("output_dir", help="Destination directory")
        add_frame_range_options(parser)
        parser.add_argument("--concatenate", default=None, help="Optional sequence to append after the slice")

    def run(self, args: argparse.Namespace) -> None:
        from vot.dataset.preparation import create_baseline_slice

        create_baseline_slice(args.source, args.output_dir, start_frame=args.start_frame,
                              end_frame=args.end_frame, concatenate_path=args.concatenate)


#: The actions of ``vot sequences``, in the order of its help.
SEQUENCE_ACTIONS: tuple[type[Command], ...] = (
    ExtractFrames, ImportVideo, RemoveSequence, ListSequences, YoloToVot, GenerateAnchors, WriteMetadata,
    ReverseSequence, DelayedInit, SliceSequence, SubsampleSequence, SizeSlices, SpeedupVariants, BaselineSlice,
)


class SequencesCommand(Command):
    """The sequence preparation utilities, each an action of its own."""

    name = "sequences"
    help = "Dataset / sequence preparation utilities"
    checks_updates = False

    def __init__(self) -> None:
        self._actions = {action.name: action() for action in SEQUENCE_ACTIONS}
        self._parser: argparse.ArgumentParser | None = None

    def configure(self, parser: argparse.ArgumentParser) -> None:
        self._parser = parser

        subparsers = parser.add_subparsers(dest="sequences_action", title="Sequences actions")
        for action in self._actions.values():
            action.register(subparsers)

    def run(self, args: argparse.Namespace) -> None:
        if args.sequences_action is None:
            assert self._parser is not None
            self._parser.print_help()
            return

        action = self._actions.get(args.sequences_action)
        if action is None:
            logger.error("Unknown sequences subcommand: %s", args.sequences_action)
            return

        action.run(args)
