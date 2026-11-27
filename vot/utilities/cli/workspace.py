"""Commands that work on a workspace: testing a tracker, setting the workspace up,
evaluation, analysis, reports and the packaging of results."""

import argparse
import io
import logging
import os
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from shutil import copyfileobj
from typing import TYPE_CHECKING, Any, ClassVar

import yaml

from vot import get_logger, toolkit_version
from vot.report import ReportConfiguration
from vot.utilities import Progress
from vot.utilities.io import touch

from .base import (Command, add_experiments_filter, add_sequences_filter, add_workspace_option, comma_separated,
                   load_workspace, names_filter, resolve_trackers, sequences_directory, timestamp,
                   trackers_or_stored)

if TYPE_CHECKING:
    from vot.tracker import Tracker
    from vot.workspace import Workspace

logger = get_logger()

CUSTOM_STACK = "custom"
CUSTOM_STACK_FILE = "stack.yaml"
CUSTOM_STACK_CONTENT = "# Custom stack file, edit before use!\ntitle: Custom Stack\nexperiments: []\n"
DEFAULT_REGISTRY = ["./trackers.ini"]
MATLAB_CONFIGURATION = "configuration.m"

#: Entries of the in-memory analysis cache, used when the persistent one is off.
ANALYSIS_CACHE_SIZE = 1000

SERIALIZERS = ("json", "yaml")
REPORT_FORMATS = ("html", "latex", "plots")


class TestCommand(Command):
    """Runs a tracker on a synthetic sequence to test its integration."""

    name = "test"
    help = "Test a tracker integration on a synthetic sequence"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("tracker", help="Tracker identifier", nargs="?")
        parser.add_argument("--visualize", "-g", action="store_true", help="Visualize results of the test session")
        parser.add_argument("--sequence", "-s", help="Path to sequence to use instead of dummy")
        parser.add_argument("--ignore", help="Object IDs to ignore", type=comma_separated, default=[])

    def run(self, args: argparse.Namespace) -> None:
        from vot import config as global_config
        from vot.tracker import Registry
        from vot.tracker.tests import run_tracker_test

        trackers = Registry(global_config.registry)

        if not args.tracker:
            logger.error("Unable to continue without a tracker")
            logger.error("List of found trackers: ")
            for identifier in trackers.identifiers():
                logger.error(" * %s", identifier)
            return

        if args.tracker not in trackers:
            logger.error("Tracker does not exist")
            return

        runtime = trackers[args.tracker].runtime(log=True)
        run_tracker_test(runtime, args.visualize, args.sequence, args.ignore)


class ConfigureCommand(Command):
    """Initializes a workspace: with a stack, or from what the directory already holds."""

    name = "configure"
    aliases = ("initialize",)
    help = "Setup a new workspace and download data"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        add_workspace_option(parser)
        parser.add_argument("--nodownload", action="store_true", help="Do not download dataset if specified in stack")
        parser.add_argument("stack", nargs="?", help="Experiment stack")

    def run(self, args: argparse.Namespace) -> None:
        from vot.workspace import Workspace, WorkspaceException

        if Workspace.exists(args.workspace):
            logger.error("Workspace already initialized")
            return

        if args.stack is None:
            self._without_stack(args.workspace)
            return

        configuration = self._stack_configuration(args.workspace, args.stack)
        if configuration is None:
            return

        try:
            Workspace.initialize(args.workspace, configuration, download=not args.nodownload)
            logger.info("Initialized workspace in '%s'", args.workspace)
        except WorkspaceException as error:
            logger.error("Error during workspace initialization: %s", error)

    def _without_stack(self, workspace: str) -> None:
        """Migrates a Matlab workspace, adopts an existing dataset, or lists the stacks."""
        if os.path.isfile(os.path.join(workspace, MATLAB_CONFIGURATION)):
            from vot.utilities.migration import migrate_matlab_workspace
            migrate_matlab_workspace(workspace)

        elif os.path.isfile(sequences_directory(workspace)):
            self._from_dataset(workspace)

        else:
            self._list_stacks()

    def _from_dataset(self, workspace: str) -> None:
        """Initializes the workspace around the dataset already in its sequences directory."""
        from vot.dataset import load_dataset
        from vot.workspace import Workspace

        logger.info("Found sequences directory, attempting to load dataset")

        dataset = None
        try:
            dataset = load_dataset(sequences_directory(workspace))
            logger.info("Loaded dataset: %s", dataset)
        except Exception:
            pass

        if dataset is None:
            logger.error("Unable to load dataset from sequences directory")
            return

        Workspace.initialize(workspace, dict(dataset=dataset), download=False)
        logger.info("Initialized workspace in '%s'", workspace)

    def _list_stacks(self) -> None:
        """Prints the stacks a workspace can be initialized with."""
        from vot.stack import list_integrated_stacks

        logger.error("Unable to continue without a stack")

        print("List of available integrated stacks: ")
        for name, title in sorted(list_integrated_stacks().items(), key=lambda stack: stack[0]):
            print(f" * {name} - {title}")
        print("")
        print("Use stack name 'custom' to initialize workspace with a custom stack and edit it manually.")

    def _stack_configuration(self, workspace: str, stack: str) -> dict | None:
        """The workspace configuration for a stack, ``None`` if the stack does not exist."""
        from vot.stack import resolve_stack

        if stack == CUSTOM_STACK:
            logger.info("Initializing workspace with a custom stack, edit the stack.yaml file before use")
            touch(os.path.join(workspace, CUSTOM_STACK_FILE), content=CUSTOM_STACK_CONTENT, overwrite=False)
            return dict(stack="./" + CUSTOM_STACK_FILE, registry=list(DEFAULT_REGISTRY))

        if resolve_stack(stack) is None:
            logger.error("Experiment stack %s not found", stack)
            return None

        return dict(stack=stack, registry=list(DEFAULT_REGISTRY))


class EvaluateCommand(Command):
    """Runs trackers on the experiments of a workspace."""

    name = "evaluate"
    aliases = ("run",)
    help = "Evaluate one or more trackers in a given workspace"

    #: Reference that stands for every tracker in the registry.
    ALL_TRACKERS: ClassVar[str] = "all"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("trackers", nargs="+", default=None,
                            help='Tracker identifiers, or "all" to evaluate every tracker in the registry')
        parser.add_argument("--force", "-f", action="store_true", help="Force rerun of the entire evaluation")
        parser.add_argument("--persist", "-p", action="store_true", help="Persist execution even in case of an error")
        add_workspace_option(parser)
        add_experiments_filter(parser)
        add_sequences_filter(parser)

    def run(self, args: argparse.Namespace) -> None:
        from vot.experiment import run_experiment
        from vot.tracker import TrackerException

        workspace = load_workspace(args.workspace)

        trackers = resolve_trackers(workspace, self._references(workspace, args.trackers))
        if len(trackers) == 0:
            logger.error("Unable to continue without at least on tracker")
            logger.error("List of available found trackers: ")
            for identifier in workspace.registry.identifiers():
                logger.error(" * %s", identifier)
            return

        experiments = self._experiments(workspace, args.experiments)
        if len(experiments) == 0:
            logger.error("No experiments found, stopping.")
            return

        sequences = self._sequences(workspace, args.sequences)

        try:
            for tracker in trackers:
                logger.debug("Evaluating tracker %s", tracker.identifier)
                for experiment in experiments:
                    run_experiment(experiment, tracker, experiment.select(sequences), args.force, args.persist)

            logger.info("Evaluation concluded successfuly")

        except KeyboardInterrupt:
            logger.info("Evaluation interrupted by the user")
        except TrackerException as error:
            logger.error("Evaluation interrupted by tracker error: {}".format(error))

    def _references(self, workspace: "Workspace", references: list[str]) -> list[str]:
        """The tracker references to resolve; ``all`` expands to the whole registry."""
        if self.ALL_TRACKERS not in references:
            return references

        identifiers = workspace.registry.identifiers()
        logger.info("Evaluating all %d trackers in the registry", len(identifiers))
        return identifiers

    @staticmethod
    def _experiments(workspace: "Workspace", selection: str | None) -> Any:
        """The experiments to run: those named in the selection, or the whole stack."""
        if not selection:
            return workspace.stack

        names = comma_separated(selection)
        return [experiment for name, experiment in workspace.stack.experiments.items() if name in names]

    @staticmethod
    def _sequences(workspace: "Workspace", selection: str | None) -> list:
        """The sequences to run on: those named in the selection, or the whole dataset."""
        sequences = list(workspace.dataset)
        if not selection:
            return sequences

        names = comma_separated(selection)
        return [sequence for sequence in sequences if sequence.name in names]


class AnalysisCommand(Command):
    """Runs the analyses of the stack and stores their results as JSON or YAML."""

    name = "analysis"
    aliases = ("analyse", "analyze")
    help = "Run analysis of results"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("trackers", nargs="*", help="Tracker identifiers")
        add_workspace_option(parser)
        parser.add_argument("--format", choices=SERIALIZERS, default="json", help="Analysis output format")
        parser.add_argument("--name", help="Analysis output name")
        add_sequences_filter(parser)
        add_experiments_filter(parser)

    def run(self, args: argparse.Namespace) -> None:
        from vot.analysis import AnalysisProcessor, process_stack_analyses

        workspace = load_workspace(args.workspace)

        trackers = trackers_or_stored(workspace, args.trackers)
        if not trackers:
            logger.warning("No trackers resolved, stopping.")
            return

        logger.debug("Running analysis for %d trackers", len(trackers))

        executor = self._executor(args.debug)
        cache = self._cache(workspace)

        try:
            with AnalysisProcessor(executor, cache):
                sequences = names_filter(args.sequences)
                experiments = names_filter(args.experiments)

                results = process_stack_analyses(workspace, trackers, sequences, experiments)
                if results is None:
                    return

                name = args.name if args.name is not None else timestamp()
                self._store(workspace, trackers, results, args, name)

                logger.info("Analysis successful, report available as %s", name)

        finally:
            executor.shutdown(wait=True)

    @staticmethod
    def _executor(debug: bool) -> Any:
        """The executor the analyses run on: in this process with one worker, else a pool."""
        from vot import config

        if config.worker_pool_size != 1:
            from concurrent.futures import ProcessPoolExecutor
            from vot.utilities import arm_parent_watchdog
            return ProcessPoolExecutor(config.worker_pool_size, initializer=arm_parent_watchdog)

        if debug:
            from vot.analysis.processor import DebugExecutor
            logging.getLogger("concurrent.futures").setLevel(logging.DEBUG)
            return DebugExecutor()

        from vot.utilities import ThreadPoolExecutor
        return ThreadPoolExecutor(1)

    @staticmethod
    def _cache(workspace: "Workspace") -> Any:
        """The cache of analysis results: in the workspace if persistent, else in memory."""
        from vot import config

        if config.persistent_cache:
            from vot.workspace.storage import Cache
            return Cache(workspace.storage.substorage("cache").substorage("analysis"))

        from cachetools import LRUCache
        return LRUCache(ANALYSIS_CACHE_SIZE)

    @staticmethod
    def _store(workspace: "Workspace", trackers: list["Tracker"], results: Any, args: argparse.Namespace,
               name: str) -> None:
        """Writes the results to the analysis storage of the workspace."""
        from vot.report import generate_serialized

        if args.format not in SERIALIZERS:
            raise ValueError("Unknown format '{}'".format(args.format))

        if args.sequences is None:
            sequences = list(workspace.dataset)
        else:
            names = comma_separated(args.sequences)
            sequences = [sequence for sequence in workspace.dataset if sequence.name in names]

        storage = workspace.storage.substorage("analysis")
        generate_serialized(trackers, sequences, results, storage, args.format, name)


class ReportCommand(Command):
    """Generates a report document for the trackers of a workspace."""

    name = "report"
    aliases = ("document",)
    help = "Generate report document"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("trackers", nargs="*", help="Tracker identifiers")
        add_workspace_option(parser)
        parser.add_argument("-c", "--configuration", default=None, help="Custom report configuration file")
        parser.add_argument("--format", choices=REPORT_FORMATS, default="html", help="Analysis output format")
        parser.add_argument("--name", help="Document output name")
        add_sequences_filter(parser)
        add_experiments_filter(parser)

    def run(self, args: argparse.Namespace) -> None:
        from vot.report import generate_document

        name = args.name if args.name is not None else timestamp()
        workspace = load_workspace(args.workspace)

        trackers = trackers_or_stored(workspace, args.trackers)
        if not trackers:
            logger.warning("No trackers resolved found.")
            trackers = []

        configuration = self._configuration(args.configuration)

        logger.debug("Running report generation for %d trackers", len(trackers))

        sequences = names_filter(args.sequences)
        experiments = names_filter(args.experiments)
        generate_document(workspace, trackers, args.format, name, sequences, experiments, report=configuration)

        logger.info("Report generation successful, document available as %s", name)

    @staticmethod
    def _configuration(path: str | None) -> ReportConfiguration | None:
        """The report configuration in a file, ``None`` to use that of the workspace."""
        if path is None:
            logger.info("No configuration file provided, using workspace default")
            return None

        logger.info("Using report configuration from %s", path)
        return ReportConfiguration.read(path)


@dataclass(frozen=True)
class ResultFile:
    """A stored result file and its place in a submission archive."""

    name: str
    experiment: str
    sequence: str
    storage: Any

    @property
    def archive_path(self) -> str:
        """Path of the file inside the archive."""
        return os.path.join(self.experiment, self.sequence, self.name)


class PackCommand(Command):
    """Packages the results of a tracker to a ZIP file for submission to a challenge."""

    name = "pack"
    help = "Package results for submission"

    MANIFEST_FILE: ClassVar[str] = "manifest.yml"

    def configure(self, parser: argparse.ArgumentParser) -> None:
        add_workspace_option(parser)
        parser.add_argument("tracker", help="Tracker identifier")

    def run(self, args: argparse.Namespace) -> None:
        workspace = load_workspace(args.workspace)
        tracker = workspace.registry[args.tracker]

        logger.info("Packaging results for tracker %s", tracker.identifier)

        files = self._collect(workspace, tracker)
        if files is None:
            logger.error("Unable to continue, experiments not complete")
            return

        logger.debug("Collected %d files, compressing to archive ...", len(files))

        archive_name = self._compress(workspace, tracker, files)

        logger.info("Result packaging successful, archive available in %s", archive_name)

    @staticmethod
    def _collect(workspace: "Workspace", tracker: "Tracker") -> list[ResultFile] | None:
        """The result files of the tracker, ``None`` if results of some sequence are missing."""
        collected: list[ResultFile] = []
        complete = True

        with Progress("Scanning", len(workspace.dataset) * len(workspace.stack)) as progress:

            for experiment in workspace.stack:
                sequences = experiment.transform(experiment.select(list(workspace.dataset)))

                for sequence in sequences:
                    finished, names, storage = experiment.scan(tracker, sequence)
                    collected.extend(ResultFile(name, experiment.identifier, sequence.name, storage) for name in names)

                    if not finished:
                        logger.error("Results are not complete for experiment %s, sequence %s",
                                     experiment.identifier, sequence.name)
                        complete = False

                    progress.relative(1)

        return collected if complete else None

    def _compress(self, workspace: "Workspace", tracker: "Tracker", files: list[ResultFile]) -> str:
        """Writes the files and a manifest to an archive in the workspace; returns its name."""
        from vot.utilities.io import YAMLEncoder

        moment = datetime.now()
        archive_name = "{}_{}.zip".format(tracker.identifier, timestamp(moment))

        with Progress("Compressing", len(files)) as progress:

            manifest = self._manifest(workspace, tracker, moment)
            date_time = (moment.year, moment.month, moment.day, moment.hour, moment.minute, moment.second)

            with zipfile.ZipFile(workspace.storage.write(archive_name, binary=True), mode="w") as archive:
                for file in files:
                    self._add_file(archive, file, date_time)
                    progress.relative(1)

                info = zipfile.ZipInfo(filename=self.MANIFEST_FILE, date_time=date_time)
                with io.TextIOWrapper(archive.open(info, mode="w")) as target:
                    yaml.dump(manifest, target, Dumper=YAMLEncoder)

        return archive_name

    @staticmethod
    def _manifest(workspace: "Workspace", tracker: "Tracker", moment: datetime) -> dict:
        """What the archive says about the tracker and the environment it was run in."""
        return dict(
            identifier=tracker.identifier,
            configuration=tracker.describe(),
            timestamp=timestamp(moment),
            platform=sys.platform,
            python=sys.version,
            toolkit=toolkit_version(),
            stack=workspace.dump()["stack"],
        )

    @staticmethod
    def _add_file(archive: zipfile.ZipFile, file: ResultFile, date_time: tuple[int, int, int, int, int, int]) -> None:
        """Copies one result file into the archive."""
        info = zipfile.ZipInfo(filename=file.archive_path, date_time=date_time)

        with archive.open(info, mode="w") as target, file.storage.read(file.name) as content:
            if isinstance(content, io.TextIOBase):
                copyfileobj(content, io.TextIOWrapper(target))
            else:
                copyfileobj(content, target)
