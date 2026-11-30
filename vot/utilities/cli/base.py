"""What the commands of the ``vot`` program share: the :class:`Command` interface, the
exit statuses, and helpers for workspaces, trackers and common options."""

import argparse
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Sequence

from vot import check_updates, get_logger

if TYPE_CHECKING:
    from vot.tracker import Tracker
    from vot.workspace import Workspace

logger = get_logger()

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_USAGE = -1

#: Where a workspace keeps its sequences.
SEQUENCES_DIRECTORY = "sequences"


class EnvDefault(argparse.Action):
    """Argparse action that resorts to a value in a specified envvar if no value is
    provided via program arguments."""

    def __init__(self, envvar: str, required: bool = True, default: Any | None = None,
                 separator: str | None = None, **kwargs: Any) -> None:
        """Initialize the action."""
        if default is None and envvar and envvar in os.environ:
            default = os.environ[envvar]

        if separator and isinstance(default, str):
            default = default.split(separator)

        if required and default is not None:
            required = False

        self.separator = separator
        super(EnvDefault, self).__init__(default=default, required=required, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace, values: Any,
                 option_string: str | None = None) -> None:
        """Call the action."""
        if self.separator and isinstance(values, str):
            values = values.split(self.separator)

        setattr(namespace, self.dest, values)


class Command(ABC):
    """A subcommand: declares its arguments and runs with the parsed ones."""

    name: ClassVar[str]
    help: ClassVar[str]
    aliases: ClassVar[tuple[str, ...]] = ()
    #: Whether the program looks for a newer toolkit before the command runs.
    checks_updates: ClassVar[bool] = True

    def register(self, subparsers: Any) -> argparse.ArgumentParser:
        """Adds the command and its arguments to a group of subparsers."""
        parser = subparsers.add_parser(self.name, aliases=list(self.aliases), help=self.help)
        self.configure(parser)
        return parser

    @abstractmethod
    def configure(self, parser: argparse.ArgumentParser) -> None:
        """Adds the arguments of the command to its parser."""

    @abstractmethod
    def run(self, args: argparse.Namespace) -> None:
        """Runs the command with the parsed arguments."""


def comma_separated(value: str) -> list[str]:
    """Splits a comma separated argument."""
    return value.split(",")


def names_filter(value: str | None) -> list[str] | None:
    """The names of a comma separated filter option, ``None`` if it was not given."""
    return comma_separated(value) if value else None


def sequences_directory(workspace: str) -> str:
    """The directory a workspace keeps its sequences in: the ``sequences`` entry of its
    ``config.yaml``, taken from the workspace as :class:`vot.workspace.Workspace` takes it,
    or ``sequences`` in the workspace."""
    import yaml

    from vot.utilities import normalize_path, open_utf8

    configured = SEQUENCES_DIRECTORY
    config_file = os.path.join(workspace, "config.yaml")
    if os.path.isfile(config_file):
        with open_utf8(config_file, "r") as handle:
            config: Any = yaml.load(handle, Loader=yaml.BaseLoader)
        entry: Any = config.get("sequences") if hasattr(config, "get") else None
        if isinstance(entry, str):
            configured = entry
    return normalize_path(configured, workspace)


def load_workspace(directory: str) -> "Workspace":
    """Loads the workspace in a directory."""
    from vot.workspace import Workspace

    workspace = Workspace.load(directory)
    logger.debug("Loaded workspace in '%s'", directory)
    return workspace


def resolve_trackers(workspace: "Workspace", references: Sequence[str]) -> list["Tracker"]:
    """Resolves tracker references with the registry and the stored results of a workspace."""
    results = workspace.storage.substorage("results")
    return workspace.registry.resolve(*references, storage=results, skip_unknown=False)


def trackers_or_stored(workspace: "Workspace", references: Sequence[str]) -> list["Tracker"]:
    """The referenced trackers, or every tracker with stored results if none is named."""
    if not references:
        return workspace.list_results(workspace.registry)

    return resolve_trackers(workspace, references)


def warn_about_updates() -> None:
    """Tells the user if a newer version of the toolkit is available."""
    update, version = check_updates()

    if update:
        logger.warning("A newer version of this fork of the VOT toolkit is available (%s), please update.", version)


def add_workspace_option(parser: argparse.ArgumentParser, help: str = "Workspace path") -> None:
    """Adds the option that names the workspace; the current directory by default."""
    parser.add_argument("--workspace", default=os.getcwd(), help=help)


def add_sequences_filter(parser: argparse.ArgumentParser) -> None:
    """Adds the option that limits a command to some sequences."""
    parser.add_argument("--sequences", default=None, help="Filter specified sequences (comma separated names)")


def add_experiments_filter(parser: argparse.ArgumentParser) -> None:
    """Adds the option that limits a command to some experiments."""
    parser.add_argument("--experiments", default=None, help="Filter specified experiments (comma separated names)")
