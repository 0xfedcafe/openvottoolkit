"""Command line interface for the toolkit.

Every subcommand of the ``vot`` program is a :class:`Command`: it adds its arguments to
a parser and runs with the parsed arguments. :class:`Program` builds the parser from the
commands and runs one invocation.

The commands that work on a workspace are in :mod:`vot.utilities.cli.workspace`, the
sequence utilities in :mod:`vot.utilities.cli.sequences`, and what they share in
:mod:`vot.utilities.cli.base`.
"""

import argparse
import logging
import os
import sys
from typing import Sequence

from vot import check_debug, get_logger, toolkit_version

from .base import EXIT_FAILURE, EXIT_SUCCESS, EXIT_USAGE, Command, EnvDefault, warn_about_updates
from .sequences import SEQUENCE_ACTIONS, Painter, SequenceListPrinter, SequencesCommand, SizeRange
from .workspace import (AnalysisCommand, ConfigureCommand, EvaluateCommand, PackCommand, ReportCommand,
                        ResultFile, TestCommand)

__all__ = [
    "COMMANDS", "SEQUENCE_ACTIONS", "Command", "EnvDefault", "Program", "main",
    "TestCommand", "ConfigureCommand", "EvaluateCommand", "AnalysisCommand", "ReportCommand", "PackCommand",
    "SequencesCommand", "ResultFile", "SizeRange", "SequenceListPrinter", "Painter",
]

logger = get_logger()


#: The commands of ``vot``, in the order of its help.
COMMANDS: tuple[type[Command], ...] = (
    TestCommand, ConfigureCommand, EvaluateCommand, AnalysisCommand, ReportCommand, PackCommand, SequencesCommand,
)


class Program:
    """The ``vot`` program: its global options, its commands and one run of them."""

    def __init__(self, commands: Sequence[Command] | None = None) -> None:
        if commands is None:
            commands = [command() for command in COMMANDS]

        self._parser = argparse.ArgumentParser(description="VOT Toolkit Command Line Interface", prog="vot")
        self._add_global_options()

        subparsers = self._parser.add_subparsers(help="commands", dest="action", title="Commands")

        self._commands: dict[str, Command] = {}
        for command in commands:
            command.register(subparsers)
            for name in (command.name, *command.aliases):
                self._commands[name] = command

    def run(self, arguments: Sequence[str] | None = None) -> int:
        """Runs the program with the given arguments (those of the process by default)
        and returns its exit status."""
        try:
            args = self._parser.parse_args(arguments)
            self._apply_global_options(args)
            self._dispatch(args)

        except argparse.ArgumentError as error:
            logger.error(error)
            return EXIT_USAGE

        except Exception as error:
            logger.exception(error, exc_info=check_debug())
            return EXIT_FAILURE

        return EXIT_SUCCESS

    def _add_global_options(self) -> None:
        """Adds the options that come before the command."""
        self._parser.add_argument("--debug", "-d", action="store_true", help="Enable debug mode and verbose logging")
        self._parser.add_argument("--registry", default=".", help="Tracker registry paths")
        self._parser.add_argument("--version", "-V", action="version", version="%(prog)s " + toolkit_version())

    @staticmethod
    def _apply_global_options(args: argparse.Namespace) -> None:
        """Passes the global options on to the toolkit: to its configuration, which the
        imports have already read from the environment, and to the environment, which
        worker processes read."""
        from vot import config, print_config

        if args.registry:
            # Relative to the current folder, and not to the workspace that reads them.
            given = [os.path.abspath(entry) for entry in args.registry.split(os.pathsep) if entry]
            inherited = [entry for entry in os.environ.get("VOT_REGISTRY", "").split(os.pathsep) if entry]
            registry = inherited + given
            os.environ["VOT_REGISTRY"] = os.pathsep.join(registry)
            config.registry = registry

        if args.debug:
            os.environ["VOT_DEBUG_MODE"] = "1"
            config.debug_mode = True
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)

        print_config()

    def _dispatch(self, args: argparse.Namespace) -> None:
        """Runs the chosen command, or prints the help if none was chosen."""
        command = self._commands.get(args.action)

        if command is None:
            self._parser.print_help()
            return

        if command.checks_updates:
            warn_about_updates()

        command.run(args)


def main() -> None:
    """Entrypoint to the toolkit Command Line Interface utility, should be executed as a
    program and provided with arguments."""
    sys.exit(Program().run())
