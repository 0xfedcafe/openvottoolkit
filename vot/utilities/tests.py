"""Unit tests for vot.utilities."""

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest


class TestParentWatchdog(unittest.TestCase):
    """:func:`vot.utilities.arm_parent_watchdog` must terminate the worker when
    its parent dies, so a SIGKILL'd ``vot`` CLI doesn't leave orphan workers
    burning CPU on a now-broken pipe."""

    def test_child_exits_when_parent_dies(self) -> None:
        """A grandchild that armed the watchdog exits shortly after its
        immediate parent is killed — the OS reparents it to init/launchd,
        ``os.getppid()`` changes, and the watchdog calls ``os._exit``."""
        import vot
        toolkit_root = os.path.dirname(os.path.dirname(vot.__file__))

        pid_fd, pid_path = tempfile.mkstemp(suffix=".pid")
        os.close(pid_fd)
        os.unlink(pid_path)

        # The grandchild arms the watchdog, records its PID and busy-waits forever.
        grandchild_code = textwrap.dedent(f"""
            import os, sys, time
            sys.path.insert(0, {toolkit_root!r})
            from vot.utilities import arm_parent_watchdog
            arm_parent_watchdog(poll_seconds=0.2)
            with open({pid_path!r}, "w") as f:
                f.write(str(os.getpid()))
            while True:
                time.sleep(0.1)
        """)
        # The parent spawns the grandchild and sleeps until the test kills it.
        parent_code = textwrap.dedent(f"""
            import subprocess, sys, time
            subprocess.Popen([sys.executable, "-c", {grandchild_code!r}])
            time.sleep(60)
        """)

        parent_proc = subprocess.Popen([sys.executable, "-c", parent_code])
        try:
            child_pid = self._wait_for_pid_file(pid_path, timeout_s=10.0)
            assert child_pid is not None, "grandchild never wrote its PID"

            parent_proc.kill()
            parent_proc.wait()

            self.assertTrue(
                self._wait_for_process_exit(child_pid, timeout_s=3.0),
                f"grandchild PID {child_pid} still alive 3s after parent SIGKILL",
            )
        finally:
            if parent_proc.poll() is None:
                parent_proc.kill()
                parent_proc.wait()
            try:
                os.unlink(pid_path)
            except OSError:
                pass

    @staticmethod
    def _wait_for_pid_file(path: str, timeout_s: float) -> int | None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with open(path) as f:
                    content = f.read().strip()
                if content:
                    return int(content)
            except OSError:
                pass
            time.sleep(0.05)
        return None

    @staticmethod
    def _wait_for_process_exit(pid: int, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            time.sleep(0.05)
        # Clean up the survivor so it doesn't linger past the test.
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return False


class TestRegistryItems(unittest.TestCase):
    """:meth:`vot.utilities.Registry.items` pairs every key with its own class."""

    def test_items_pair_keys_with_their_classes(self) -> None:
        from vot.analysis import analysis_registry

        items = list(analysis_registry.items())

        self.assertEqual({key for key, _ in items}, analysis_registry.keys())
        for key, registered in items:
            self.assertIs(registered, analysis_registry.get_class(key), key)
        # The sequence readers are tried in the order of the classes, which has to stay.
        self.assertEqual([registered for _, registered in items], list(analysis_registry.classes()))


class TestFileHash(unittest.TestCase):
    """:func:`vot.utilities.file_hash` hashes raw bytes, so the file is opened in
    binary mode (which takes no text encoding)."""

    def test_matches_hashlib(self) -> None:
        import hashlib

        from vot.utilities import file_hash

        payload = b"\x00\xffvot\n" * 100
        handle, path = tempfile.mkstemp()
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(payload)
            self.assertEqual(file_hash(path), (hashlib.md5(payload).hexdigest(), hashlib.sha1(payload).hexdigest()))
        finally:
            os.remove(path)


class TestToLogical(unittest.TestCase):
    """:func:`vot.utilities.to_logical` interprets strings and falls back to ``bool``."""

    def test_truthy_strings(self) -> None:
        from vot.utilities import to_logical
        for value in ("true", "TRUE", "1", "t", "y", "yes", "Yes"):
            self.assertTrue(to_logical(value), value)

    def test_falsey_strings(self) -> None:
        from vot.utilities import to_logical
        for value in ("false", "0", "n", "no", "", "maybe"):
            self.assertFalse(to_logical(value), value)

    def test_non_string_uses_bool(self) -> None:
        from vot.utilities import to_logical
        self.assertTrue(to_logical(1))
        self.assertFalse(to_logical(0))
        self.assertFalse(to_logical(None))
        self.assertTrue(to_logical([0]))


class TestColor(unittest.TestCase):
    """:class:`vot.utilities.draw.Color` resolution and conversions."""

    def test_resolve_palette_name(self) -> None:
        from vot.utilities.draw import Color
        self.assertEqual(Color.resolve("red"), Color(1.0, 0.0, 0.0))

    def test_resolve_unknown_name_is_black(self) -> None:
        from vot.utilities.draw import Color
        # The fallback is a proper Color, not a 4-tuple.
        self.assertEqual(Color.resolve("nosuchcolor"), Color(0.0, 0.0, 0.0))

    def test_resolve_rgb_and_rgba_tuples(self) -> None:
        from vot.utilities.draw import Color
        self.assertEqual(Color.resolve((0.1, 0.2, 0.3)), Color(0.1, 0.2, 0.3, 1.0))
        self.assertEqual(Color.resolve((0.1, 0.2, 0.3, 0.4)), Color(0.1, 0.2, 0.3, 0.4))

    def test_resolve_clamps_components(self) -> None:
        from vot.utilities.draw import Color
        self.assertEqual(Color.resolve((2.0, -1.0, 0.5)), Color(1.0, 0.0, 0.5))

    def test_resolve_passthrough(self) -> None:
        from vot.utilities.draw import Color
        color = Color(0.2, 0.4, 0.6)
        self.assertIs(Color.resolve(color), color)

    def test_conversions(self) -> None:
        from vot.utilities.draw import Color
        color = Color(1.0, 0.0, 0.5)
        self.assertEqual(color.rgb(), (1.0, 0.0, 0.5))
        self.assertEqual(color.rgba(), (1.0, 0.0, 0.5, 1.0))
        self.assertEqual(color.to_int(), (255, 0, 127, 255))
        self.assertEqual(color.to_int(128), (255, 0, 127, 128))
        self.assertEqual(color.with_alpha(0.25), Color(1.0, 0.0, 0.5, 0.25))

    def test_resolve_color_compat_returns_rgb(self) -> None:
        from vot.utilities.draw import resolve_color
        self.assertEqual(resolve_color("red"), (1.0, 0.0, 0.0))


class TestImportClass(unittest.TestCase):
    """:func:`vot.utilities.import_class` imports by dotted path and validates input."""

    def test_imports_class_by_path(self) -> None:
        from vot.utilities import import_class
        from collections import OrderedDict
        self.assertIs(import_class("collections.OrderedDict"), OrderedDict)

    def test_bare_name_raises_import_error(self) -> None:
        from vot.utilities import import_class
        with self.assertRaises(ImportError):
            import_class("OrderedDict")


class TestRequirements(unittest.TestCase):
    """The packages the toolkit imports are the packages it asks to be installed."""

    # Import name to distribution name, where the two differ.
    DISTRIBUTIONS = {
        "PIL": "pillow",
        "class_registry": "phx-class-registry",
        "cv2": "opencv-python",
        "trax": "vot-trax",
        "yaml": "pyyaml",
    }

    def test_module_level_imports_are_declared(self) -> None:
        """Every third-party module imported on loading the toolkit is listed in
        ``requirements.txt``."""
        import ast
        import re
        from pathlib import Path

        import vot

        root = Path(vot.__file__).parent
        requirements = root.parent / "requirements.txt"
        if not requirements.is_file():
            self.skipTest("requirements.txt is only part of a source checkout")
        declared = set()
        for line in requirements.read_text().splitlines():
            name = re.split(r"[<>=!~;\[ ]", line.strip(), maxsplit=1)[0]
            if name:
                declared.add(name.lower().replace("_", "-"))

        missing: dict[str, str] = {}
        for path in sorted(root.rglob("*.py")):
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    top = module.split(".")[0]
                    if top == "vot" or top in sys.stdlib_module_names:
                        continue
                    distribution = self.DISTRIBUTIONS.get(top, top).lower().replace("_", "-")
                    if distribution not in declared:
                        missing.setdefault(distribution, str(path.relative_to(root.parent)))
        self.assertEqual(missing, {}, "imported but not in requirements.txt")


class TestRetryPolicy(unittest.TestCase):
    """:class:`vot.utilities.net.RetryPolicy` says which responses are tried again and
    after how long."""

    @staticmethod
    def _response(status: int, retry_after: str | None = None):
        import requests

        response = requests.Response()
        response.status_code = status
        if retry_after is not None:
            response.headers["Retry-After"] = retry_after
        return response

    def test_transient_statuses_are_retried(self) -> None:
        from vot.utilities.net import RetryPolicy

        policy = RetryPolicy()
        for status in (429, 500, 502, 503, 504):
            self.assertTrue(policy.allows(status, 0), status)

    def test_other_statuses_are_not_retried(self) -> None:
        from vot.utilities.net import RetryPolicy

        policy = RetryPolicy()
        for status in (400, 401, 403, 404, 410, 501):
            self.assertFalse(policy.allows(status, 0), status)

    def test_retries_stop_at_the_limit(self) -> None:
        from vot.utilities.net import RetryPolicy

        policy = RetryPolicy(attempts=2)
        self.assertTrue(policy.allows(503, 1))
        self.assertFalse(policy.allows(503, 2))
        self.assertFalse(RetryPolicy(attempts=0).allows(503, 0))

    def test_delay_is_what_the_server_asks_for(self) -> None:
        from vot.utilities.net import RetryPolicy

        self.assertEqual(RetryPolicy().delay(self._response(503, "7"), 1), 7.0)
        # Also when it is longer than the cap of the back-off.
        self.assertEqual(RetryPolicy().delay(self._response(429, "120"), 4), 120.0)

    def test_delay_backs_off_exponentially_up_to_the_cap(self) -> None:
        from vot.utilities.net import RetryPolicy

        policy = RetryPolicy()
        response = self._response(503)
        delays = [policy.delay(response, attempt) for attempt in range(1, 8)]

        self.assertEqual(delays, [2, 4, 8, 16, 30, 30, 30])
        self.assertEqual(RetryPolicy(max_delay=5).delay(response, 3), 5)

    def test_retry_after_that_is_not_a_number_of_seconds_is_ignored(self) -> None:
        from vot.utilities.net import RetryPolicy

        response = self._response(503, "Wed, 21 Oct 2026 07:28:00 GMT")
        self.assertEqual(RetryPolicy().delay(response, 2), 4)


class _ScriptedResponse:
    """A response with a status, headers and the chunks of its body; the connection
    breaks after ``break_after`` chunks."""

    def __init__(self, status: int = 200, headers: dict | None = None, chunks: tuple = (),
                 break_after: int | None = None) -> None:
        self.status_code = status
        self.headers = dict(headers or {})
        self.text = ""
        self._chunks = chunks
        self._break_after = break_after

    def iter_content(self, chunk_size: int | None = None):
        import requests

        for index, chunk in enumerate(self._chunks):
            if index == self._break_after:
                raise requests.exceptions.ConnectionError("broken")
            yield chunk

    def close(self) -> None:
        pass


class _ScriptedSession:
    """Hands out scripted responses in order and keeps the headers of every request."""

    def __init__(self, *responses: _ScriptedResponse) -> None:
        self._responses = list(responses)
        self.requests: list[dict | None] = []

    def __enter__(self) -> "_ScriptedSession":
        return self

    def __exit__(self, *arguments: object) -> None:
        pass

    def get(self, url: str, stream: bool = False, headers: dict | None = None,
            allow_redirects: bool = False) -> _ScriptedResponse:
        self.requests.append(headers)
        return self._responses.pop(0)


class TestDownload(unittest.TestCase):
    """:func:`vot.utilities.net.download` on scripted sessions, without a network."""

    CONTENT = b"0123456789"

    def _download(self, *responses: _ScriptedResponse) -> tuple[bytes, _ScriptedSession, list[float]]:
        """Downloads from a scripted session; returns the bytes written, the session and
        the waits between retries."""
        import io
        from unittest import mock

        from vot.utilities.net import download

        session = _ScriptedSession(*responses)
        output = io.BytesIO()
        waits: list[float] = []

        with mock.patch("vot.utilities.net.requests.session", return_value=session), \
                mock.patch("vot.utilities.net.time.sleep", side_effect=waits.append):
            download("https://example.org/file.bin", output)

        return output.getvalue(), session, waits

    def _file(self, break_after: int | None = None) -> _ScriptedResponse:
        """A response that carries the whole content in two chunks."""
        return _ScriptedResponse(headers={"Content-Length": str(len(self.CONTENT))},
                                 chunks=(self.CONTENT[:4], self.CONTENT[4:]), break_after=break_after)

    def test_transient_status_is_waited_out(self) -> None:
        from vot import get_logger

        busy = _ScriptedResponse(503, {"Retry-After": "3"})
        limited = _ScriptedResponse(429)
        with self.assertLogs(get_logger(), "WARNING") as logs:
            content, session, waits = self._download(busy, limited, self._file())

        self.assertEqual(content, self.CONTENT)
        self.assertEqual(waits, [3.0, 4])
        self.assertEqual(len(session.requests), 3)
        self.assertIn("HTTP 503", logs.output[0])

    def test_other_status_stops_the_download(self) -> None:
        from vot.utilities.net import NetworkException

        with self.assertRaises(NetworkException):
            self._download(_ScriptedResponse(404))

    def test_broken_connection_resumes_where_it_stopped(self) -> None:
        from vot import get_logger

        # A server answers a range with 206 Partial Content and the rest of the file.
        rest = _ScriptedResponse(206, {"Content-Range": "bytes 4-9/10"}, chunks=(self.CONTENT[4:],))
        with self.assertLogs(get_logger(), "WARNING"):
            content, session, _ = self._download(self._file(break_after=1), rest)

        self.assertEqual(content, self.CONTENT)
        self.assertEqual(session.requests, [None, {"Range": "bytes=4-"}])

    def test_a_server_that_ignores_the_range_sends_the_file_again(self) -> None:
        from vot import get_logger

        # 200 OK to a range is the whole file again: it replaces what came before.
        with self.assertLogs(get_logger(), "WARNING"):
            content, session, _ = self._download(self._file(break_after=1), self._file())

        self.assertEqual(content, self.CONTENT)
        self.assertEqual(session.requests, [None, {"Range": "bytes=4-"}])

    def test_a_server_that_ignores_the_range_and_keeps_breaking_off_fails(self) -> None:
        from vot import get_logger
        from vot.utilities.net import NetworkException

        # Every answer is the whole file again, cut short after its first chunk.
        broken = [self._file(break_after=1) for _ in range(12)]
        with self.assertLogs(get_logger(), "WARNING"), self.assertRaises(NetworkException):
            self._download(*broken)

    def test_a_part_from_elsewhere_in_the_file_starts_it_over(self) -> None:
        from vot import get_logger

        # The part of a 206 must start where the received bytes end.
        elsewhere = _ScriptedResponse(206, {"Content-Range": "bytes 0-9/10"}, chunks=(self.CONTENT,))
        with self.assertLogs(get_logger(), "WARNING"):
            content, session, _ = self._download(self._file(break_after=1), elsewhere, self._file())

        self.assertEqual(content, self.CONTENT)
        self.assertEqual(session.requests, [None, {"Range": "bytes=4-"}, None])

    def test_a_restart_waits_out_a_transient_status(self) -> None:
        from vot import get_logger

        busy = _ScriptedResponse(503, {"Retry-After": "3"})
        with self.assertLogs(get_logger(), "WARNING"):
            content, session, waits = self._download(self._file(break_after=0), busy, self._file())

        self.assertEqual(content, self.CONTENT)
        self.assertEqual(waits, [3.0])
        self.assertEqual(len(session.requests), 3)

    def test_missing_length_is_an_error(self) -> None:
        from vot.utilities.net import NetworkException

        with self.assertRaises(NetworkException):
            self._download(_ScriptedResponse(chunks=(self.CONTENT,)))


class TestCommandLine(unittest.TestCase):
    """The ``vot`` program: its commands, their aliases and the exit status."""

    @staticmethod
    def _command(fails: bool = False):
        """A command that keeps the values it was run with."""
        import argparse

        from vot.utilities.cli import Command

        class Recording(Command):
            name = "record"
            aliases = ("tape",)
            help = "Record the arguments"
            checks_updates = False

            def __init__(self) -> None:
                self.runs: list[str] = []

            def configure(self, parser: argparse.ArgumentParser) -> None:
                parser.add_argument("value")

            def run(self, args: argparse.Namespace) -> None:
                self.runs.append(args.value)
                if fails:
                    raise RuntimeError("failed on purpose")

        return Recording()

    def _run(self, command, *arguments: str) -> tuple[int, str]:
        """Runs a program that has the given command only and leaves the process as it
        was; returns the exit status and what was printed."""
        import contextlib
        import io
        from unittest import mock

        from vot import get_logger
        from vot.utilities.cli import Program

        level = get_logger().level
        try:
            with mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()) as printed:
                status = Program([command]).run(list(arguments))
        finally:
            get_logger().setLevel(level)

        return status, printed.getvalue()

    def test_debug_and_registry_reach_the_configuration(self) -> None:
        """The configuration is read from the environment when the toolkit is imported,
        before the options are parsed; the options still take effect."""
        import argparse
        from unittest import mock

        from vot import config, get_logger
        from vot.utilities.cli import Program

        saved, level = (config.debug_mode, list(config.registry)), get_logger().level
        try:
            with mock.patch.dict(os.environ):
                os.environ.pop("VOT_DEBUG_MODE", None)
                Program._apply_global_options(argparse.Namespace(debug=True, registry="/trackers"))
                self.assertTrue(config.debug_mode)
                self.assertIn("/trackers", config.registry)
        finally:
            config.debug_mode, config.registry = saved
            get_logger().setLevel(level)

    def test_registry_paths_are_relative_to_the_current_folder(self) -> None:
        """Not to the workspace: ``--registry mine`` is ``./mine`` wherever the workspace is."""
        import argparse
        from unittest import mock

        from vot import config
        from vot.utilities.cli import Program
        from vot.workspace import Workspace

        saved, current = list(config.registry), os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            folder = os.path.realpath(folder)
            workspace, here = os.path.join(folder, "workspace"), os.path.join(folder, "here")
            os.makedirs(os.path.join(here, "mine"))
            os.makedirs(os.path.join(workspace, "sequences", "one"))
            for registry, tracker in ((here, "current"), (os.path.join(here, "mine"), "named")):
                with open(os.path.join(registry, "trackers.ini"), "w") as handle:
                    handle.write("[%s]\nlabel = %s\nprotocol = python\ncommand = tracker\n" % (tracker, tracker))
            with open(os.path.join(workspace, "config.yaml"), "w") as handle:
                handle.write("stack: tests/basic\nregistry: []\n")
            # One sequence, described by its metadata only; it is not read here.
            with open(os.path.join(workspace, "sequences", "list.txt"), "w") as handle:
                handle.write("one\n")
            with open(os.path.join(workspace, "sequences", "one", "sequence"), "w") as handle:
                handle.write("name=one\nfps=30\nformat=default\nchannels.color=color/%08d.jpg\n"
                             "length=2\nwidth=16\nheight=12\n")
            with open(os.path.join(workspace, "sequences", "one", "groundtruth.txt"), "w") as handle:
                handle.write("1,1,4,4\n2,2,4,4\n")

            try:
                os.chdir(here)
                with mock.patch.dict(os.environ):
                    os.environ.pop("VOT_REGISTRY", None)
                    options = argparse.Namespace(debug=False, registry=os.pathsep.join([".", "mine"]))
                    Program._apply_global_options(options)
                    self.assertEqual(list(config.registry), [here, os.path.join(here, "mine")])
                    self.assertEqual(os.environ["VOT_REGISTRY"], os.pathsep.join(config.registry))
                    found = Workspace.load(workspace).registry.identifiers()
            finally:
                os.chdir(current)
                config.registry = saved

        self.assertEqual(sorted(found), ["current", "named"])

    def test_evaluate_warns_about_sequences_the_dataset_does_not_have(self) -> None:
        from types import SimpleNamespace
        from typing import cast

        from vot.utilities.cli.workspace import EvaluateCommand
        from vot.workspace import Workspace

        dataset = [SimpleNamespace(name="first"), SimpleNamespace(name="second")]
        workspace = cast(Workspace, SimpleNamespace(dataset=dataset))

        with self.assertLogs("vot", level="WARNING") as logs:
            selected = EvaluateCommand._sequences(workspace, "first,frist")

        self.assertEqual(selected, dataset[:1])
        self.assertIn("frist", logs.output[0])

        with self.assertNoLogs("vot", level="WARNING"):
            self.assertEqual(EvaluateCommand._sequences(workspace, None), dataset)

    def test_the_sequences_of_a_workspace_are_where_its_configuration_says(self) -> None:
        from vot.utilities.cli.base import sequences_directory

        with tempfile.TemporaryDirectory() as workspace:
            self.assertEqual(sequences_directory(workspace), os.path.join(workspace, "sequences"))
            for configured, expected in (("/data/vot2022", "/data/vot2022"), ("data", os.path.join(workspace, "data"))):
                with open(os.path.join(workspace, "config.yaml"), "w") as handle:
                    handle.write("stack: vot2022/shortterm\nsequences: {}\n".format(configured))
                self.assertEqual(sequences_directory(workspace), expected)

    def test_command_runs_by_name_and_by_alias(self) -> None:
        command = self._command()

        self.assertEqual(self._run(command, "record", "one")[0], 0)
        self.assertEqual(self._run(command, "tape", "two")[0], 0)
        self.assertEqual(command.runs, ["one", "two"])

    def test_no_command_prints_the_help(self) -> None:
        command = self._command()

        status, printed = self._run(command)

        self.assertEqual(status, 0)
        self.assertIn("Record the arguments", printed)
        self.assertEqual(command.runs, [])

    def test_failing_command_gives_a_failure_status(self) -> None:
        from vot import get_logger

        with self.assertLogs(get_logger(), "ERROR"):
            status, _ = self._run(self._command(fails=True), "record", "one")

        self.assertEqual(status, 1)

    def test_every_command_and_action_has_a_name_of_its_own(self) -> None:
        from vot.utilities.cli import COMMANDS, SEQUENCE_ACTIONS

        for group in (COMMANDS, SEQUENCE_ACTIONS):
            names = [name for command in group for name in (command.name, *command.aliases)]
            self.assertEqual(len(names), len(set(names)))

    def test_size_range_is_parsed_from_its_three_parts(self) -> None:
        import argparse

        from vot.utilities.cli import SizeRange

        self.assertEqual(SizeRange.parse("4.5:12:small").as_tuple(), (4.5, 12.0, "small"))
        with self.assertRaises(argparse.ArgumentTypeError):
            SizeRange.parse("4.5:12")

    def test_painter_colours_only_when_enabled(self) -> None:
        import colorama

        from vot.utilities.cli import Painter

        painted = colorama.Fore.RED + "text" + colorama.Style.RESET_ALL

        self.assertEqual(Painter(False).paint("text", colorama.Fore.RED), "text")
        self.assertEqual(Painter(True).paint("text", colorama.Fore.RED), painted)

    def test_sequence_listing_marks_inferred_lengths(self) -> None:
        import contextlib
        import io

        from vot.dataset.preparation import SequenceInfo
        from vot.utilities.cli import Painter, SequenceListPrinter

        infos = [SequenceInfo("declared", True, ["color"], 20, None, True),
                 SequenceInfo("inferred", True, [], None, 300, False)]

        with contextlib.redirect_stdout(io.StringIO()) as printed:
            SequenceListPrinter("/data", infos, Painter(False)).print()

        lines = printed.getvalue().splitlines()
        self.assertEqual(lines[1], "Sequences in /data (2)")
        self.assertEqual(lines[3], "  declared   color       20 frames   groundtruth")
        self.assertEqual(lines[4], "  inferred   -       ~  300 frames   no groundtruth")
        self.assertTrue(lines[6].startswith("  ~ frame count inferred"))
