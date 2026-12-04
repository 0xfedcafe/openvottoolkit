"""Cross-validation of this toolkit against the official VOT toolkit 0.9.0 and
vot-toolkit 0.7.1.

The same trackers run on the same datasets with every toolkit; the trajectories they
write are compared byte for byte, and the results of this toolkit are scored by all
three. README.md describes the setup, the work it does and how to read the outcome.

    crossval.py plan [--dataset LABEL[:EXPERIMENT+...[:TRACKER+...]]]... [--toolkits fork,upstream,pypi071]
    crossval.py download <label>
    crossval.py prepare <label>
    crossval.py run <label> <experiment> <tracker> <toolkit> <shard>
    crossval.py finish <label> <experiments> <trackers> [--pairs a:b,...]
    crossval.py status
    crossval.py summary

Every command takes --root (or CROSSVAL_ROOT), the folder that setup.sh filled, and
--run (or CROSSVAL_RUN, default "main"), the name of a round of tasks: a round keeps its
tasks, workspaces and reports in <root>/runs/<run>.
"""
import argparse
import filecmp
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeGuard

import yaml

HERE = Path(__file__).resolve().parent

TOOLKITS = ("fork", "upstream", "pypi071")
OTHERS = ("upstream", "pypi071")
TITLES = {"fork": "this toolkit", "upstream": "0.9.0", "pypi071": "0.7.1"}

#: The shard of a few short sequences that every toolkit runs when the whole dataset
#: runs only with this toolkit.
CHECK = "check"

#: Cost of a task that needs a whole worker: a real-time experiment is timed, so nothing
#: else may run beside it.
EXCLUSIVE = 99

#: Values that differ by no more than this agree.
TOLERANCE = 1e-9


def is_mapping(value: object) -> TypeGuard[dict[Any, Any]]:
    return isinstance(value, dict)


def is_sequence(value: object) -> TypeGuard[list[Any]]:
    return isinstance(value, list)


def as_dict(value: object) -> dict[str, Any]:
    """A mapping read from JSON or YAML, with its keys as strings; empty if it is none."""
    return {str(key): item for key, item in value.items()} if is_mapping(value) else {}


def as_list(value: object) -> list[Any]:
    """A list read from JSON or YAML; empty if it is none."""
    return value if is_sequence(value) else []


# -- the benchmarks -------------------------------------------------------------------

@dataclass(frozen=True)
class Benchmark:
    """A dataset, the experiments of its stack that run on it and the trackers.

    With ``check`` at zero every toolkit runs every shard. Otherwise this toolkit runs
    the shards and the others run the check shard, made of the ``check`` shortest
    sequences (with several targets if ``multi``), for ``check_experiments``. A
    ``variant`` tracker also runs the check shard, with this toolkit, and its trajectories
    are compared with those of the first tracker.
    """
    label: str
    stack: str
    experiments: tuple[str, ...]
    trackers: tuple[str, ...]
    shards: int
    download: str = "initialize"
    gpu: bool = False
    check: int = 0
    check_experiments: tuple[str, ...] = ()
    multi: bool = False
    variant: str | None = None

    @property
    def pool(self) -> str:
        return "gpu" if self.gpu else "cpu"


#: Datasets that are fetched with several connections at once (fetch.py) instead of
#: `vot initialize`, which downloads one sequence at a time.
LARGE = "fetch"

BENCHMARKS = [
    Benchmark("vot2013", "vot2013", ("baseline",), ("asms", "ncc"), 2),
    Benchmark("vot2014", "vot2014", ("baseline",), ("asms", "ncc"), 3),
    Benchmark("vot2015", "vot2015/rgb", ("baseline",), ("asms", "ncc"), 6),
    Benchmark("vot2016", "vot2016/rgb", ("baseline", "unsupervised"), ("asms", "ncc"), 6),
    Benchmark("vot2017", "vot2017", ("baseline", "realtime", "unsupervised"), ("asms", "ncc"), 6),
    Benchmark("vot2018st", "vot2018/shortterm", ("baseline", "realtime", "unsupervised"), ("asms",), 6),
    Benchmark("vot2019", "vot2019/shortterm", ("baseline", "realtime", "unsupervised"), ("asms", "ncc"), 6),
    Benchmark("vot2021", "vot2021/shortterm", ("baseline", "realtime", "unsupervised"), ("asms", "ncc"), 6),
    Benchmark("vot2022box", "vot2022/shorttermbox", ("baseline", "realtime", "unsupervised"), ("asms", "ncc"), 6),
    # The thermal sequences of 2016 have only the ir channel, so the colour trackers stay out.
    Benchmark("vot2016tir", "vot2016/tir", ("baseline",), ("ncc_ir",), 3),
    # Images directly in the sequence folder: only this toolkit reads this layout, and it
    # reads them as the color channel.
    Benchmark("vot2015tir", "vot2015/tir", ("baseline",), ("ncc", "asms"), 1),
    # The dataset served for this stack has no anchors, so no toolkit can run it.
    Benchmark("vot2019rgbtir", "vot2019/rgbtir", ("baseline",), ("ncc", "ncc_ir", "asms"), 6),
    Benchmark("vot2020rgbtir", "vot2020/rgbtir", ("baseline",), ("ncc", "ncc_ir", "asms"), 6),
    Benchmark("vot2018lt", "vot2018/longterm", ("longterm", "redetection"), ("ncc", "asms"), 7, LARGE),
    Benchmark("vot2019lt", "vot2019/longterm", ("longterm", "redetection"), ("ncc",), 10, LARGE),
    Benchmark("vot2022lt", "vot2022/longterm", ("longterm", "redetection"), ("ncc",), 10, LARGE),
    Benchmark("vot2019rgbd", "vot2019/rgbd", ("rgbd-unsupervised",), ("ncc", "ncc_depth"), 8, LARGE),
    Benchmark("vot2022rgbd", "vot2022/rgbd", ("baseline",), ("ncc", "ncc_depth"), 8, LARGE),
    Benchmark("vot2022depth", "vot2022/depth", ("baseline",), ("ncc_depth",), 8, LARGE),
    Benchmark("vot2020st", "vot2020/shortterm", ("baseline",), ("dam4sam_st",), 12,
              gpu=True, check=3, check_experiments=("unsupervised", "baseline")),
    Benchmark("vot2022st", "vot2022/shortterm", ("baseline", "realtime"), ("dam4sam_st",), 12,
              gpu=True, check=3, check_experiments=("unsupervised", "baseline"), variant="dam4sam_official"),
    Benchmark("votstval", "vots2025/votstval", ("baseline",), ("dam4sam", "dam4sam_t", "rmem"), 14,
              gpu=True, check=2, check_experiments=("baseline",), multi=True, variant="dam4sam_keepall"),
    # DAVIS comes in its own format and runs as one shard, with every toolkit.
    Benchmark("davis2017val", "davis2017val", ("baseline",), ("dam4sam",), 1, gpu=True),
]
# OTB100 is left out: its official host (cvlab.hanyang.ac.kr) answers 404 since 2026.

BY_LABEL = {benchmark.label: benchmark for benchmark in BENCHMARKS}


# -- where things are -----------------------------------------------------------------

@dataclass(frozen=True)
class Setup:
    """The folders and programs of a cross-validation, from <root>/crossval.yaml.

    Every key of the file is optional; a relative path is taken from the root:

        data: data                       # one folder per dataset label
        registry: trackers.ini           # the trackers, see trackers/trackers.ini.in
        python:                          # an interpreter with each toolkit
          fork: venvs/fork/bin/python
          upstream: venvs/upstream/bin/python
          pypi071: venvs/pypi071/bin/python
    """
    root: Path
    run: Path
    data: Path
    registry: Path
    python: dict[str, Path]

    @staticmethod
    def load(root: Path, run: str) -> "Setup":
        config = root / "crossval.yaml"
        settings = as_dict(yaml.safe_load(config.read_text())) if config.is_file() else {}

        def where(value: object, default: str) -> Path:
            path = Path(str(value)) if value is not None else Path(default)
            return path if path.is_absolute() else root / path

        chosen = as_dict(settings.get("python"))
        python = {toolkit: where(chosen.get(toolkit), f"venvs/{toolkit}/bin/python") for toolkit in TOOLKITS}
        return Setup(root, root / "runs" / run, where(settings.get("data"), "data"),
                     where(settings.get("registry"), "trackers.ini"), python)

    @property
    def tasks(self) -> Path:
        return self.run / "jobs" / "tasks.tsv"

    @property
    def claims(self) -> Path:
        return self.run / "jobs" / "claims"

    @property
    def done(self) -> Path:
        return self.run / "jobs" / "done"

    def compare(self, label: str) -> Path:
        return self.run / "compare" / label

    def sequences(self, label: str) -> Path:
        return self.data / label / "sequences"

    def shard(self, label: str, shard: str) -> Path:
        sequences = self.sequences(label)
        if not (sequences / "list.txt").is_file():
            return sequences          # a dataset in its own format runs as one shard
        return self.run / "shards" / label / shard

    def show(self, path: Path) -> str:
        """A path for the reports: relative to the root when it is under it."""
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


_STACKS: dict[str, Path] = {}


def stacks(setup: Setup, toolkit: str) -> Path:
    """Folder of the stacks of a toolkit, found without importing it."""
    if toolkit not in _STACKS:
        found = subprocess.run(
            [str(setup.python[toolkit]), "-c",
             "import importlib.util as u; print(list(u.find_spec('vot').submodule_search_locations)[0])"],
            capture_output=True, text=True, check=True)
        _STACKS[toolkit] = Path(found.stdout.strip()) / "stack"
    return _STACKS[toolkit]


# -- the plan -------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    """One line of jobs/tasks.tsv, see worker.py."""
    identifier: str
    pool: str
    cost: int
    needs: tuple[str, ...]
    command: str

    def line(self) -> str:
        return "\t".join([self.identifier, self.pool, str(self.cost), ",".join(self.needs) or "-", self.command])


def selection(specifications: list[str] | None) -> list[tuple[Benchmark, tuple[str, ...]]]:
    """The benchmarks chosen with --dataset, each with the experiments to run. A choice of
    trackers gives a copy of the benchmark with only those."""
    if not specifications:
        return [(benchmark, benchmark.experiments) for benchmark in BENCHMARKS]
    chosen: list[tuple[Benchmark, tuple[str, ...]]] = []
    for specification in specifications:
        label, _, rest = specification.partition(":")
        experiments, _, trackers = rest.partition(":")
        if label not in BY_LABEL:
            raise SystemExit(f"unknown dataset {label}; known: {', '.join(BY_LABEL)}")
        benchmark = BY_LABEL[label]
        wanted = tuple(experiments.split("+")) if experiments else benchmark.experiments
        unknown = [name for name in wanted if name not in benchmark.experiments]
        if unknown:
            raise SystemExit(f"{label} has no experiment {', '.join(unknown)}")
        if trackers:
            names = tuple(trackers.split("+"))
            unknown = [name for name in names if name not in benchmark.trackers]
            if unknown:
                raise SystemExit(f"{label} has no tracker {', '.join(unknown)}")
            # The variant is compared with the first tracker, so it goes only with it.
            first = names[0] == benchmark.trackers[0]
            benchmark = replace(benchmark, trackers=names, variant=benchmark.variant if first else None)
        chosen.append((benchmark, wanted))
    return chosen


def plan(setup: Setup, arguments: argparse.Namespace) -> int:
    if setup.tasks.exists():
        raise SystemExit(f"{setup.show(setup.tasks)} exists: start another round with --run <name>")
    toolkits = tuple(arguments.toolkits.split(","))
    if "fork" not in toolkits or any(toolkit not in TOOLKITS for toolkit in toolkits):
        raise SystemExit(f"--toolkits takes fork and any of {', '.join(OTHERS)}")
    used = stacks(setup, "fork").parent.resolve()
    if used != HERE.parent / "vot":
        print(f"warning: the fork interpreter imports vot from {used}, not from this checkout ({HERE.parent / 'vot'})")

    me = f"{setup.python['fork']} {HERE / 'crossval.py'} --root {setup.root} --run {setup.run.name}"
    tasks: list[Task] = []

    def task(identifier: str, pool: str, cost: int, needs: list[str], command: str) -> str:
        tasks.append(Task(identifier, pool, cost, tuple(needs), f"{me} {command}"))
        return identifier

    for benchmark, experiments in selection(arguments.dataset):
        label = benchmark.label
        # A download waits on the network: cost 0, so it runs beside the tracking tasks. Both
        # go to the pool of the benchmark, so that a GPU worker alone can do a GPU benchmark.
        downloaded = task(f"download.{label}", benchmark.pool, 0, [], f"download {label}")
        prepared = task(f"prepare.{label}", benchmark.pool, 1, [downloaded], f"prepare {label}")
        runs: list[str] = []

        def run(tracker: str, experiment: str, shard: str, toolkit: str) -> None:
            cost = EXCLUSIVE if experiment == "realtime" else 1
            runs.append(task(f"run.{label}.{tracker}.{experiment}.{shard}.{toolkit}", benchmark.pool, cost, [prepared],
                             f"run {label} {experiment} {tracker} {toolkit} {shard}"))

        everyone = toolkits if not benchmark.check else ("fork",)
        for tracker in benchmark.trackers:
            for experiment in experiments:
                for index in range(benchmark.shards):
                    for toolkit in everyone:
                        run(tracker, experiment, f"s{index}", toolkit)
        # All check experiments for a whole benchmark, the chosen ones for a part of it.
        whole = set(experiments) == set(benchmark.experiments)
        checked = [experiment for experiment in benchmark.check_experiments if whole or experiment in experiments]
        for experiment in checked if benchmark.check else []:
            for toolkit in toolkits:
                run(benchmark.trackers[0], experiment, CHECK, toolkit)
        pairs = ""
        if benchmark.variant and "baseline" in checked:
            run(benchmark.variant, "baseline", CHECK, "fork")
            pairs = f" --pairs {benchmark.trackers[0]}:{benchmark.variant}"
        task(f"finish.{label}", benchmark.pool, 1, runs,
             f"finish {label} {','.join(experiments)} {','.join(benchmark.trackers)}{pairs}")

    # Workers take ready tasks in file order: downloads and the quick prepare tasks first,
    # so that a GPU dataset is never waiting behind hundreds of CPU runs.
    order = {"download": 0, "prepare": 1, "run": 2, "finish": 3}
    tasks.sort(key=lambda task: order[task.identifier.split(".", 1)[0]])
    setup.tasks.parent.mkdir(parents=True, exist_ok=True)
    setup.tasks.write_text("".join(task.line() + "\n" for task in tasks))
    pools: dict[str, int] = {}
    for task_ in tasks:
        pools[task_.pool] = pools.get(task_.pool, 0) + 1
    print(f"{len(tasks)} tasks written to {setup.show(setup.tasks)}: {pools}")
    return 0


# -- datasets -------------------------------------------------------------------------

def download(setup: Setup, arguments: argparse.Namespace) -> int:
    benchmark = BY_LABEL[arguments.label]
    workspace = setup.data / benchmark.label
    marker = workspace / "DOWNLOADED"
    if marker.exists():
        print(f"{benchmark.label}: already downloaded")
        return 0
    if benchmark.download == LARGE:
        command = [str(HERE / "fetch.py"), str(stacks(setup, "fork") / (benchmark.stack + ".yaml")),
                   str(workspace / "sequences"), "--jobs", str(arguments.jobs)]
    else:
        command = ["-m", "vot", "initialize", benchmark.stack, "--workspace", str(workspace)]
    code = subprocess.run([str(setup.python["fork"]), *command]).returncode
    sequences = setup.sequences(benchmark.label)
    count = sum(1 for path in sequences.iterdir() if path.is_dir()) if sequences.is_dir() else 0
    print(f"{benchmark.label}: exit {code}, {count} sequence folders")
    if code == 0 and count > 0:
        marker.touch()
        return 0
    # The prepare task waits for this one: it must fail if there is nothing to prepare.
    return code or 1


def frames(directory: Path) -> int:
    """Number of frames of a sequence, from the lines of its first groundtruth file."""
    for name in sorted(os.listdir(directory)):
        if name.startswith("groundtruth") and name.endswith(".txt"):
            with open(directory / name) as handle:
                return sum(1 for _ in handle)
    return 0


def targets(directory: Path) -> int:
    """Number of targets: groundtruth_<id>.txt files (VOTS names them object1, ...), but
    not the region to ignore (groundtruth__ignore.txt)."""
    return sum(1 for name in os.listdir(directory)
               if re.fullmatch(r"groundtruth_\w+\.txt", name) and name != "groundtruth__ignore.txt")


def prepare(setup: Setup, arguments: argparse.Namespace) -> int:
    """Splits a dataset into shards of about the same number of frames, as folders of
    links to the sequences, and picks the check shard."""
    benchmark = BY_LABEL[arguments.label]
    sequences = setup.sequences(benchmark.label)
    if not (sequences / "list.txt").is_file():
        print(f"{benchmark.label}: no list.txt, the dataset runs as one shard")
        return 0
    names = [line.strip() for line in (sequences / "list.txt").read_text().splitlines() if line.strip()]
    lengths = {name: frames(sequences / name) for name in names}

    # Longest first onto the shard with the fewest frames.
    shards: list[list[str]] = [[] for _ in range(benchmark.shards)]
    load = [0] * benchmark.shards
    for name in sorted(names, key=lambda name: -lengths[name]):
        index = load.index(min(load))
        shards[index].append(name)
        load[index] += lengths[name]
    groups = {f"s{index}": members for index, members in enumerate(shards)}
    if benchmark.check:
        eligible = [name for name in names if not benchmark.multi or targets(sequences / name) > 1]
        groups[CHECK] = sorted(eligible, key=lambda name: lengths[name])[:benchmark.check]
        if not groups[CHECK]:
            raise SystemExit(f"{benchmark.label}: no sequence for the check shard")

    root = setup.run / "shards" / benchmark.label
    if root.exists():
        raise SystemExit(f"{setup.show(root)} exists")
    for shard, members in groups.items():
        directory = root / shard
        directory.mkdir(parents=True)
        for name in members:
            (directory / name).symlink_to(sequences / name, target_is_directory=True)
        (directory / "list.txt").write_text("".join(name + "\n" for name in sorted(members)))
        print(f"{shard}: {len(members)} sequences, {sum(lengths[name] for name in members)} frames")
    return 0


# -- runs -----------------------------------------------------------------------------

def set_aside(path: Path) -> None:
    """Renames what an earlier attempt left, so that nothing is overwritten or lost."""
    if path.exists():
        path.rename(path.with_name(path.name + time.strftime(".old-%Y%m%d-%H%M%S")))


def make_view(setup: Setup, view: Path, toolkit: str, stack: str, experiments: list[str], sequences: Path) -> str | None:
    """Creates an empty workspace for one toolkit; returns why it cannot, or None."""
    source = stacks(setup, toolkit) / (stack + ".yaml")
    if not source.is_file():
        return f"{TITLES[toolkit]} has no stack {stack}"
    definition = yaml.safe_load(source.read_text())
    missing = [name for name in experiments if name not in definition["experiments"]]
    if missing:
        return f"the stack {stack} of {TITLES[toolkit]} has no experiment {', '.join(missing)}"
    set_aside(view)
    view.mkdir(parents=True)
    definition.pop("dataset", None)
    definition["experiments"] = {name: definition["experiments"][name] for name in experiments}
    (view / "stack.yaml").write_text(yaml.safe_dump(definition, sort_keys=False))
    (view / "config.yaml").write_text(yaml.safe_dump(
        {"registry": [str(setup.registry)], "stack": "./stack.yaml", "sequences": str(sequences)}, sort_keys=False))
    (view / "results").mkdir()
    return None


def vot(setup: Setup, toolkit: str, view: Path, *arguments: str) -> int:
    """Runs the command line of a toolkit in a workspace; its output goes to <command>.log
    and its exit code to EXIT. The worker sets CROSSVAL_THREADS to the share of the CPUs
    the task may use."""
    threads = os.environ.get("CROSSVAL_THREADS", "2")
    environment = dict(os.environ, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    command = [str(setup.python[toolkit]), "-m", "vot", *arguments]
    with open(view / (arguments[0] + ".log"), "w") as log:
        done = subprocess.run(command, cwd=view, stdout=log, stderr=subprocess.STDOUT, env=environment)
    (view / "EXIT").write_text(f"{done.returncode}\n")
    return done.returncode


def run(setup: Setup, arguments: argparse.Namespace) -> int:
    """Evaluates one tracker on one experiment and shard with one toolkit, in a workspace
    of its own under the comparison folder."""
    benchmark = BY_LABEL[arguments.label]
    view = setup.compare(benchmark.label) / arguments.toolkit / f"{arguments.tracker}.{arguments.experiment}.{arguments.shard}"
    reason = make_view(setup, view, arguments.toolkit, benchmark.stack, [arguments.experiment],
                       setup.shard(benchmark.label, arguments.shard))
    if reason:
        print(f"skipped: {reason}")
        return 0
    code = vot(setup, arguments.toolkit, view, "evaluate", "--workspace", str(view), arguments.tracker)
    written = sum(1 for _ in (view / "results").rglob("*.bin"))
    print(f"{TITLES[arguments.toolkit]}: evaluate exited with {code}; {written} trajectories in {setup.show(view)}")
    # A toolkit that cannot run an experiment is a finding, not a failed task: finish,
    # status and summary report it.
    return 0


# -- comparing ------------------------------------------------------------------------

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def last_line(view: Path) -> str:
    """The last line the toolkit printed in a workspace, usually why it stopped."""
    for name in ("evaluate.log", "analysis.log"):
        log = view / name
        if log.is_file():
            lines = [ANSI.sub("", line).strip() for line in log.read_text(errors="replace").splitlines()]
            lines = [line for line in lines if line and not re.fullmatch(r"\d+ %", line)]
            return lines[-1][:300] if lines else ""
    return ""


def exit_code(view: Path) -> str:
    return (view / "EXIT").read_text().strip() if (view / "EXIT").is_file() else "not run"


def views(directory: Path, pattern: str = "*") -> list[Path]:
    """The workspaces of tasks in a folder, <tracker>.<experiment>.<shard>, without the
    ones an earlier attempt left (set_aside)."""
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob(pattern) if path.is_dir() and len(path.name.split(".")) == 3)


def trajectories(view: Path) -> list[Path]:
    return sorted(path.relative_to(view) for path in (view / "results").rglob("*.bin"))


@dataclass
class Comparison:
    """The trajectories of one workspace of this toolkit against another workspace: how
    many there are, how many the other has identical, different or not at all, and how
    many it wrote."""
    reference: int = 0
    identical: int = 0
    different: int = 0
    missing: int = 0
    written: int = 0


def compare_views(mine: Path, theirs: Path, notes: list[str], trackers: tuple[str, str] | None = None) -> Comparison:
    """Compares the trajectories byte for byte; names the ones that differ in `notes`. For
    two trackers, `trackers` names the folders of both under results/."""
    reference = trajectories(mine)
    found = Comparison(reference=len(reference), written=len(trajectories(theirs)))
    for path in reference:
        other = path
        if trackers and path.parts[:2] == ("results", trackers[0]):
            other = Path("results", trackers[1], *path.parts[2:])
        if not (theirs / other).is_file():
            found.missing += 1
            notes.append(f"missing {other}")
        elif filecmp.cmp(mine / path, theirs / other, shallow=False):
            found.identical += 1
        else:
            found.different += 1
            notes.append(f"different {path}")
    return found


def machine(setup: Setup, identifier: str) -> str | None:
    """The CPU (and GPU) a task ran on, as the worker wrote it."""
    done = setup.done / identifier
    if not done.is_file():
        return None
    try:
        record = as_dict(json.loads(done.read_text()))
    except json.JSONDecodeError:
        return None
    parts = [str(record[key]) for key in ("cpu", "gpu") if record.get(key)]
    return " / ".join(parts) or None


def machines(setup: Setup, label: str, view: str, toolkit: str) -> str:
    """Whether this toolkit and another ran a task on the same machine: ``same``, both
    machines, or ``unknown``."""
    mine = machine(setup, f"run.{label}.{view}.fork")
    theirs = machine(setup, f"run.{label}.{view}.{toolkit}")
    if mine is None or theirs is None:
        return "unknown"
    return "same" if mine == theirs else f"{mine} vs {theirs}"


def describe(setup: Setup, toolkit: str, view: Path) -> dict[str, list[list[str | None]]]:
    """Names of the values of every analysis, from the toolkit itself (describe.py)."""
    done = subprocess.run([str(setup.python[toolkit]), str(HERE / "describe.py"), str(view)],
                          capture_output=True, text=True, cwd=view)
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        return {}
    names: dict[str, list[list[str | None]]] = {}
    for experiment, analyses in as_dict(json.loads(lines[-1])).items():
        names[experiment] = [[None if name is None else str(name) for name in as_list(analysis)]
                             for analysis in as_list(analyses)]
    return names


def numbers(value: object) -> Iterator[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)
    else:
        for item in as_list(value):
            yield from numbers(item)


def leaves(value: object, key: str, out: dict[str, float]) -> None:
    """Flattens a value to named numbers; a long curve becomes its length and sum."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        out[key] = float(value)
    elif is_sequence(value):
        found = list(numbers(value))
        if len(found) > 12:
            out[key + " [points]"] = float(len(found))
            out[key + " [sum]"] = sum(found)
        else:
            for index, item in enumerate(value):
                leaves(item, f"{key} [{index}]", out)


def value_names(names: list[str | None] | None, count: int) -> list[str]:
    """A key for every value of an analysis row: the toolkit's name for it, or for the
    values it leaves unnamed, their order among those."""
    if names is None or len(names) != count:
        return [f"#{index}" for index in range(count)]
    keys: list[str] = []
    unnamed = 0
    for name in names:
        if name is None:
            keys.append(f"(unnamed {unnamed})")
            unnamed += 1
        else:
            keys.append(name)
    return keys


def spread_of(values: list[float]) -> float | None:
    """How far apart the toolkits' values for one score are, or None if only one toolkit
    computed it. NaN agrees with NaN only, and equal infinities agree."""
    if len(values) < 2:
        return None
    missing = [math.isnan(value) for value in values]
    if all(missing):
        return 0.0
    if any(missing):
        return math.inf
    if len(set(values)) == 1:
        return 0.0
    return max(values) - min(values)


def read_scores(view: Path, names: dict[str, list[list[str | None]]]) -> dict[str, float]:
    """Every value in the JSON document of `vot analysis`, keyed by experiment, analysis,
    tracker and the name of the value."""
    document = view / "analysis" / "compare.json"
    if not document.is_file():
        return {}
    loaded = as_dict(json.loads(document.read_text()))
    # The toolkits write the trackers as a mapping from identifier to definition.
    listed = loaded.get("trackers")
    trackers = [str(tracker) for tracker in (list(as_dict(listed)) or as_list(listed))]
    out: dict[str, float] = {}
    for experiment, content in as_dict(loaded.get("results")).items():
        part = as_dict(content)
        analyses = as_list(as_dict(part.get("parameters")).get("analyses"))
        experiment_names = names.get(experiment, [])
        for index, (analysis, rows) in enumerate(zip(analyses, as_list(part.get("results")))):
            parameters = as_dict(analysis)
            title = parameters.get("name") or str(parameters.get("type", "?")).rsplit(".", 1)[-1]
            row_names = experiment_names[index] if index < len(experiment_names) else None
            for tracker, row in zip(trackers, as_list(rows)):
                values = as_list(row)
                for key, value in zip(value_names(row_names, len(values)), values):
                    leaves(value, f"{experiment} / {title} / {tracker} / {key}", out)
    return out


def finish(setup: Setup, arguments: argparse.Namespace) -> int:
    """Compares the trajectories of the toolkits on one benchmark, scores the results of
    this toolkit with each toolkit, and writes ``finish.txt`` and ``finish.json``."""
    benchmark = BY_LABEL[arguments.label]
    label = benchmark.label
    experiments, trackers = arguments.experiments.split(","), arguments.trackers.split(",")
    compare = setup.compare(label)
    report: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        report.append(text)

    # This toolkit's results of every shard, together.
    merged = compare / "results"
    set_aside(merged)
    copied = 0
    for view in [path for path in views(compare / "fork") if re.fullmatch(r"s\d+", path.name.rsplit(".", 1)[-1])]:
        for sequence in sorted((view / "results").glob("*/*/*")):
            target = merged / sequence.relative_to(view / "results")
            if sequence.is_dir() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(sequence, target)
                copied += 1
    say(f"== {label}: results of {copied} sequences of this toolkit in {setup.show(merged)}")

    failures: list[dict[str, str]] = []
    for view in views(compare / "fork"):
        if exit_code(view) != "0":
            failures.append({"view": view.name, "exit": exit_code(view), "message": last_line(view)})
    say(f"== this toolkit: {len(failures)} of {len(views(compare / 'fork'))} evaluations failed")
    for failure in failures:
        say(f"    {failure['view']}: exit {failure['exit']}: {failure['message']}")

    say("== trajectories of this toolkit that the other toolkit wrote identically")
    comparisons: list[dict[str, object]] = []
    totals = {toolkit: Comparison() for toolkit in OTHERS}
    for view in views(compare / "fork"):
        for toolkit in OTHERS:
            theirs = compare / toolkit / view.name
            if not theirs.is_dir():
                continue
            notes: list[str] = []
            found = compare_views(view, theirs, notes)
            # A toolkit that wrote fewer trajectories usually says why in its last line.
            message = last_line(theirs) if found.missing else ""
            where = machines(setup, label, view.name, toolkit)
            comparisons.append({"view": view.name, "toolkit": toolkit, **vars(found), "exit": exit_code(theirs),
                                "message": message, "machines": where, "notes": notes[:5]})
            total = totals[toolkit]
            for key, value in vars(found).items():
                setattr(total, key, getattr(total, key) + value)
            say(f"{view.name:44} {TITLES[toolkit]:6} {found.identical:5} of {found.reference:5} identical, "
                f"{found.written:5} written, exit {exit_code(theirs)}, machines: {where}")
            if message:
                say(f"    says: {message}")
            for note in notes[:5]:
                say(f"    {note}")
    for toolkit, total in totals.items():
        say(f"TOTAL {TITLES[toolkit]:6} {total.identical} of {total.reference} identical, {total.different} different, "
            f"{total.missing} missing")

    pairs: list[dict[str, object]] = []
    for pair in filter(None, (arguments.pairs or "").split(",")):
        first, second = pair.split(":")
        for view in views(compare / "fork", f"{second}.*"):
            reference = compare / "fork" / view.name.replace(second, first, 1)
            if reference.is_dir():
                notes = []
                found = compare_views(reference, view, notes, (first, second))
                pairs.append({"first": first, "second": second, "view": view.name, **vars(found)})
                say(f"PAIR {first} vs {second} {view.name}: {found.identical} of {found.reference} identical "
                    f"({found.written} written)")
                for note in notes[:5]:
                    say(f"    {note}")

    # Scores: the results of this toolkit, analysed by each toolkit.
    scores: dict[str, dict[str, float]] = {}
    analyses: dict[str, str] = {}
    for toolkit in TOOLKITS:
        view = compare / "score" / toolkit
        reason = make_view(setup, view, toolkit, benchmark.stack, experiments, setup.sequences(label))
        if reason:
            analyses[toolkit] = f"not scored: {reason}"
            say(f"{TITLES[toolkit]}: {analyses[toolkit]}")
            continue
        for tracker in trackers:
            for experiment in experiments:
                source = merged / tracker / experiment
                if source.is_dir():
                    shutil.copytree(source, view / "results" / tracker / experiment)
        code = vot(setup, toolkit, view, "analysis", "--workspace", str(view), "--format", "json", "--name", "compare", *trackers)
        scores[toolkit] = read_scores(view, describe(setup, toolkit, view))
        analyses[toolkit] = f"exit {code}" + ("" if code == 0 else f": {last_line(view)}")
        say(f"{TITLES[toolkit]}: analysis {analyses[toolkit]}, {len(scores[toolkit])} values")

    keys = sorted({key for values in scores.values() for key in values})
    say(f"== scores\n{'value':86} {'this':>12} {'0.9.0':>12} {'0.7.1':>12}  spread")
    rows: list[dict[str, object]] = []
    compared = agreed = 0
    for key in keys:
        values = [scores.get(toolkit, {}).get(key) for toolkit in TOOLKITS]
        spread = spread_of([value for value in values if value is not None])
        if spread is not None:
            compared += 1
            agreed += spread <= TOLERANCE
        rows.append({"value": key, **dict(zip(TOOLKITS, values)), "spread": spread})
        cells = " ".join(f"{value:12.6f}" if value is not None else f"{'-':>12}" for value in values)
        say(f"{key:86} {cells}  {'-' if spread is None else f'{spread:.2e}'}")
    alone = len(keys) - compared
    say(f"{agreed} of {compared} values that two or more toolkits computed agree to {TOLERANCE:g}; "
        f"{alone} computed by one toolkit only")

    (compare / "finish.txt").write_text("\n".join(report) + "\n")
    (compare / "finish.json").write_text(json.dumps({
        "label": label, "experiments": experiments, "trackers": trackers, "copied": copied,
        "failures": failures, "comparisons": comparisons,
        "pairs": pairs, "analyses": analyses, "scores": rows, "compared": compared, "agreed": agreed,
    }, indent=1))
    return 0


# -- progress and the report ----------------------------------------------------------

#: Why a toolkit stops, by what it prints. docs/details/differences.rst has the details.
KNOWN = [
    ("does not support multiple objects", "0.9.0: the supervised experiment cannot start a TraX or Python tracker"),
    ("ObjectQuery.state must be a Region", "0.9.0: the multistart experiment stops before the tracker starts"),
    ("requires an online tracker runtime", "0.9.0: real-time experiments are refused"),
    ("Local cache is required for redetection", "0.9.0 and 0.7.1: the re-detection experiment gets no cache"),
    ("does not contain any anchors", "the dataset has no anchors, so its multistart stack cannot run"),
    ("Empty sequence, no frames found", "the sequences are in a layout this toolkit alone reads"),
    ("has no channel", "the tracker reads a channel the sequences do not have"),
    ("does not have information for channel", "the tracker reads a channel the sequences do not have"),
]


def explain(message: str) -> str:
    for pattern, explanation in KNOWN:
        if pattern in message:
            return explanation
    return "not explained: look at the log"


def read_done(setup: Setup) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if setup.done.is_dir():
        for path in setup.done.iterdir():
            try:
                records[path.name] = as_dict(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue
    return records


def status(setup: Setup, arguments: argparse.Namespace) -> int:
    """Progress of the round, failed tasks, and evaluations of this toolkit that failed."""
    lines = [line.split("\t") for line in setup.tasks.read_text().splitlines() if line.strip()]
    claimed: set[str] = set(os.listdir(setup.claims)) if setup.claims.is_dir() else set()
    done = read_done(setup)
    for pool in sorted({line[1] for line in lines}):
        mine = [line[0] for line in lines if line[1] == pool]
        finished = [name for name in mine if name in done]
        failed = [name for name in finished if done[name].get("exit") != 0]
        running = [name for name in mine if name in claimed and name not in done]
        print(f"{pool}: {len(finished)} of {len(mine)} done ({len(failed)} failed), {len(running)} running, "
              f"{len(mine) - len(finished) - len(running)} waiting")
        for name in failed:
            lost = f", its worker ({done[name]['lost']}) stopped" if done[name].get("lost") else ""
            print(f"    failed {name}: exit {done[name].get('exit')}{lost}, see logs/tasks/{name}.log")

    # 0.9.0 ends some experiments it cannot run with exit code 0, so an evaluation that
    # wrote no trajectory counts as failed as well.
    messages: dict[tuple[str, str], int] = {}
    for view in [view for toolkit in (setup.run / "compare").glob("*/*") for view in views(toolkit)]:
        toolkit = view.parent.name
        if toolkit not in TOOLKITS or not (view / "EXIT").is_file():
            continue
        if exit_code(view) == "0" and next((view / "results").rglob("*.bin"), None) is not None:
            continue
        message = last_line(view)
        if toolkit == "fork":
            print(f"this toolkit failed: {setup.show(view)}: exit {exit_code(view)}: {message}")
        else:
            key = (TITLES[toolkit], message)
            messages[key] = messages.get(key, 0) + 1
    for (toolkit, message), count in sorted(messages.items()):
        print(f"{toolkit} failed {count}x: {message[:160]}\n    -> {explain(message)}")
    return 0


def summary(setup: Setup, arguments: argparse.Namespace) -> int:
    """Writes runs/<run>/summary.md from the reports of the finished datasets."""
    out = ["# Cross-validation summary", "",
           f"Round `{setup.run.name}`. For each other toolkit: how many of this toolkit's "
           "trajectories it wrote byte for byte identically, of how many, and how many it wrote "
           "differently or not at all. Differing trajectories are split by whether both were "
           "written on the same machine type (CPU and GPU model). Scores: the values of the "
           "analyses that two or more toolkits computed from this toolkit's results, and how "
           f"many of them agree to {TOLERANCE:g}.", "",
           "| dataset | failed here | vs 0.9.0 | vs 0.7.1 | different, same machine | different, other machine | scores agree |",
           "|---|---|---|---|---|---|---|"]
    missing: dict[tuple[str, str], int] = {}
    for benchmark in BENCHMARKS:
        report = setup.compare(benchmark.label) / "finish.json"
        if not report.is_file():
            continue
        loaded = as_dict(json.loads(report.read_text()))
        comparisons = [as_dict(item) for item in as_list(loaded.get("comparisons"))]
        cells: list[str] = []
        same = other = 0
        for toolkit in OTHERS:
            mine = [item for item in comparisons if item.get("toolkit") == toolkit]
            total = Comparison()
            for item in mine:
                for key in vars(total):
                    setattr(total, key, getattr(total, key) + int(item.get(key, 0)))
                if item.get("machines") == "same":
                    same += int(item.get("different", 0))
                else:
                    other += int(item.get("different", 0))
                if int(item.get("missing", 0)):
                    key = (TITLES[toolkit], explain(str(item.get("message", ""))))
                    missing[key] = missing.get(key, 0) + int(item.get("missing", 0))
            cells.append(f"{total.identical} of {total.reference} ({total.different} different, {total.missing} missing)"
                         if total.reference else "-")
        failed = len(as_list(loaded.get("failures")))
        out.append(f"| {benchmark.label} | {failed} | {cells[0]} | {cells[1]} | {same} | {other} | "
                   f"{loaded.get('agreed')} of {loaded.get('compared')} |")
    out += ["", "Why the other toolkits did not write a trajectory (number of trajectories):", ""]
    for (toolkit, explanation), count in sorted(missing.items()):
        out.append(f"* {toolkit}: {explanation} ({count})")
    text = "\n".join(out) + "\n"
    (setup.run / "summary.md").write_text(text)
    print(text)
    return 0


# -- the command line -----------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", default=os.environ.get("CROSSVAL_ROOT"),
                        help="the folder that setup.sh filled (CROSSVAL_ROOT)")
    parser.add_argument("--run", default=os.environ.get("CROSSVAL_RUN", "main"),
                        help="name of the round of tasks (CROSSVAL_RUN, default main)")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("plan", help="write the tasks of a round")
    command.add_argument("--dataset", action="append",
                         help="LABEL, LABEL:EXPERIMENT+... or LABEL:EXPERIMENT+...:TRACKER+...; "
                              "repeat for several (default: all)")
    command.add_argument("--toolkits", default=",".join(TOOLKITS), help="fork and the toolkits to compare it with")
    command.set_defaults(function=plan)
    command = commands.add_parser("download", help="download the dataset of a benchmark")
    command.add_argument("label")
    command.add_argument("--jobs", type=int, default=8, help="connections for the large datasets")
    command.set_defaults(function=download)
    command = commands.add_parser("prepare", help="split a dataset into shards")
    command.add_argument("label")
    command.set_defaults(function=prepare)
    command = commands.add_parser("run", help="run one tracker on one shard with one toolkit")
    for name in ("label", "experiment", "tracker", "toolkit", "shard"):
        command.add_argument(name)
    command.set_defaults(function=run)
    command = commands.add_parser("finish", help="compare the trajectories and the scores of a dataset")
    for name in ("label", "experiments", "trackers"):
        command.add_argument(name)
    command.add_argument("--pairs", help="tracker:variant pairs whose trajectories are compared")
    command.set_defaults(function=finish)
    commands.add_parser("status", help="progress and failures of the round").set_defaults(function=status)
    commands.add_parser("summary", help="write summary.md of the round").set_defaults(function=summary)
    arguments = parser.parse_args()
    if not arguments.root:
        parser.error("give --root or set CROSSVAL_ROOT")
    setup = Setup.load(Path(arguments.root).resolve(), arguments.run)
    return arguments.function(setup, arguments)


if __name__ == "__main__":
    sys.exit(main())
