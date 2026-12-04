"""Runs the tasks of a round until none of its pool is left.

    worker.py [--root DIR] [--run NAME] <pool> <slots>

runs/<run>/jobs/tasks.tsv has one task per line: identifier, pool (cpu or gpu), cost in
slots, what it needs (task identifiers or absolute paths, comma separated, or "-") and
the command. A worker takes a task whose needs are met by creating jobs/claims/<identifier>,
which only one worker can do, and runs it with its log in logs/tasks/<identifier>.log. At
the end it writes jobs/done/<identifier>: the exit code, the host, the duration and the
CPU and GPU model, which finish uses to tell differences of the machines from those of the
toolkits. A need is met when its task has ended with exit code 0; a task whose need failed
is blocked and never runs. A worker touches the claims of its running tasks; a claim that
nobody touched for LOST_AFTER seconds belongs to a worker that was killed, and its task is
recorded as failed with exit code -1. A worker runs tasks side by side while their costs
fit in its slots, and stops when every task of its pool is claimed or blocked and its own
tasks have ended. A real-time task costs all slots, so that nothing else runs beside it
while it is timed.

Start as many workers as the machines allow, on one machine or as cluster jobs (see
slurm/worker.sh); they share the round through the file system.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HOST = socket.gethostname()
JOB = os.environ.get("SLURM_JOB_ID", "local")

#: Seconds after which a claim that its worker no longer touches is taken as lost.
LOST_AFTER = 15 * 60


def say(text: str) -> None:
    print(f"{time.strftime('%F %T')} [{JOB} {HOST}] {text}", flush=True)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


def gpu_model() -> str | None:
    try:
        found = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = [line.strip() for line in found.stdout.splitlines() if line.strip()]
    return ", ".join(names) if found.returncode == 0 and names else None


def cpus() -> int:
    """CPUs this process may use: the job's share on a cluster."""
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


class Round:
    """The files a round of tasks is coordinated through."""

    def __init__(self, root: Path, run: str) -> None:
        jobs = root / "runs" / run / "jobs"
        self.tasks, self.claims, self.done = jobs / "tasks.tsv", jobs / "claims", jobs / "done"
        self.logs = root / "runs" / run / "logs" / "tasks"
        for directory in (self.claims, self.done, self.logs):
            directory.mkdir(parents=True, exist_ok=True)

    def read(self) -> list[tuple[str, str, int, list[str], str]]:
        """Every task of the round: identifier, pool, cost, needs and command."""
        tasks: list[tuple[str, str, int, list[str], str]] = []
        for line in self.tasks.read_text().splitlines():
            if not line.strip():
                continue
            identifier, pool, cost, needs, command = line.split("\t", 4)
            tasks.append((identifier, pool, int(cost), [] if needs == "-" else needs.split(","), command))
        return tasks

    def exits(self) -> dict[str, int]:
        """The exit code of every task that has ended."""
        codes: dict[str, int] = {}
        for record in self.done.iterdir():
            try:
                codes[record.name] = int(json.loads(record.read_text())["exit"])
            except (OSError, ValueError, KeyError):
                pass  # still being written
        return codes

    def claim(self, identifier: str) -> bool:
        try:
            (self.claims / identifier).mkdir()
        except FileExistsError:
            return False
        (self.claims / identifier / "by").write_text(f"{JOB} {HOST}\n")
        return True

    def beat(self, identifier: str) -> None:
        """Shows the other workers that the task is still running."""
        os.utime(self.claims / identifier)

    def give_up_lost(self) -> list[str]:
        """Records the tasks whose worker stopped touching their claim as failed, so that
        the tasks that need them are blocked instead of waiting for ever."""
        lost: list[str] = []
        for identifier in os.listdir(self.claims):
            claim = self.claims / identifier
            try:
                silent = time.time() - claim.stat().st_mtime
            except OSError:
                continue  # removed meanwhile
            if silent < LOST_AFTER or (self.done / identifier).exists():
                continue
            # A worker killed right after claiming has not written who it is.
            by = (claim / "by").read_text().strip() if (claim / "by").is_file() else "unknown"
            (self.done / identifier).write_text(json.dumps({"exit": -1, "lost": by}) + "\n")
            lost.append(identifier)
        return lost


def ready(needs: list[str], exits: dict[str, int]) -> bool:
    """Whether every need is met: a path that exists, or a task that exited with 0."""
    return all(Path(need).exists() if need.startswith("/") else exits.get(need) == 0 for need in needs)


def blocked(tasks: list[tuple[str, str, int, list[str], str]], exits: dict[str, int]) -> set[str]:
    """The tasks that can never run: a task they need failed, or is blocked itself."""
    failed = {identifier for identifier, code in exits.items() if code != 0}
    found: set[str] = set()
    grown = True
    while grown:
        grown = False
        for identifier, _, _, needs, _ in tasks:
            if identifier not in found and any(need in failed or need in found for need in needs):
                found.add(identifier)
                grown = True
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", default=os.environ.get("CROSSVAL_ROOT"))
    parser.add_argument("--run", default=os.environ.get("CROSSVAL_RUN", "main"))
    parser.add_argument("pool", choices=("cpu", "gpu"))
    parser.add_argument("slots", type=int)
    arguments = parser.parse_args()
    if not arguments.root:
        parser.error("give --root or set CROSSVAL_ROOT")
    work = Round(Path(arguments.root).resolve(), arguments.run)
    pool, slots = arguments.pool, arguments.slots
    machine = {"cpu": cpu_model(), "gpu": gpu_model() if pool == "gpu" else None}
    available = cpus()
    running: dict[str, tuple[subprocess.Popen[bytes], int, float]] = {}
    say(f"{pool} worker with {slots} slots and {available} CPUs on {machine['cpu']}"
        + (f" with {machine['gpu']}" if machine["gpu"] else ""))

    while True:
        for identifier, (process, cost, started) in list(running.items()):
            if process.poll() is not None:
                duration = time.time() - started
                record = {"exit": process.returncode, "host": HOST, "job": JOB, "seconds": round(duration), **machine}
                (work.done / identifier).write_text(json.dumps(record) + "\n")
                say(f"done {identifier}: exit {process.returncode} after {duration / 60:.1f} min")
                del running[identifier]

        for identifier in running:
            work.beat(identifier)
        for identifier in work.give_up_lost():
            say(f"lost {identifier}: its worker has not been heard from for {LOST_AFTER // 60} min")

        every = work.read()
        tasks = [task for task in every if task[1] == pool]
        claimed, exits = set(os.listdir(work.claims)), work.exits()
        used = sum(cost for _, cost, _ in running.values())
        for identifier, _, cost, needs, command in tasks:
            share = min(cost, slots)
            if identifier in claimed or used + share > slots or not ready(needs, exits) or not work.claim(identifier):
                continue
            log = open(work.logs / f"{identifier}.log", "w")
            log.write(f"# {JOB} on {HOST}: {command}\n")
            log.flush()
            # The task may use its share of the CPUs; crossval.py passes it on as the
            # thread count of the toolkit and the tracker.
            threads = max(1, available * share // slots)
            environment = dict(os.environ, CROSSVAL_THREADS=str(threads))
            process = subprocess.Popen(["bash", "-c", command], stdout=log, stderr=subprocess.STDOUT, env=environment)
            running[identifier] = (process, share, time.time())
            used += share
            say(f"started {identifier}")

        claimed, stuck = set(os.listdir(work.claims)), blocked(every, work.exits())
        if not running and all(task[0] in claimed or task[0] in stuck for task in tasks):
            left = sorted(task[0] for task in tasks if task[0] in stuck and task[0] not in claimed)
            say("nothing left in this pool" + (f"; blocked by a failed task: {', '.join(left)}" if left else ""))
            return 0
        time.sleep(20)


if __name__ == "__main__":
    sys.exit(main())
