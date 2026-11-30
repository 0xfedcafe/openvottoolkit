"""Runs the tasks of a round until none of its pool is left.

    worker.py [--root DIR] [--run NAME] <pool> <slots>

runs/<run>/jobs/tasks.tsv has one task per line: identifier, pool (cpu or gpu), cost in
slots, what it needs (task identifiers or absolute paths, comma separated, or "-") and
the command. A worker takes a task whose needs are met by creating jobs/claims/<identifier>,
which only one worker can do, and runs it with its log in logs/tasks/<identifier>.log. At
the end it writes jobs/done/<identifier>: the exit code, the host, the duration and the
CPU and GPU model, which finish uses to tell differences of the machines from those of the
toolkits. A worker runs tasks side by side while their costs fit in its slots, and stops
when every task of its pool is claimed and its own tasks have ended. A real-time task costs
all slots, so that nothing else runs beside it while it is timed.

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

    def read(self, pool: str) -> list[tuple[str, int, list[str], str]]:
        tasks: list[tuple[str, int, list[str], str]] = []
        for line in self.tasks.read_text().splitlines():
            if not line.strip():
                continue
            identifier, task_pool, cost, needs, command = line.split("\t", 4)
            if task_pool == pool:
                tasks.append((identifier, int(cost), [] if needs == "-" else needs.split(","), command))
        return tasks

    def claim(self, identifier: str) -> bool:
        try:
            (self.claims / identifier).mkdir()
        except FileExistsError:
            return False
        (self.claims / identifier / "by").write_text(f"{JOB} {HOST}\n")
        return True


def ready(needs: list[str], done: set[str]) -> bool:
    return all(Path(need).exists() if need.startswith("/") else need in done for need in needs)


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

        tasks = work.read(pool)
        claimed, done = set(os.listdir(work.claims)), set(os.listdir(work.done))
        used = sum(cost for _, cost, _ in running.values())
        for identifier, cost, needs, command in tasks:
            share = min(cost, slots)
            if identifier in claimed or used + share > slots or not ready(needs, done) or not work.claim(identifier):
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

        if not running and all(task[0] in set(os.listdir(work.claims)) for task in tasks):
            say("nothing left in this pool")
            return 0
        time.sleep(20)


if __name__ == "__main__":
    sys.exit(main())
