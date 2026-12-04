# Cross-validation against the official toolkits

This folder is mostly AI generated without much human oversight. It is not part of the toolkit,
I just thought it would be useful to have a way to check that this toolkit gives the same results
as the official VOT toolkit if you are interested in that and have any doubts about the
correctness of this toolkit. It is not maintained and may be broken, so use it at your own risk.
Feel free to open an issue if you find a bug or have any questions.

This folder checks that this toolkit gives the same results as the official VOT toolkit.
It runs the same trackers on the same datasets with three toolkits:

| name | toolkit |
|---|---|
| `fork` | this checkout |
| `upstream` | the official toolkit 0.9.0, commit `21a34c6` of [votchallenge/toolkit](https://github.com/votchallenge/toolkit) |
| `pypi071` | `vot-toolkit` 0.7.1 from PyPI, the last release before 0.9 |

and then makes two comparisons:

* **Trajectories.** Every trajectory the other toolkits write is compared byte for byte
  with the one this toolkit writes for the same tracker, sequence and experiment. The
  trackers are deterministic, so on the same machine they must be identical, unless a
  toolkit gives the tracker different input or runs the experiment differently.
* **Scores.** The results of this toolkit are analysed by all three toolkits, and every
  value of every analysis is compared. Values are matched by the names the toolkits give
  them (`describe.py`), not by their place in a result, which differs between versions.

A difference is either a bug or a change that
[`docs/details/differences.rst`](../docs/details/differences.rst) lists. The reports
say which, so that you can check the claims of that page yourself instead of taking
them on trust.

## What runs

Every benchmark is one dataset, the experiments of its stack, and one or more trackers
(`BENCHMARKS` in `crossval.py`):

| datasets | experiments | trackers |
|---|---|---|
| VOT2013 to VOT2016, VOT2017, VOT2018, VOT2019 short-term | supervised (reset), real-time, unsupervised | ASMS, NCC (VOT2018: ASMS only) |
| VOT2021, VOT2022 (boxes) short-term | multistart (anchors), real-time, unsupervised | ASMS, NCC |
| VOT-TIR2015, VOT-TIR2016, VOT-RGBTIR2019, VOT-RGBTIR2020 | supervised or multistart | NCC on the colour and the thermal channel, ASMS (VOT-TIR2016: NCC on the thermal channel only) |
| VOT-LT2018, VOT-LT2019, VOT-LT2022 | long-term, re-detection | NCC, ASMS (VOT-LT2019 and VOT-LT2022: NCC only) |
| VOT-RGBD2019, VOT-RGBD2022, VOT-D2022 | unsupervised, multistart | NCC on the colour and the depth channel (VOT-D2022: depth only) |
| VOT2020, VOT2022 short-term (masks) | multistart, real-time (VOT2022 only) | DAM4SAM (GPU) |
| VOTS2025 validation | unsupervised, several targets | DAM4SAM, DAM4SAM-T, RMem (GPU) |
| DAVIS 2017 validation | unsupervised | DAM4SAM (GPU) |

* **NCC** (`trackers/vot_ncc.py`): normalised cross-correlation with a fixed template.
  It is fast, deterministic, reads any single channel and reports a confidence. It talks
  to the toolkit through the Python TraX runtime.
* **ASMS** (`trackers/asms/`): the scale-adaptive mean-shift tracker of Vojir et al., in
  C++. It talks to the toolkit through the TraX protocol directly. `build.sh` fetches
  and builds it.
* **DAM4SAM and RMem** ([DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM),
  [RMem](https://github.com/Restricted-Memory/RMem)) need a GPU. On VOT2020, VOT2022
  and VOTS2025 they run the whole dataset with this toolkit only. The other toolkits run
  a check shard of the shortest sequences and score all of this toolkit's results. DAVIS
  2017 is run whole by every toolkit. `trackers/vot_dam4sam.py` and
  `trackers/vots_dam4sam.py` run the published tracker unchanged; their docstrings say
  what they add around it. Two variants check the wrappers on the check shard:
  `dam4sam_official` runs the published wrapper, and `dam4sam_keepall` keeps every frame
  in memory. Both must write the same bytes as the wrapper they check; in our runs they
  did.

Large datasets are split into shards, so that many tasks can run at once.

## Setting up

You need Linux, Python 3.10 or newer, `git`, `cmake` and a C++ compiler. The GPU trackers
also need an NVIDIA GPU with 24 GB or more and the CUDA toolkit, to build the SAM 2
extension. All the datasets together take about 150 GB.

    crossval/setup.sh <root>                  # everything
    crossval/setup.sh <root> --cpu-only       # without the GPU trackers

`<root>` is any folder with enough space. The script fetches every tool at a fixed
version: the toolkits, DAM4SAM and RMem with their weights, ASMS with TraX and OpenCV. It
creates one virtual environment per toolkit and one for the trackers, and writes the
tracker registry `<root>/trackers.ini`. A second run skips what is done. PyTorch comes
from the default package index; set `TORCH_INDEX_URL` for another CUDA build.

`<root>/crossval.yaml` can point to things that are elsewhere, such as datasets you
already have (see `Setup` in `crossval.py`):

    data: /datasets/vot              # one folder per dataset label, with sequences/ inside
    python:
      upstream: /opt/vot090/bin/python

## Running

A round of work is a list of tasks in `<root>/runs/<run>/jobs/tasks.tsv`. Workers take
tasks from it until none are left. A task starts once the tasks it needs have succeeded; the
tasks after one that failed are blocked, and a worker that has only blocked tasks left stops
and names them. A task whose worker was killed counts as failed 15 minutes later. To run
failed tasks again, delete their entries in `jobs/claims/` and `jobs/done/` and start a
worker. Write the list first:

    P=<root>/venvs/fork/bin/python
    $P crossval/crossval.py --root <root> plan                        # everything, round "main"
    $P crossval/crossval.py --root <root> --run quick plan --dataset vot2013 --dataset vot2022st:realtime

`--dataset` takes a label from the table in `crossval.py`, optionally with experiments
(`label:baseline+unsupervised`) and trackers (`votstval:baseline:dam4sam_t`).
`--toolkits fork,pypi071` leaves out a toolkit.

**On one machine,** start a CPU worker and, if you have a GPU, a GPU worker. The number
is how many tasks run side by side:

    $P crossval/worker.py --root <root> cpu 4 &
    $P crossval/worker.py --root <root> gpu 1 &

**On a Slurm cluster,** submit as many workers as you like with `slurm/worker.sh`. They
coordinate through the file system. These are the jobs we used:

    # CPU workers, all on one CPU model (see "Machines" below)
    sbatch --cpus-per-task=12 --mem=40G --time=2-00:00:00 --constraint=<one CPU model> \
        crossval/slurm/worker.sh <root> main cpu 6
    # GPU workers, all with one GPU model; finishing VOTS2025 analyses the whole dataset
    # with 0.9.0, which needs ~40 GB of memory
    sbatch --gres=gpu:<model>:1 --cpus-per-task=8 --mem=64G --time=2-00:00:00 \
        crossval/slurm/worker.sh <root> main gpu 2

A real-time task takes a whole worker, so nothing else runs beside it while it is timed.
Each task may use its share of the job's CPUs.

**Progress and failures:**

    $P crossval/crossval.py --root <root> status
    $P crossval/crossval.py --root <root> summary     # writes runs/<run>/summary.md

`status` lists failed tasks and every evaluation of this toolkit that failed; those are
bugs. It also groups the failures of the other toolkits by what they printed, and
explains the known ones.

## Reading the results

For every dataset, `runs/<run>/compare/<label>/` holds the following:

* `<toolkit>/<tracker>.<experiment>.<shard>/`: the workspace of one task, with
  `evaluate.log`, `EXIT` and `results/`.
* `results/`: the results of this toolkit, all shards together.
* `score/<toolkit>/`: the workspace in which each toolkit analysed them.
* `finish.txt` and `finish.json`: the report, in three parts.
  * The failed evaluations of this toolkit.
  * Every workspace of the other toolkits: how many trajectories are identical, how many
    differ, how many are missing, and why it stopped if it did. It also says whether
    both tasks ran on the same machine type.
  * The scores, value by value, with the spread across the toolkits.

`summary.md` puts the datasets in one table.

### What to expect

* **Scores agree.** Every value that two toolkits compute from the same results agrees
  to 1e-9. The exceptions are the analyses whose computation
  [`differences.rst`](../docs/details/differences.rst) says has changed, for example
  how frames after a tracker crash are scored. A value that only one toolkit reports, such
  as the failure and crash counts this toolkit adds to the accuracy-robustness result,
  is listed but not counted as a disagreement.
* **Experiments that 0.9.0 cannot run.** The report shows these trajectories as missing.
  The reason is matched to `KNOWN` in `crossval.py`:
  * the supervised (reset-based) experiment with TraX and Python trackers;
  * the multistart experiment;
  * real-time experiments;
  * the re-detection experiment (also 0.7.1).
* **Real-time trajectories differ** in any two runs: they depend on timing. Their scores
  depend on the machine; compare them only between runs on the same hardware.
* **Datasets that no toolkit runs as published:**
  * VOT-RGBTIR2019 is served without anchors, so its multistart stack stops in all three.
  * VOT-TIR2015 has its images directly in the sequence folders. 0.9.0 and 0.7.1 find no
    frames; this toolkit reads them as the colour channel.
  * OTB100's host has answered 404 since 2026, so it is not in the list.

### Machines

The trackers are deterministic only on one type of CPU. OpenCV picks different vector
instructions on different CPU generations. Template matching can then pick a
neighbouring pixel when two scores are nearly equal (NCC), and the mean shift of ASMS
can drift apart on some sequences. Run the CPU workers on one CPU model, as the
`--constraint` above does. Otherwise expect some trajectories to differ between tasks
that ran on different nodes. The report shows the CPU and GPU of both tasks next to
every comparison, so you can tell these differences from those of the toolkits.

The same holds for GPUs. DAM4SAM writes byte-identical trajectories with this toolkit
and with 0.9.0 when both run on the same GPU model. The same tracker on an A40 and on
an L40S differs in most frames of DAVIS. Give the GPU workers one GPU model (`--gres`
with the model name) when you compare trajectories.

ASMS is not entirely deterministic even on one machine. On a few VOT-RGBTIR2020
sequences, two runs of the same binary with the same toolkit can differ. In our runs,
1 of 10 runs of `car4` from frame 0 diverged from the other nine at frame 43, and in
another test a run diverged at frame 95, with or without OpenCV's threads. ASMS uses no random numbers, so it most likely reads memory it never set. A
few such differences on that dataset come from the tracker, not from the toolkits.

## Using it for your own tracker

Add the tracker to `trackers/trackers.ini.in` (or to `<root>/trackers.ini`) and a
`Benchmark` with it to `BENCHMARKS` in `crossval.py`. A tracker is only useful here if it
is deterministic: run it twice with this toolkit and check that `finish` finds the two
identical (for example with `--pairs`).
