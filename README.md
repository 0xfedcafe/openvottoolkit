
The VOT Evaluation Toolkit
==========================
OpenVOT is an improved, extended fork of the official evaluation toolkit for the [Visual Object Tracking (VOT) challenge](http://votchallenge.net/), adding type annotations, video export and Python 3.10+ support, plus assorted bug fixes.

*Open* stands for open to data and experiments beyond the VOT challenge: `vot sequences` turns your own videos and annotations into sequences and derives test variants from them, and the analyses of speed, of crashes and of failures by target size and motion are not part of the challenge's protocol. A separate plugin, the [dataset extension](https://github.com/0xfedcafe/openvottoolkit-datasets), reads Anti-UAV, LaSOT, LSOTB-TIR and the exports of CVAT and other annotation tools where they lie, without conversion.

> **Unofficial fork.** This is *not* the official VOT toolkit and is not affiliated with or endorsed by the VOT initiative. It is a personal fork of [votchallenge/toolkit](https://github.com/votchallenge/toolkit), distributed under the same GPL-3.0 license. For the official, upstream toolkit, use [votchallenge/toolkit](https://github.com/votchallenge/toolkit).

If you are looking for the old Matlab version, you can find an archived repository [here](https://github.com/votchallenge/toolkit-legacy).

Usage largely follows the upstream toolkit; consult its [documentation](http://vot-toolkit.readthedocs.io/), noting that it describes the official project and may not reflect this fork's changes. Please report issues with this fork on its own issue tracker rather than the VOT initiative's channels.

Interactive reports
-------------------

![An HTML report of this fork: a player that draws the tracker regions over a sequence, then failure rate heatmaps with tooltips](docs/media/report-demo.gif)

The HTML report has two elements the official toolkit does not have:

**Interactive previews.** Every sequence gets a player that draws the regions of the groundtruth and of the trackers over one plain video, in the page. Trackers are switched on and off for all previews at once, pointing at one picks it out, and an enlarged inset follows targets that are a few pixels wide. Under the picture each tracker has a line with its overlap over time and a tick at every failure and crash; dragging along the lines moves through the video.

**Failure rate heatmaps.** For supervised experiments, failures per 1000 evaluated frames by the size of the target, by its motion, and by both together, with a row per tracker. Pointing at a cell shows the counts behind it.

Both are switched on in the report configuration of the workspace (`config.yaml`):

```yaml
report:
  index:
    - type: table
    - type: preview_videos
      interactive: true
      groundtruth: true
    - type: failure_rate_heatmap
```

The parameters of both are described in the [report tutorial](docs/tutorials/report.rst). The size and motion bins of the heatmaps are taken from the data unless they are set; set them to compare datasets or to reproduce a figure.

Differences from the official toolkit
-------------------------------------

Results produced by this fork are not always numerically identical to those of the official toolkit. The differences most likely to change reported numbers are listed here; state the toolkit you used when you publish results. The [complete list](docs/details/differences.rst) also covers edge cases, reports, the command line and the Python interface.

To check these claims yourself, [`crossval/`](crossval/README.md) runs the same trackers on the VOT, VOTS and DAVIS datasets with this fork, the official toolkit 0.9.0 and vot-toolkit 0.7.1. It compares the trajectories byte for byte and the scores value by value, and reports which differences the list explains and which it does not.

**Supervised, multistart and realtime experiments run.** In the official toolkit 0.9.0 the supervised experiment stops on the first frame with TraX and Python trackers, the multistart experiment stops before the tracker is started, and realtime experiments are refused. This fork runs all three.

**Tracker crashes are recovered, not fatal.** In a supervised experiment the official toolkit aborts a sequence when the tracker process raises or times out, so a crashing tracker gets no result. This fork restarts the tracker, marks the frame as a crash and re-initializes after the usual `skip_initialize` frames. Set `recover: false` on the experiment to get the official behaviour.

**A crash in a one-pass experiment ends the run, not the result.** In an unsupervised experiment the official toolkit stores nothing for a sequence on which the tracker crashed, so the tracker has no score there. This fork keeps the frames answered before the crash, marks the frame of the crash and leaves the rest without output. There is no re-initialization in a one-pass experiment, so the tracker is lost from the crash on: the accuracy and success analyses count the frame of the crash and every frame after it as zero overlap, as they would for a tracker that kept running and missed the target. Frames with an unknown groundtruth are left out, as for any tracker. Set `recover: false` to get the official behaviour.

**Robustness counts every interruption.** For a sequence with `K` stored repetitions, let `f_k` be the number of tracking failures (overlap with the groundtruth at or below `failure_overlap`) and `c_k` the number of crashes in repetition `k`. A frame carries at most one of the two markers, and either one forces a reset. The report shows three columns:

| Column | Definition |
| --- | --- |
| Failures `F` | `(1/K) * sum_k f_k` |
| Crashes `C` | `(1/K) * sum_k c_k` |
| Robustness `R` | `F + C` |

A tracker that never crashes has `R = F`, which is the robustness of the official toolkit. Over several sequences each column is averaged with the sequence length as the weight, as in the official toolkit, so `R = F + C` holds there as well. Robustness is a count of resets per run, not a rate per frame ([#152](https://github.com/votchallenge/toolkit/issues/152)). The AR plot uses `exp(-S * R / N)` and the expected average overlap ends a run at a failure or a crash alike. The failure heatmap report adds a robustness heatmap (the cell-wise sum of the failures and crashes heatmaps) whenever a tracker crashed.

**Expected average overlap is not truncated.** A run that ended in a failure is zero-padded by definition, so the EAO curve extends to the longest sequence instead of stopping at the tracker's longest run. The official Python toolkit averages a score interval only over the columns a tracker reached, which raises the EAO of trackers that fail often ([#151](https://github.com/votchallenge/toolkit/issues/151)); this fork averages every tracker over the same interval.

**Long-term precision and recall leave out frames without an answer.** A frame in which a Python or folder tracker gave no answer (`None` or `0`) is left out of the precision and recall, as the `ignore_unknown` option of these analyses, on by default, says. The official toolkit ignores the option and counts such frames. Set `ignore_unknown: false` on the analysis to get the official behaviour. TraX trackers are not affected.

**Speed is measured.** The official toolkit has no speed analysis. The `sequence_speed` and `average_speed` analyses of this fork give the number of timed frames divided by their total time, with every (re)initialization frame excluded, pooled the same way over repetitions and sequences, so the reported frame rate is always `1000 / frame time`. The default report includes a frame rate plot per sequence.

**Missing results stop an analysis before it starts.** If a tracker has no results for a sequence of a selected experiment, `vot analysis` and `vot report` stop at once and list what is missing by experiment and tracker. The official toolkit computes everything else first and then ends without output. Evaluate the missing sequences, or select the experiments, sequences and trackers that have results.

**The re-detection experiment runs.** In the official toolkit the re-detection experiment of the long-term stacks stops with "Local cache is required for redetection transformer", and the sequence it generates would end after the `initialization` frames, before the target is moved. This fork hands the experiment the workspace cache and shows the moved target for the rest of `length` frames, as the stacks specify.

**Result files with crashes are not portable.** Crash frames are stored with a special code the official toolkit does not know, so it would ignore them when analysing such results. Results without crashes are interchangeable.

**Cached analyses are tied to the toolkit version.** A new version recomputes instead of reusing values cached by an older one.

Developers
----------

This fork is developed and maintained independently in [its own repository](https://github.com/0xfedcafe/openvottoolkit) and is not affiliated with the VOT initiative.

Citation
--------

If you use this fork in your research, please cite the following paper:

```bibtex
@misc{siryk2026performanceevaluationobjecttracking,
      title={Towards Performance Evaluation of Object Tracking for Rapid Drone Motion in LWIR},
      author={Artem Siryk and Roman Pflugfelder and Andraz Frelih and Daniel Cremers and Florian Holzapfel},
      year={2026},
      eprint={2612.27072},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.27072},
}
```

License
-------

Copyright (C) 2026 Luka Čehovin Zajc and the [VOT Challenge innitiative](http://votchallenge.net/).

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program.  If not, see <http://www.gnu.org/licenses/>.

Enquiries, Question and Comments
--------------------------------

To file a bug report or a feature request for this fork, use its [Github issue tracker](https://github.com/0xfedcafe/openvottoolkit/issues), not the one of the official toolkit. **The issue tracker is for toolkit issues only.** For questions about the VOT challenge itself, refer to the contact information on the [VOT homepage](http://votchallenge.net/).
