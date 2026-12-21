
The VOT Evaluation Toolkit
==========================

OpenVOT evaluates visual object trackers: it runs them on annotated sequences, measures accuracy, robustness and speed, and writes interactive HTML reports. It is an extended fork of the official toolkit for the [Visual Object Tracking (VOT) challenge](http://votchallenge.net/).

*Open* stands for open to data and experiments beyond the VOT challenge:

* **Your own data.** `vot sequences` turns your videos and annotations into sequences and derives test variants from them.
* **Other datasets.** A separate plugin, the [dataset extension](https://github.com/0xfedcafe/openvottoolkit-datasets), reads Anti-UAV, LaSOT, LSOTB-TIR and the exports of CVAT and other annotation tools where they lie, without conversion.
* **More analyses.** Speed, crashes, and failures by target size and motion are measured, none of which is part of the challenge's protocol.

> **Unofficial fork.** This is *not* the official VOT toolkit and is not affiliated with or endorsed by the VOT initiative. For the official toolkit, use [votchallenge/toolkit](https://github.com/votchallenge/toolkit).

![An HTML report of this fork: a player that draws the tracker regions over a sequence, then failure rate heatmaps with tooltips](docs/media/report-demo.gif)

**[Quick start](#quick-start)** · **[Documentation](#documentation)** · **[Differences from the official toolkit](docs/details/differences.rst)** · **[Citation](#citation)**

Quick start
-----------

You need Python 3.10 or later and git. Use a new virtual environment: this package and the official `vot-toolkit` both install a module named `vot`.

```bash
python3 -m venv venv
source venv/bin/activate
pip install git+https://github.com/0xfedcafe/openvottoolkit
```

Create a workspace with a small test dataset (three sequences, 16 MB):

```bash
vot initialize tests/basic --workspace workspace
cd workspace
```

Add a tracker as `mytracker.py`. This one never moves its box; replace `update` with your own method:

```python
class Tracker:
    def initialize(self, frame, target):
        self.region, properties = target  # region is (x, y, width, height)
        return self.region

    def update(self, frame):  # frame is the path of the image
        return self.region
```

Register it in `trackers.ini`:

```ini
[mytracker]
label = My Tracker
protocol = python
command = mytracker:Tracker
paths = .
convert = rectangle
```

Add the interactive previews to the end of `config.yaml`:

```yaml
report:
  index:
    - type: preview_videos
      interactive: true
      groundtruth: true
```

Test the tracker, evaluate it and write a report:

```bash
vot test mytracker
vot evaluate mytracker
vot report --name first mytracker
```

Open `reports/first/report.html` in a browser. To run a real benchmark, initialize a workspace with another stack, such as `vot2022/shortterm`; `vot initialize` in an empty folder lists them all.

Documentation
-------------

| I want to | Read |
| --- | --- |
| connect my tracker (Python, TraX, Matlab or files) | [Tracker integration](docs/tutorials/integration.rst), [protocols](docs/details/protocols.rst) |
| use my own videos and annotations | [Creating a dataset](docs/tutorials/dataset.rst), [`vot sequences`](docs/cli.rst#prepare-sequences) |
| read Anti-UAV, LaSOT, LSOTB-TIR or CVAT exports without conversion | [Dataset extension](https://github.com/0xfedcafe/openvottoolkit-datasets) |
| configure reports, previews and failure rate heatmaps | [Report generation](docs/tutorials/report.rst) |
| choose or write experiments | [Stacks](docs/details/stack.rst), [workspace](docs/details/workspace.rst) |
| look up a command | [Command line](docs/cli.rst) |
| know what can go wrong | [Known limitations](docs/details/limitations.rst) |

Differences from the official toolkit
-------------------------------------

Scores are not always identical to those of the official toolkit, so state which toolkit you used when you publish results. The differences most likely to matter:

* Supervised, multistart and realtime experiments run; in the official 0.9.0 they stop or are refused.
* A tracker crash no longer discards the sequence. Supervised runs restart the tracker, and robustness counts crashes as well as failures.
* The expected average overlap is averaged over the same interval for every tracker, which lowers it for trackers that fail often.
* Long-term precision and recall leave out frames in which a Python or folder tracker gave no answer.

The [complete list](docs/details/differences.rst) explains each one and how to get the official behaviour where there is a switch. [`crossval/`](crossval/README.md) compares this fork with the official toolkit on the same trackers and data.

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

Issues
------

Report bugs and request features on the [issue tracker of this fork](https://github.com/0xfedcafe/openvottoolkit/issues), not on the one of the official toolkit. For questions about the VOT challenge, see the [VOT homepage](http://votchallenge.net/).

License
-------

Copyright (C) 2026 Luka Čehovin Zajc and the [VOT Challenge innitiative](http://votchallenge.net/).

Distributed under the GNU General Public License, version 3 or (at your option) any later version, WITHOUT ANY WARRANTY. See [LICENSE](LICENSE).
