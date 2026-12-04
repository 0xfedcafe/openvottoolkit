Using the CLI
=============

The toolkit command-line interface is available as `vot` (or `python -m vot`).
It is the main entry point for workspace setup, tracker testing, evaluation, analysis, report generation, and result packaging.

General usage
-------------

.. code-block:: bash

	vot [global-options] <command> [command-options]

Global options:

* `--debug`, `-d` - enable debug mode and verbose logs,
* `--registry <path>` - add tracker registry paths (directories or registry files), separated by the system path separator (`:` on Linux and macOS),
* `--version`, `-V` - print the toolkit version.

Get command help:

.. code-block:: bash

	vot --help
	vot <command> --help

Commands overview
-----------------

* `initialize` (alias: `configure`) - initialize workspace,
* `test` - run tracker integration test on synthetic (or provided) sequence,
* `evaluate` (alias: `run`) - execute experiments for one or more trackers,
* `analysis` (aliases: `analyse`, `analyze`) - compute analysis outputs,
* `report` (alias: `document`) - generate report documents,
* `pack` - package tracker results for submission,
* `sequences` - prepare sequences: import videos, list, slice and derive variants.

Initialize a workspace
----------------------

Initialize a workspace and configure stack/dataset.

.. code-block:: bash

	vot initialize [--workspace <path>] [--nodownload] [<stack>]

Arguments and options:

* `<stack>` - stack identifier, or `custom` to start from an empty `stack.yaml` that you edit. Without a stack, a Matlab workspace in the directory is migrated, a `sequences` folder already in it is used with a custom stack, and otherwise the available stacks are listed,
* `--workspace <path>` - workspace directory (default: current directory),
* `--nodownload` - skip dataset download from stack metadata.

Examples:

.. code-block:: bash

	vot initialize vots2025/main --workspace ./workspace
	vot configure --workspace ./workspace --nodownload

Test a tracker
--------------

Run tracker integration test.

.. code-block:: bash

	vot test [--visualize] [--sequence <path>] [--ignore <ids>] [<tracker>]

Arguments and options:

* `<tracker>` - tracker identifier from registry. Without it, the trackers found in the registry are listed,
* `--visualize`, `-g` - show visualized test run,
* `--sequence`, `-s <path>` - use custom sequence instead of synthetic sequence,
* `--ignore <id1,id2,...>` - ignore selected object identifiers.

Example:

.. code-block:: bash

	vot test -g mytracker

Run evaluation
--------------

Run experiment stack for one or more trackers.

.. code-block:: bash

	vot evaluate [--workspace <path>] [--force] [--persist] [--experiments <ids>] [--sequences <ids>] <tracker> [<tracker> ...]

Arguments and options:

* `<tracker> [<tracker> ...]` - one or more tracker references (see `Selecting trackers`_),
* `--workspace <path>` - workspace directory,
* `--force`, `-f` - force full rerun,
* `--persist`, `-p` - continue even when errors are encountered,
* `--experiments <id1,id2,...>` - run only selected experiments,
* `--sequences <id1,id2,...>` - run only selected sequences.

Example:

.. code-block:: bash

	vot evaluate --workspace ./workspace --force mytracker

Selecting trackers
------------------

Commands that take tracker arguments (`evaluate`, `analysis`, `report`) accept several
reference forms, which can be freely mixed in a single command:

* `<identifier>` - a single tracker, by its registry section name,
* `#<tag>` - every tracker whose registry entry carries that tag. Tags are declared with the
  `tags` field of a registry entry (see :doc:`tutorials/integration`); for example `#opencv`
  resolves all trackers tagged `opencv`,
* `all` - every tracker registered in the registry (`evaluate` only),
* `<identifier>@<version>` or `<identifier>@` - a specific version, or all versions found in
  results storage (see :doc:`tutorials/versioning`).

Examples:

.. code-block:: bash

	vot evaluate #opencv                 # all trackers tagged "opencv"
	vot evaluate #opencv #dl mytracker   # tags and explicit identifiers combined
	vot evaluate all                     # every tracker in the registry
	vot analysis #dl                     # analyse every tracker tagged "dl"

Perform analysis
----------------

Compute analysis results from evaluated tracker outputs. The results are written to the
`analysis` folder of the workspace.

.. code-block:: bash

	vot analysis [--workspace <path>] [--format json|yaml] [--name <name>] [--sequences <ids>] [--experiments <ids>] [<tracker> ...]

Arguments and options:

* `[<tracker> ...]` - optional list of trackers (if omitted, available results are used),
* `--workspace <path>` - workspace directory,
* `--format json|yaml` - analysis output format (default: `json`),
* `--name <name>` - output name (default: generated timestamp),
* `--sequences <id1,id2,...>` - include only selected sequences,
* `--experiments <id1,id2,...>` - include only selected experiments.

Example:

.. code-block:: bash

	vot analysis --workspace ./workspace --format json --sequences bag,ball mytracker

Generate a report
-----------------

Generate a report from the results of the trackers. The report is written to
`reports/<name>` in the workspace.

.. code-block:: bash

	vot report [--workspace <path>] [-c|--configuration <path>] [--format html|latex|plots] [--name <name>] [--sequences <ids>] [--experiments <ids>] [<tracker> ...]

Arguments and options:

* `[<tracker> ...]` - optional trackers to include,
* `--workspace <path>` - workspace directory,
* `-c, --configuration <path>` - custom report configuration file. If omitted, the report configuration from the workspace `config.yaml` is used,
* `--format html|latex|plots` - output type (default: `html`). `plots` writes only the figures, as PDF and PNG files,
* `--name <name>` - output name (default: generated timestamp),
* `--sequences <id1,id2,...>` - include only selected sequences,
* `--experiments <id1,id2,...>` - include only selected experiments.

Example:

.. code-block:: bash

	vot report --workspace ./workspace --format html mytracker

Custom report configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use `-c` or `--configuration` to load report settings from a separate YAML file. The file
contains the report configuration directly, rather than a top-level `report` key:

.. code-block:: yaml

	index:
	  - type: table
	  - type: plots

The configuration can also select additional report elements, define tracker
ordering, or provide custom plotting style hooks. For example:

.. code-block:: yaml

	index:
	  - type: vot.report.common.SequenceOverlapPlots
	    ignore_masks: _ignore
	sort:
	  experiment: baseline
	  analysis: Quality
	  result: 0

Generate the report with the custom configuration:

.. code-block:: bash

	vot report --workspace ./workspace --configuration ./report.yaml --format html mytracker

Without `--configuration`, the CLI uses the `report` section in the workspace's
`config.yaml`. If no report elements are configured, the default overview (analysis
table, plots and speed plots) is generated. The available elements are described in :doc:`tutorials/report`.

Pack tracker results
--------------------

Create a submission archive for a tracker. This command is needed for
participation in VOT challenges, but can also be used to create a standardized output archive for any tracker.
The archive is written to the workspace as `<tracker>_<timestamp>.zip`. It is only created
when the tracker has results for every experiment and sequence.

.. code-block:: bash

	vot pack [--workspace <path>] <tracker>

Arguments and options:

* `<tracker>` - tracker identifier,
* `--workspace <path>` - workspace directory.

Example:

.. code-block:: bash

	vot pack --workspace ./workspace mytracker

Prepare sequences
-----------------

`vot sequences` turns your own videos and annotations into sequences and derives test
sequences from existing ones. Each action has its own help:

.. code-block:: bash

	vot sequences <action> --help

Actions that work on a workspace take `--workspace <path>` (default: current directory) and
use its sequences folder. The others take sequence directories as arguments. `import-video`
and the actions that derive a new sequence add it to the `list.txt` of the folder that holds it.

Import and inspect:

* `list` - list the sequences of the workspace with their channels, frame counts and
  whether they have a groundtruth,
* `import-video <video> [--name <name>] [--fps <fps>] [--quality 1-5] [--channel <name>]` -
  import a video as a new sequence of the workspace. The groundtruth has to be added before
  the sequence can be evaluated,
* `extract-frames <video> <output_dir> [--fps <fps>] [--start-frame <n>] [--quality 1-5] [--channel <name>]` -
  extract the frames of a video with ffmpeg,
* `yolo-to-vot <source> <destination> [--fps <fps>]` - convert a folder of PNG frames with YOLO
  labels to a sequence,
* `metadata <sequence> [...] [--fps <fps>] [--width <w>] [--height <h>] [--length <n>] [--force]` -
  write the `sequence` metadata file. Size and length are read from the frames when not given,
* `anchors <sequence> [...] [--force]` - write the `anchor.value` file used by the multistart
  experiment, with a single anchor on the first frame,
* `remove <name> [--force]` - delete a sequence folder and its `list.txt` entry, after asking.

Derive new sequences:

* `slice <source> <output_dir> <begin_frame> <end_frame>` - copy a range of frames
  (1-based, inclusive),
* `subsample <source> <output_dir> <step>` - keep every `step`-th frame,
* `reverse <source> <destination>` - reverse the order of the frames,
* `delayed-init <source> [--count <n>] [--repetitions <k>] [--output-base <dir>]` - write `k`
  variants that drop the first `n`, `2n`, ... `kn` frames,
* `speedup <source> <output_dir> [--factors 2 3 4 5] [--start-frame <n>] [--end-frame <n>] [--prefix <name>]` -
  write one subsampled variant per factor (frames are 0-based here),
* `baseline <source> <output_dir> [--start-frame <n>] [--end-frame <n>] [--concatenate <sequence>]` -
  write a slice at the original frame rate, optionally followed by another sequence,
* `size-slices <source> <output_dir> --size-range <min:max:label> [...]` - cut a slice of
  `--target-frames` frames (default 100) for each range of target sizes.

The actions that write one fixed output folder (`baseline`, `speedup`, `size-slices`) replace a
sequence already in that folder, but refuse to overwrite anything that is not a sequence.

Example:

.. code-block:: bash

	vot sequences import-video drone.mp4 --name drone --workspace ./workspace
	vot sequences slice ./workspace/sequences/drone ./workspace/sequences/drone_start 1 300
	vot sequences list --workspace ./workspace
