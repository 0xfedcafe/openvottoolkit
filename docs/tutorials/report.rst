Report generation
=================

This tutorial shows how to generate reports from tracker results in a workspace.

Goal
----

At the end, you will be able to generate:

* an HTML report,
* a LaTeX report,
* plot/video exports.

Prerequisites
-------------

Before generating a report, make sure you have:

* an initialized workspace,
* at least one integrated tracker,
* evaluation results (run `vot evaluate`).

Step 1: Run evaluation
----------------------

Generate tracker outputs first:

.. code-block:: bash

	vot evaluate --workspace ./workspace mytracker

You can provide multiple trackers:

.. code-block:: bash

	vot evaluate --workspace ./workspace tracker_a tracker_b

Step 2: Generate a basic HTML report
------------------------------------

Create a default report:

.. code-block:: bash

	vot report --workspace ./workspace --format html mytracker

If `--name` is not provided, the toolkit creates a timestamp-based report name.

Step 3: Choose report format
----------------------------

The command supports three formats:

* `html` - interactive browser report,
* `latex` - LaTeX document output,
* `plots` - exported plot/video files only.

Examples:

.. code-block:: bash

	vot report --workspace ./workspace --format latex --name paper_report mytracker
	vot report --workspace ./workspace --format plots --name figures mytracker

Step 4: Filter report content
-----------------------------

You can restrict report generation to selected experiments and sequences.

.. code-block:: bash

	vot report --workspace ./workspace \
	  --experiments baseline,realtime \
	  --sequences bike1,bike2 \
	  --format html \
	  --name focused_report \
	  mytracker

This is useful for faster iteration when debugging integrations or preparing a concise comparison.

Step 5: Compare multiple trackers
---------------------------------

Generate one report with multiple trackers:

.. code-block:: bash

	vot report --workspace ./workspace --format html tracker_a tracker_b tracker_c

The toolkit sorts trackers according to report configuration and places all selected trackers in one output document.

Step 6: Customize reports in `config.yaml`
------------------------------------------

Workspace report behavior is controlled by the `report` section in `config.yaml`.

The available configuration blocks are:

* `report.title` - title of the document (default: `VOT Report`),
* `report.style` - plot/axes/figure callables,
* `report.sort` - tracker ordering before report generation,
* `report.index` - list of report generators to include.

The same configuration can also be kept in a file of its own and passed with
`vot report --configuration <file>` (see :doc:`/cli`).

A custom index with the table and the plots only (the default overview also has the
speed plots):

.. code-block:: yaml

	report:
	  index:
	    - type: table
	    - type: plots

You can also include additional built-in report generators:

.. code-block:: yaml

	report:
	  index:
	    - type: table
	    - type: plots
	    - type: vot.report.common.SequenceOverlapPlots
	      ignore_masks: _ignore

For a description of each element see :ref:`report-elements` below.

Sort trackers by a selected analysis output before plots/tables are produced:

.. code-block:: yaml

	report:
	  sort:
	    experiment: baseline
	    analysis: <analysis-name>
	    result: 0

Notes:

* `experiment` must match experiment identifier from the stack (for example `baseline`).
* `analysis` must match `Analysis.name` (not necessarily class name).
* `result` is a zero-based index into analysis outputs returned by `describe()`.

Define local style hooks in your workspace (for example `report_hooks.py`):

.. code-block:: python

	from matplotlib.axes import Axes
	from vot.report import DefaultStyle

	class BasicStyle(DefaultStyle):
	    def line_style(self, opacity=1):
	        style = super().line_style(opacity=opacity)
	        style["linewidth"] = 2
	        return style

	    def point_style(self):
	        style = super().point_style()
	        style["s"] = 40
	        return style

	def basic_plot_style(index):
	    return BasicStyle(index)

	def basic_axes(figure, rect=None, _=None):
	    axes = Axes(figure, rect or [0, 0, 1, 1])
	    axes.grid(visible=True, color=[0.85, 0.85, 0.85], linestyle="--", linewidth=1)
	    figure.add_axes(axes)
	    return axes

Reference these hooks from `config.yaml`:

.. code-block:: yaml

	report:
	  style:
	    plots: report_hooks.basic_plot_style
	    axes: report_hooks.basic_axes

Explicit tracker-ordering example in `config.yaml`:

.. code-block:: yaml

	report:
	  sort:
	    experiment: baseline
	    analysis: Quality
	    result: 0

The `analysis` value above must match an analysis name that exists in your stack. If your stack defines a different name, replace `Quality` accordingly.

After editing `config.yaml`, regenerate the report:

.. code-block:: bash

	vot report --workspace ./workspace --format html tracker_a tracker_b

.. _report-elements:

Available report elements
--------------------------

All report elements are specified under ``report.index`` in ``config.yaml`` using the
``type`` key. Some elements have a short alias (``table``, ``plots``, ``speed_plots``,
``failure_plots``, ``preview_videos``, ``failure_heatmap``, ``failure_rate_heatmap``); all
others must use the full Python class path.

**table** (``vot.report.common.StackAnalysesTable``)
  Produces an overview table of all per-tracker scalar measures computed by the
  analyses defined in the stack. Each row is a tracker; each column group corresponds
  to one experiment/analysis combination. Columns are ranked so that the best result
  in each column is highlighted.

  Parameters:

  * ``sequences`` *(list of names)* — only these sequences are included.
  * ``experiments`` *(regex)* — only matching experiments are included, and each gets a
    table in its own section instead of the merged overview.
  * ``sort`` — orders the rows, with the same keys as ``report.sort``.

  .. code-block:: yaml

  	- type: table

**plots** (``vot.report.common.StackAnalysesPlots``)
  Produces one plot per analysis output (scatter plots for 2-D point results, line
  plots for curve/plot results) for every experiment in the stack. All trackers are
  drawn in reverse score order so that the best-performing tracker is rendered on top.

  Parameters:

  * ``sequences`` *(list of names)* — only these sequences are included.

  .. code-block:: yaml

  	- type: plots

**SequenceOverlapPlots** (``vot.report.common.SequenceOverlapPlots``)
  Produces one overlap-over-time line plot per sequence for every experiment. Each
  line represents one tracker run. This element is only compatible with multi-run
  experiments (``MultiRunExperiment``); it is silently skipped for other experiment
  types.

  Parameters:

  * ``ignore_masks`` *(string, default ``_ignore``)* — object identifier used to
    fetch per-frame ignore masks from the dataset (regions marked with this label are
    excluded from the overlap calculation).

  .. code-block:: yaml

  	- type: vot.report.common.SequenceOverlapPlots
  	  ignore_masks: _ignore

**speed_plots** (``vot.report.common.SequenceSpeedPlots``)
  Plots the frame rate of every tracker over the frames of each sequence, for multi-run
  and multistart experiments. The line is a rolling median, the raw frame rates are
  drawn faintly behind it, and dots mark the frames where a tracker was started again.
  It is part of the default overview, and it computes the speed itself, so the stack
  does not have to declare a speed analysis.

  Parameters:

  * ``skip_initial`` *(integer, default ``5``)* — leading frames left out of the curve.
  * ``smooth`` *(integer, default ``25``)* — frames of the rolling median; ``1`` draws the
    raw frame rates.

**failure_plots** (``vot.report.common.SequenceFailureCurvePlots``)
  For supervised experiments, three plots per sequence with a line per tracker: the
  running count of failures, of crashes, and of both together. This element has no
  parameters.

**failure_heatmap** (``vot.report.heatmap.FailureHeatmap``)
  For supervised experiments on sequences that each sweep one variable, such as the
  size of the target or the speed-up of the video: the mean number of failures per
  value, with a row per tracker. Sequences with the same value share a column. When a
  tracker crashed, a crashes heatmap and a robustness heatmap (failures and crashes
  together) are added.

  Parameters:

  * ``axis`` *(``size`` or ``name``, default ``size``)* — the value of a sequence is the
    diagonal of its groundtruth box, or a number read from its name.
  * ``diagonal`` *(``mean``, ``init``, ``min`` or ``max``, default ``mean``)* — which
    diagonal is used with ``axis: size``.
  * ``pattern`` *(regex)* — with ``axis: name``, a pattern with one group that captures
    the value, for example ``_speedup_(\d+)x_``.
  * ``numeric`` *(boolean, default ``true``)* — sort the values as numbers.
  * ``decimals`` *(integer, default ``0``)* — decimals shown in the cells.
  * ``axis_title`` *(string)* — title of the horizontal axis.
  * ``sequences``, ``experiments`` *(regex)* — only matching sequences and experiments
    are included.
  * ``category`` *(default ``category``)*, ``category_order`` — the registry key that
    groups the rows into bands, and the order of the bands.
  * ``scheme`` *(default ``viridis``)* — colour scheme of the cells.

  .. code-block:: yaml

  	- type: failure_heatmap
  	  axis: name
  	  pattern: _speedup_(\d+)x_
  	  axis_title: Speed-up

**preview_videos** (``vot.report.video.PreviewVideos``)
	Shows what the trackers reported on every sequence, as videos. This element is only
	compatible with multi-run and multistart experiments; it is silently skipped for
	other experiment types.

	There are two ways to get the regions into the picture.

	*Interactive previews* (``interactive: true``, HTML reports only) store one video of
	the plain frames per sequence, and the report page draws the regions over the
	playing video. A preview is a player of its own:

	* Under the picture every tracker, and the groundtruth, has a line. Its name
	  switches it on and off, for all previews of the page at once; pointing at a line
	  emphasises that tracker in the picture.
	* The line of a tracker shows its overlap with the groundtruth over the whole
	  sequence as a filled curve, with a tick wherever it failed or crashed, and a
	  running count of both. The line of the groundtruth shows where the target is
	  annotated. Pressing or dragging on the lines moves the video there.
	* A small picture in a corner follows the target enlarged (``zoom``), for targets a
	  few pixels wide, and every tracker leaves a short trail of where it has just
	  been (``trails``). A cross marks the place where a tracker was lost.
	* The bar has play and single-frame steps (also the space bar and the arrow keys;
	  with shift the arrows step ten frames), the frame number and time, four speeds
	  from a quarter to double, a list of the repetitions or anchor runs when there
	  are several, and full screen.

	On a single-object sequence a tracker has the colour it has in the tables and
	plots of the report, as long as that gives every tracker a colour of its own;
	with more trackers than the report has colours, and on multi-object sequences,
	the colours come from a longer list.

	Experiments that do not transform their sequences share the video file of a
	sequence (``sequences/<sequence>.mp4``), so a report needs one video per sequence
	however many trackers and experiments it covers; the regions and overlaps are
	stored beside it as ``<experiment>/<sequence>.overlay.js``. The ``plots`` format
	leaves interactive previews out, because a video of plain frames shows nothing
	without the page.

	*Rendered videos* (the default) have the regions drawn into the frames, so every
	file can be passed on and played anywhere. All trackers share one video per
	sequence unless ``separate``, ``group`` or ``groups`` says otherwise.

	Parameters:

	* ``groundtruth`` *(boolean, default ``false``)* - show the groundtruth regions. In an
	  interactive preview the groundtruth is always available and this sets whether it
	  starts switched on.
	* ``interactive`` *(boolean, default ``false``)* - interactive previews as described
	  above.
	* ``crf`` *(integer from 0 to 51, default ``23``)* - constant rate factor of the H.264
	  encoder: a lower value keeps more detail in a larger file, and six more roughly
	  halve the size. It applies when the ``ffmpeg`` program writes the videos, which
	  it does whenever it is on the search path or the ``imageio-ffmpeg`` package is
	  installed; without it the toolkit falls back to scikit-video and then to OpenCV,
	  whose files have no such setting and may not play in a browser.

	The remaining parameters apply to rendered videos only.

	* ``separate`` *(boolean, default ``false``)* - one video per tracker, with running
	  counts of its failures and crashes.
	* ``legend`` *(boolean, default ``true``)* - name the trackers of a shared video in a
	  strip under the frame, next to a patch of their colour. Unset it to write the names
	  next to the boxes instead; they are then drawn over each other whenever several
	  trackers are on the same target.
	* ``fill`` *(boolean, default ``true``)* - fill the regions with their colour. Unset
	  it to draw outlines only, which keeps small targets visible.
	* ``group`` *(integer, default ``0``)* - the largest number of trackers in one video;
	  ``0`` puts all of them into one. The smallest number of videos that respects the
	  limit is used, and the files are named ``<sequence>_group1.mp4``,
	  ``<sequence>_group2.mp4`` and so on.
	* ``interleave`` *(boolean, default ``true``)* - how ``group`` splits the trackers.
	  If set, they are dealt out in turn in the order of the report (the order of the
	  ``sort`` setting, when there is one), so every video mixes trackers from the start
	  and the end of that order: thirteen trackers with ``group: 5`` give the videos
	  1-4-7-10-13, 2-5-8-11 and 3-6-9-12. If unset, every video takes the next trackers
	  in that order.
	* ``groups`` *(list of lists of tracker identifiers, default empty)* - name the
	  trackers of every video yourself, in place of the split by size. Trackers that
	  are not listed are left out, so this also selects a few trackers for a video.

	Within a shared video every tracker gets a colour by its place in that video, so
	the colours of a video are all different as long as it holds no more trackers than
	the style has colours (eight besides the groundtruth by default).

	.. code-block:: yaml

		- type: preview_videos
		  interactive: true
		  groundtruth: true

	.. code-block:: yaml

		- type: preview_videos
		  groundtruth: true
		  fill: false
		  group: 5

	.. code-block:: yaml

		- type: preview_videos
		  groups:
		    - [tracker_a, tracker_d]
		    - [tracker_b, tracker_c]

**failure_rate_heatmap** (``vot.report.heatmap.FailureRateHeatmap``)
  Shows under which conditions the trackers lose the target, for supervised experiments
  on ordinary sequences in which the target changes size and speed from frame to frame.
  (``failure_heatmap`` is the element for sequences that sweep one variable, one value
  per sequence.) Every failure is attributed to the state of the target in the frame
  where it happened, and a cell shows *failures per 1000 evaluated frames* in that
  state: the frames the tracker spent tracking a target in the state plus those in
  which it lost it. Rates of states a dataset shows rarely are thereby comparable with
  rates of common ones. It is silently skipped for other experiment types.

  The state of the target is taken from the groundtruth:

  * *size*: the diagonal of its bounding box, in pixels;
  * *motion*: the largest shift of the box centre between two consecutive frames among
    the last ``window`` frames, as a fraction of the diagonal.

  Up to four heatmaps are produced per experiment, each with a row per tracker, grouped
  into bands by the ``meta_category`` of the tracker in the registry:

  * failure rate by target size;
  * failure rate by target motion;
  * failure rate by size and motion, one panel per tracker category. Size and motion are
    related (a small target moves further in units of its own size); this shows each
    with the other held;
  * the share of start attempts that crashed, by target size. It appears only when some
    cell would show a share above zero.

  Cells that hold no rate are drawn apart from the colour scale, and a legend under the
  figure names the kinds that occur:

  * a cross on a colour of its own: the tracker *cannot start* at this size, because at
    least ``cannot_start`` of its start attempts crashed. The frames it still has there
    come from targets that shrank while tracked, so their rate is not that of a tracker
    started at this size. In a category panel such a tracker is left out of the row,
    and the row is marked when that leaves no tracker;
  * light grey: fewer than ``minimum`` evaluated frames (per tracker in a category
    panel);
  * sizes and shifts the data hardly contains are not drawn: a column or row is drawn
    from the first to the last one in which at least ``filled`` of the cells hold
    something.

  Failures in a frame where the target is not in view say nothing about size or motion.
  They are left out, and the figures state their share of all failures.

  In the HTML report the heatmaps are live (Vega-Lite): pointing at a cell shows the
  counts behind it, that is the failures and the evaluated frames, or the crashed and
  all start attempts. The specification of each is also written beside the report as
  ``<identifier>.vl.json``. The LaTeX report and the ``plots`` format get the same
  heatmaps as static figures; the HTML report holds those too, hidden until
  "Static heatmap duplicates" is ticked in its filter panel.

  Parameters:

  * ``size_bins`` *(list of numbers, default: from the data)* — edges of the size bins,
    in pixels. ``n`` edges give ``n + 1`` bins: one below the first edge, one from the
    last edge up.
  * ``size_bin_count`` *(integer, default ``10``)* — number of size bins if ``size_bins``
    is not set.
  * ``motion_bins`` *(list of numbers, default: from the data)* — edges of the motion
    bins, as fractions of the diagonal per frame.
  * ``motion_bin_count`` *(integer, default ``6``)* — number of motion bins if
    ``motion_bins`` is not set.
  * ``window`` *(integer, default ``5``)* — frames over which the largest shift is taken.
  * ``joint`` *(boolean, default ``true``)* — also draw the heatmap by size and motion.
  * ``joint_size_bins`` *(list of numbers, default: every second edge of ``size_bins``)* —
    edges of the size rows of that heatmap. Each has to be one of ``size_bins``; others
    are left out.
  * ``minimum`` *(integer, default ``1000``)* — evaluated frames a cell needs to show a
    rate.
  * ``attempts`` *(integer, default ``30``)* — start attempts a cell needs to show a
    crash share, and to mark a tracker as unable to start.
  * ``cannot_start`` *(number, default ``0.9``)* — share of crashed start attempts from
    which a tracker counts as unable to start at a size.
  * ``filled`` *(number, default ``0.25``)* — share of its cells a column or row needs
    to hold something to be drawn.
  * ``category`` *(string, default ``category``)*, ``category_order`` *(string)* — the
    tracker metadata key to group rows by, and the order of the bands as a
    comma-separated list.
  * ``sequences`` *(string)*, ``experiments`` *(string)* — regular expressions that
    restrict the sequences and the experiments.
  * ``scheme`` *(string, default ``viridis``)* — the colour scheme; a name that both
    matplotlib and Vega know. The colours run logarithmically between fixed rates (3
    and 300 for size, 0.3 and 1000 for motion), so the figures of different datasets
    can be compared.

  Bins that are not set are taken from the groundtruth of the sequences of the
  experiment: the edges are chosen so that every bin holds about the same number of
  frames, and rounded to two significant digits. They do not depend on the trackers.
  Every dataset gets its own edges this way, so set the edges to compare the figures of
  different datasets or to keep a figure reproducible. The edges of a figure can be read
  from its axis labels.

  The counts behind the figures come from the analysis
  ``vot.analysis.failurestates.FailureStates``; its results are cached like those of any
  other analysis, so a second report with the same bins is quick.

  .. code-block:: yaml

  	- type: failure_rate_heatmap

  .. code-block:: yaml

  	- type: failure_rate_heatmap
  	  experiments: ^baseline$
  	  minimum: 500
  	  size_bins: [6, 12, 24, 48]
  	  joint_size_bins: [12, 24]
  	  category_order: Siamese Networks, Correlation Filters

  The edges below suit targets of a few pixels to a few dozen. They were the defaults
  before the bins were taken from the data:

  .. code-block:: yaml

  	- type: failure_rate_heatmap
  	  size_bins: [4, 6, 8, 10, 12, 16, 20, 28, 40, 60]
  	  motion_bins: [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
  	  joint_size_bins: [6, 8, 12, 20, 40]

Where outputs are stored
------------------------

Report outputs are stored in:

.. code-block:: text

	<workspace>/reports/<report-name>/

Typical files include:

* `report.html` for HTML format,
* `report.tex` for LaTeX format,
* `*.png`, `*.pdf`, `*.avi` exports for plots format.

Notes on report content
-----------------------

By default, report content is based on report configuration in the workspace.
If no custom report configuration is present, the toolkit generates a default overview: the analysis table, the analysis plots and the speed plots.

Troubleshooting
---------------

* **No trackers resolved**: verify tracker identifier in `trackers.ini` and command arguments.
* **No experiments/sequences selected**: check names used in `--experiments` and `--sequences`.
* **Empty report**: ensure evaluation has completed for the selected tracker(s).
* **Missing dependencies for rendering**: start with `--format html` (most robust default).