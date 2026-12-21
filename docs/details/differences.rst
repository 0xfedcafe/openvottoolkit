Differences from the official toolkit
=====================================

This page lists the known differences in behaviour between this fork (0.9.2) and the
official VOT toolkit 0.9.0, as of its ``master`` branch at commit ``21a34c6`` (20 October
2026). A difference is listed when it can change what you get: the results stored for a
tracker, the numbers computed from them, whether an experiment or an analysis runs at all,
or the files that are written. Type annotations, refactoring and new features that are
off unless configured are not listed here; the new features are summarised at the end.

Where a difference was reported to the official toolkit, the issue is linked. State the
toolkit and the version you used when you publish results.

The ``crossval`` folder of the repository checks this page: it runs the same trackers with
this fork, the official toolkit 0.9.0 and vot-toolkit 0.7.1, compares the trajectories
byte for byte and the scores value by value, and reports which differences this page
explains and which it does not (``crossval/README.md``).

.. contents::
   :local:
   :depth: 1


Experiments that stop in 0.9.0
------------------------------

**The supervised experiment runs with TraX and Python trackers.** In 0.9.0 the experiment
gives a single-object TraX tracker its initial state as a (region, properties) pair, which
the runtime counts as two objects, and asks it for an update without objects, which the
runtime refuses. A multi-object TraX tracker and a Python tracker get past the
initialization and stop when the experiment reads the properties of the list they return.
No built-in runtime can run the reset-based experiment of the VOT2013 to VOT2019
short-term stacks. This fork gives every runtime the objects in the form it expects.

**The multistart experiment runs.** In 0.9.0 the experiment builds the query for the
tracker from an object state instead of a region and stops with
``TypeError: ObjectQuery.state must be a Region`` before the tracker is started. This
affects the VOT2020 to VOT2022 short-term stacks and the VOT2019 and VOT2020 RGB-TIR
stacks.

**Realtime experiments run.** In 0.9.0 the realtime runtime is not an online runtime: the
supervised experiment refuses it and the unsupervised and multistart experiments call a
method it does not implement. This affects every experiment with a ``realtime`` section. A
slow tracker keeps the delay a call leaves over, as in the official development branch;
the runtime of 0.9.0 forgets a delay shorter than one frame interval. How the grace period
is counted is unchanged. See `Reported to the official toolkit`_ for both. A
multi-object tracker is not given objects that appear after the first frame, as the
official runtime states: such a run stops with an error before its first frame and stores
no results. ``late_objects: true`` in the ``realtime`` section allows them, see
`Additions`_.

**The re-detection experiment runs.** In 0.9.0 the re-detection experiment of the
long-term stacks stops with "Local cache is required for redetection transformer": the
experiments are created before the workspace storage exists, so its transformers get no
cache. The sequence it generates would also end after the ``initialization`` frames,
before the target is moved. This fork gives the transformers the workspace cache
(``cache/transformer``) and shows the moved target for the rest of the ``length`` frames.
Every channel of the generated sequence gets its own first frame, where 0.9.0 used the
image of the default channel for all of them, and the groundtruth is stored as a
rectangle.

**The referral experiment runs.** In 0.9.0 the experiment of the VOTS2026 referral stack
stops before the first prompt, as it asks the runtime for results the runtime does not
have. This fork stores a trajectory per prompt. The tracker gets the prompt in the
``prompt`` property and no region: a Python tracker gets ``None`` as the region, a TraX
tracker an empty rectangle (``0,0,0,0``), because TraX has no unknown region (the TraX
library crashes on one), and a folder tracker the state ``0``, as
:doc:`protocols` describes.

**The supervised experiment starts on the first annotated frame.** In 0.9.0 the tracker
is initialized on frame 0, and reinitialized ``skip_initialize`` frames after a failure,
with whatever groundtruth is there; on a frame without a groundtruth region the tracker
cannot be given one and the run stops. This fork initializes and reinitializes on the next
frame that has a groundtruth region and leaves the frames in between unscored. Sequences
that are annotated in every frame, as the VOT short-term datasets are, are not affected.
What happens while the target is out of view is described in :doc:`limitations`.


Running trackers
----------------

**Tracker crashes are recovered, not fatal.** In 0.9.0 an error of the tracker process (an
exception or a timeout) aborts the sequence, so a tracker that crashes gets no result
there. With ``recover`` (the default) this fork restarts the tracker and continues:

* In a supervised experiment the frame is marked as a crash and the tracker is
  reinitialized after ``skip_initialize`` frames, as after a failure. A crash during an
  initialization is marked on that frame. ``recover_limit`` stops the run after that many
  consecutive crashes; the default 0 sets no limit.
* In an unsupervised (one-pass) experiment the frames answered before the crash are kept,
  the frame of the crash is marked and the rest of the sequence has no output. With
  several objects every object is marked from the crash on, or from its first frame if it
  appears later.

Set ``recover: false`` on the experiment to get the official behaviour. Recovery applies
to the TraX and Python runtimes; an error of a tracker run through a folder of files still
aborts the sequence. Such an error is a tracker error like any other, so
``vot evaluate --persist`` goes on with the next sequence and the output of the tracker is
written to a log file. In 0.9.0 it ended the evaluation.

A recovered crash is a result. A later ``vot evaluate`` skips the sequence, as it skips
every sequence with results, so a crash with a passing cause, such as a timeout on a busy
machine, stays in the scores. After each experiment ``vot evaluate`` lists the sequences
whose results hold a crash, from this run or an earlier one, by their names in the dataset
and with the command that runs them again: ``vot evaluate --force --sequences <names>``.
With ``--force`` the stored runs of a sequence are removed before it is run again, so none
of them is left when the new evaluation stops early after three identical runs. In 0.9.0
``--force`` found the three stored runs identical and stopped again before running
anything. The analysis cache does not notice new results: delete ``cache/analysis`` in the
workspace after running sequences again (see :doc:`limitations`).

A result file that cannot be read, such as one cut short when a run was interrupted, does
not stop ``vot evaluate``: the sequence is listed in the same way, and running it again
with ``--force`` replaces the file. In 0.9.0 the evaluation stopped with an error when it
read such a file to compare the stored runs. ``vot evaluate`` also warns about names
given with ``--sequences`` that the dataset does not have.

**Folder trackers.** A tracker run through a folder of files can run several times on one
sequence, once for every repetition of an unsupervised experiment and every prompt of a
referral one; each run gets a new folder. In 0.9.0 the folder of a successful run was kept,
and the next run stopped the evaluation with "Tracker is already running".

**Python trackers.** The ``python`` protocol differs in these ways:

* A single-object tracker in an unsupervised experiment always runs as a single-object
  tracker. In 0.9.0 the first repetition took the multi-object path, which stored the time
  of the initialization in the first frame and stopped with an error when the target was
  not visible in frame 0.
* Masks and polygons can be exchanged with the tracker. In 0.9.0 initializing with a mask
  and returning a polygon or a mask ended in an error. Masks are sent as
  ``{"mask": rows, "offset": [x, y]}``.
* A frame with several channels (RGB-D, RGB-T) is given to the tracker as one file path
  per channel, as a frame with one channel already was. 0.9.0 sent decoded images.
* ``multiobject`` in the tracker definition decides whether the tracker is given all
  objects at once, before the ``multiobject`` attribute of the tracker object. 0.9.0
  accepted the option and ignored it.
* The ``env_*`` variables and the ``paths`` of the tracker definition are applied to the
  tracker process. 0.9.0 accepted and ignored them. Relative paths are taken from the
  folder of the registry file that defines the tracker, as for the other protocols.
* Any exception in the tracker process is reported at once with its traceback. In 0.9.0
  only some exception types were; the others ended the process silently and the run
  waited for the timeout, or forever without one.
* A tracker can answer ``None``, the form in which it is given an unknown region; it is
  stored as an unknown region. An answer that is not a region is a tracker error, so
  ``vot evaluate --persist`` goes on with the next sequence. In 0.9.0 either one ended the
  evaluation with a ``ValueError``.

**TraX trackers.** A ``paths`` entry is accepted with the plain ``trax`` protocol and
added to the library path; 0.9.0 stopped with an error. The library path no longer grows by
one copy of the tracker's ``linkpaths`` for every sequence. The link paths are added after
the library path (``LD_LIBRARY_PATH``, ``PATH`` on Windows) the tracker would get anyway,
its own or the toolkit's, and a tracker without link paths keeps that path unchanged. In
0.9.0 the link paths replaced the inherited path, for most trackers with an empty one, so
libraries found through it, such as those of ``module load cuda``, were missing.

**Ignore masks in single-object experiments.** A sequence with an ``_ignore`` object is not
split for it: the tracker runs on the targets only, and the analyses can still read the
mask. In 0.9.0 a single-object experiment made a sequence of the mask as if it were a
target, ran the tracker on it and scored it. A sequence with one target and an
``_ignore`` object keeps its own name in the results, where 0.9.0 stored them under
``<sequence>_<target>``.

**Matlab and Octave trackers.** The ``octave`` entry naming the Octave executable is
used; 0.9.0 stopped with an error. Single quotes in tracker paths are escaped.

**Tracker definitions.** A tracker with a ``metadata`` mapping or with ``tags`` given as a
list is loaded; in 0.9.0 either one stopped the whole workspace from loading. A ``#tag``
reference also selects trackers that have no results yet; in 0.9.0 it only found trackers
with results, so ``vot evaluate #tag`` evaluated nothing on a new workspace. A folder in
``results/`` whose name is not a valid tracker reference is skipped instead of stopping the
lookup.

**Region conversion.** These conversions are used by the ``convert`` option of the Python
and folder runtimes and by the re-detection transformer:

* A rectangle converted to a mask is placed at the rectangle. 0.9.0 added the offset
  twice, so the mask landed at twice the coordinates. A rectangle with fractional
  coordinates is cut to whole pixels, while the overlap rounds them, so its mask can lie a
  pixel from it: a 5 x 5 box at 10.6, 10.6 overlaps its mask 0.47. A rectangle that lies
  wholly at negative coordinates cannot be converted, in either toolkit.
* A mask converted to a rectangle is a rectangle that covers every pixel of the mask.
  0.9.0 returned a polygon one pixel narrower and one pixel shorter than the mask. A mask
  converted to a polygon is unchanged: its corners are on the first and last pixel of the
  mask, and rasterized it covers the same pixels as the rectangle. Converted from that
  polygon to a rectangle, it is therefore one pixel narrower and shorter.

**Order of objects.** The objects of a multi-object sequence are read in the order of
their names. 0.9.0 used the order in which the file system listed the
``groundtruth_*.txt`` files. When several objects start in the same frame, this decides
the order in which they are given to the tracker.

**Objects that appear later.** In an unsupervised run of a multi-object tracker, an object
that first appears after frame 0 is marked as initialized on the frame it appears in, and
the frames before it have no output, as with a single-object tracker. In 0.9.0 every
object was marked on frame 0, so the frame where the tracker is given the object was
scored with the answer of the tracker and the ``burnin`` of the accuracy was counted from
frame 0. Here that frame is scored as the initialization frame of every other object is
in both toolkits: it is left out with the ``burnin`` frames, and where ``burnin`` is 0, as
in the VOTS stacks, it counts with an overlap of zero. The tracked objects of the VOTS2025
validation sequences all start in frame 0. The point accuracy leaves out the frame after
the initialization of such a point, as both toolkits do for a single-object tracker and
for a point queried in frame 0 (see :doc:`limitations`); 0.9.0 left out the frame of the
query instead and scored the frame after it.


Reading data and results
------------------------

**Results of earlier runs are removed.** Writing a trajectory removes the file of the
other format (``name.txt`` next to ``name.bin`` or the reverse) and the property files
(``name_<property>.value``) of properties the new run does not report. In 0.9.0 they
stayed: after ``results_binary`` was changed between runs the analyses read the text file,
which could be the older one, and a property of an earlier run, such as a confidence that
the tracker no longer reports, was read with the new trajectory. A results folder that
already holds both files is read as in 0.9.0, the text file first, and ``vot pack`` packs
that same file; 0.9.0 packed the binary one.

**Result files with crashes are not portable.** Crash frames are stored with the special
code 3. The official toolkit reads the code but its analyses do not know it, so it would
treat those frames as ordinary predictions when analysing such results. Results without
crashes are interchangeable.

**Region text.** A line with a non-finite number (``nan`` or ``inf``) anywhere in it is
read as an unknown region. In 0.9.0 only ``nan`` was recognised, and only for some
numbers of values: ``inf`` was kept as a coordinate, and a single ``nan`` stopped with an
error. A line with 3, 5, 7 or another odd number of values above one is an error; 0.9.0
put ``None`` in the trajectory.

**Sequences.**

* GOT-10k sequences load. In 0.9.0 the first access to their length or groundtruth stopped
  with an error. A test sequence annotated only in its first frame is padded with unknown
  regions.
* Blank lines in ``list.txt`` are skipped. In 0.9.0 a blank line named the dataset folder
  itself and the dataset did not load.
* A sequence with a ``sequence`` file is read as in 0.9.0: its ``channels.*`` entries say
  where each channel is. ``vot initialize`` writes them for every dataset it downloads
  through a ``description.json``; VOT-TIR2015, a plain archive, has no such file.
* A sequence without a ``sequence`` file can have its frames in ``color/``, ``depth/`` or
  ``ir/``, or numbered images with any number of digits in the sequence folder. 0.9.0 only
  read ``%08d.jpg`` from the sequence folder. When both a ``color/`` folder and numbered
  images in the sequence folder exist, this fork reads ``color/``; numbered images in the
  sequence folder are the colour channel also beside a ``depth/`` or ``ir/`` folder.
* Frames numbered from 0 are an error. 0.9.0 read ``%08d.jpg`` from 1 on, so each image
  was paired with the annotation of the frame before it, and with another number of digits
  it found no frames.
* A sequence whose name holds ``[``, ``*`` or ``?`` has the properties of its results read,
  such as the confidence and the time of every frame. 0.9.0 took the name for a pattern
  and found none of them.
* A width, height, length or frame rate in the ``sequence`` file that is not an integer is
  an error. 0.9.0 read it as missing, so ``fps=29.97`` gave no frame rate.
* Hidden ``*.tag``, ``*.label`` and ``*.value`` files are read like the others. A text file
  adds a tag, a binary one (such as a macOS ``._name.tag``) is an error.
* The width, height and size of a sequence whose images and ``sequence`` file do not give
  them are an error. 0.9.0 returned ``None``.

**Downloads.**

* Temporary HTTP errors (429, 500, 502, 503, 504) are retried up to ten times, waiting as
  long as the server asks, or otherwise up to 30 seconds. 0.9.0 failed at once. This also
  applies when a download that broke off is started again from the beginning.
* A download that broke off goes on only with a part that starts where the received bytes
  end (``206`` with a matching ``Content-Range``). A server that sends the whole file
  (``200``) replaces what was received; any other answer starts the file over. Each start
  from the beginning counts against the ten retries, so a server that ignores the range
  and keeps breaking off ends the download with an error. 0.9.0 appended whatever the
  server answered, and kept the answer to a new start whatever its status, so an error
  page could be stored as the file.
* A response without a ``Content-Length`` fails that sequence only. In 0.9.0 it stopped
  the whole download with an error.
* A sequence whose channel could not be downloaded is downloaded again next time. 0.9.0
  marked it as complete, so it stayed without images.
* A channel archive that is not found next to ``description.json`` is looked for once more,
  with the description file treated as a folder. This is where the archives of VOT2019
  RGB-TIR are, see `#138 <https://github.com/votchallenge/toolkit/issues/138>`__.
* The ``tests/basic`` stack downloads two short sequences of VOT2014, ``sunshade`` and
  ``surfing``, instead of a bundle of three.
* The address of a ``description.json`` can be followed by ``#`` and the names of the
  sequences to download, separated by commas.
* The ``otb50`` and ``otb100`` stacks get their sequences. In 0.9.0 no downloader is
  registered for them, so ``vot initialize otb50`` stops with "Illegal dataset
  identifier". This fork downloads the sequences whose folder is missing, writes
  ``list.txt`` and reads Jogging1, Jogging2, Skating2_1 and Skating2_2, which share a
  folder. The OTB server did not serve the archives when this was written; copy the
  sequence folders of an OTB copy into the dataset folder and only the missing ones are
  downloaded.


Measures
--------

**Robustness counts every interruption.** For a sequence with ``K`` stored repetitions,
the failures ``F`` and the crashes ``C`` are the mean counts per repetition, and the
robustness is ``R = F + C``. A tracker that never crashes has ``R = F``, the robustness of
the official toolkit. Over several sequences each column is averaged with the sequence
length as the weight, as in the official toolkit; robustness is a count of resets per run,
not a rate per frame (`#152 <https://github.com/votchallenge/toolkit/issues/152>`__). The
AR plot uses ``exp(-S * R / N)``. A failure is counted when it ends a run that an
initialization started; 0.9.0 counted every failure marker. The two agree on results
written by either toolkit and differ only on edited ones.

**The expected average overlap is not truncated.** A run that ended in a failure or a
crash is padded with zeros by definition, so the EAO curve extends to the longest sequence
instead of stopping at the longest run of the tracker. 0.9.0 averages the score interval
only over the part of the curve the tracker reached, which raises the EAO of trackers that
fail often (`#151 <https://github.com/votchallenge/toolkit/issues/151>`__). Columns that no
run reaches are left out of the score. The supervised EAO also splits a trajectory into
runs differently in these cases:

* A run starts at its initialization. When the first frames have no groundtruth the
  tracker is initialized later (see above), and the frames before are not part of a run.
  0.9.0 took a run without a failure from frame 0.
* A trajectory without any marker, from a tracker that never ran, is one failed run. 0.9.0
  made it one successful run.
* A failure or crash marker without an initialization before it is a failed run of one
  frame. 0.9.0 paired the n-th failure with the n-th initialization, which dropped a run or
  stopped with an error. 0.9.0 writes no such marker. This toolkit writes one when the
  tracker crashes while it is initialized, so every failed initialization is a failed run
  of one frame and lowers the expected average overlap.

The multistart EAO is unchanged, including two small departures from its definition that
are described in :doc:`limitations`. Two cases that no stack runs into behave differently:

* ``grace: 0`` is rejected. In 0.9.0 it is accepted and no run ever counts as failed.
* A failed run of a single frame adds zero to the first column of the curve. In 0.9.0 that
  column is NaN.

**Accuracy and crashes.** In a supervised experiment a crash frame is left out of the
accuracy, like a failure frame. In a one-pass experiment the frame of a crash and every
frame after it count as zero overlap, as they would for a tracker that kept running and
missed the target. This includes frames where the target is annotated as absent, where a
tracker reporting an empty region would score one; ``ignore_invisible`` leaves them out.
Frames with an unknown groundtruth and the ``burnin`` frames after the initialization are
left out as for any tracker, and with a ``threshold`` the crash frames are dropped like
any other frame with zero overlap. The point accuracy counts the frames lost to a crash,
where the groundtruth is a point, as misses at every threshold. The long-term measures
never count a frame lost to a crash as correct: the precision and recall give it an
overlap of zero, and the frame counts make it a miss where the target is present and a
hallucination where it is absent, so the absence-detection quality gives no credit for
frames the tracker never processed. 0.9.0 has no result for such a sequence at all.

**Long-term precision and recall leave out frames without an answer.** With
``ignore_unknown``, the default, the frames in which the tracker gave no answer are left
out of the precision and the recall: a Python tracker that returned ``None`` or a folder
tracker that wrote ``0``, both stored as unknown regions. In 0.9.0 the option had no
effect. Such a frame counted in the precision at every threshold up to its confidence,
which is 0 unless the tracker reported one, with an overlap of one where the target is
absent and zero where it is present; where the target is absent it also added one to the
recall. TraX trackers cannot give such an answer and are not affected. Set
``ignore_unknown: false`` on ``pr_curve``, ``f_curve`` or ``average_tpr`` to get the
behaviour of 0.9.0.

**Speed.** 0.9.0 has no speed analysis. The ``sequence_speed`` and ``average_speed``
analyses of this fork give the number of timed frames divided by their total time, with
every (re)initialization frame left out, pooled the same way over repetitions and
sequences, so the frame rate is always ``1000 / frame time``. The ``skip_initial`` updates
are the first ones the tracker processed, also in a backward multistart run. In a
multi-object run each frame counts once, with the time the tracker took for all objects,
and a frame on which any object is initialized is left out. A tracker without stored frame
times has no speed, shown as N/A, rather than a speed of zero.

**Multistart bounds.** The multistart analyses limit the regions to the image when
``bounded`` is set. 0.9.0 did so when ``burnin`` was not zero. The stacks use the
defaults (``bounded: true``, ``burnin: 10``) and are not affected.

**Other edge cases.**

* ``multistart_fragments`` runs. In 0.9.0 it always stopped with a ``TypeError``.
* The ``threshold`` of ``CountFrames`` and ``QualityAuxiliary`` is applied: a frame where
  the target is present counts as tracked when its overlap is above the threshold, and
  otherwise as a failure or a miss. In 0.9.0 the option only changed the name of the cached
  result, and every overlap above zero counted as tracked. The stacks keep the default 0.
* ``FScoreCurve`` with a ``beta`` other than 1 weighs the recall by ``beta``, as the F-score
  is defined. 0.9.0 read the points of the precision/recall curve in the wrong order and
  weighed the precision. The stacks keep the default ``beta`` of 1, for which the two
  are the same.
* With ``filter_tag``, the accuracy, success, long-term AR and quality analyses run on
  sequences without an ``_ignore`` object. In 0.9.0 they stopped with a ``TypeError``. The
  VOTS2024 and VOTS2025 ``votstval`` stacks set ``filter_tag``.
* A success plot of a sequence where no object has a scored frame is all zeros and lowers
  the average plot. In 0.9.0 it was ``NaN``, which made the whole average plot ``NaN``.
* The long-term recall of a sequence in which no frame has a groundtruth region is zero.
  In 0.9.0 it was infinite or ``NaN``.
* ``MeanJ``, ``MeanF`` and ``MeanJF`` need results for every object, with the same number
  of runs for each. 0.9.0 left out the objects without results. Complete results score the
  same.
* With no sequences selected the average accuracy is zero. 0.9.0 stopped with a
  ``ZeroDivisionError``.
* ``vot analysis`` and ``vot report`` leave out an experiment that runs on none of the
  selected sequences, with a warning, and stop with an error when no experiment has a
  sequence left, as after a misspelt ``--sequences``.
* The multistart average accuracy of a tracker without a single tracked frame is zero.
  0.9.0 stopped with a ``ZeroDivisionError``.


Running analyses
----------------

**Missing results stop an analysis before it starts.** If a tracker has no results for a
sequence of a selected experiment, ``vot analysis`` and ``vot report`` stop at once and
list what is missing by experiment and tracker. The official toolkit computes everything
else first and then ends without output.

**A one-pass trajectory that goes on after a crash is refused.** The accuracy analyses of
an unsupervised experiment stop with an error when a frame after a crash has a region.
This toolkit never writes such a trajectory.

**Caching.**

* Cached analyses are tied to the toolkit version: a new version computes again instead of
  using values cached by an older one.
* The precision/recall curves of the long-term analyses are cached together with the list
  of sequences their thresholds were computed from. In 0.9.0 a run on a different
  selection of sequences used curves computed with the old thresholds.
* A result that cannot be stored in the cache is computed again next time. In 0.9.0 it
  left an empty file behind, and every later run stopped on it until the file was deleted.
* Looking up the cache no longer creates empty folders in ``cache/analysis``.
* A result dropped from memory, when a run holds more than 10,000 of them, stays in
  ``cache/analysis``. In 0.9.0 dropping it deleted its file, so the next run computed it
  again.
* A cached result whose file cannot be read, such as one cut short when a run was
  interrupted, is computed again and its file written over. In 0.9.0 every later run
  stopped on it until the file was deleted.
* A result that cannot be written to the cache, on a full disk for example, is used all
  the same, with a warning. In 0.9.0 the analysis waited for it forever.

**The results document lists the sequences of every experiment.** The file written by
``vot analysis`` gives each experiment a ``sequences`` list, in the order of its results:
the sequences the experiment selects, as its transformers give them. The top-level
``sequences`` still describes every sequence of the dataset, or of ``--sequences``. In
0.9.0 only the top-level list exists, and it does not match the results of an experiment
whose transformers split or rename sequences.

**Worker processes.** With ``worker_pool_size`` above one, the analysis workers exit when
the ``vot`` process that started them ends.


Reports
-------

**The default report has speed plots.** Without a ``report`` section in the workspace
configuration, a report holds the table, the plots and, new in this fork, one frame rate
plot per sequence and experiment. They run the ``sequence_speed`` analysis and show the
frame rate of every frame, a rolling median and the frames where the tracker was
restarted. Trackers without stored frame times get empty plots, and a plot shows only the
trackers that have results for its sequence.

**HTML reports.**

* A fixed panel lists the trackers and the kinds of report items. Clicking a tracker hides
  it in every plot, clicking a kind hides those items. Every plot and video has a title bar
  that collapses it.
* The "Sequences" entry of the header summarises the sequences per experiment instead of
  listing every name, and comes before the other entries.
* Style sheets are no longer HTML-escaped, so the rules of ``pure.css`` with ``>`` in
  their selectors apply. The visible change is that the last row of a table has no bottom
  border.
* Measure names are spelled "Accuracy"; 0.9.0 printed "Accurarcy" and "Sequence
  accurarcy".

**Table ranks.** A cell without a value (``None`` or ``NaN``) is not ranked, in HTML and
LaTeX tables alike. In 0.9.0 a missing value was sorted as the best one in either
direction, so it was marked first, and a ``NaN`` value could be marked anywhere. An
analysis without results adds no columns; in 0.9.0 its columns had a header and no
values, which shifted the columns after it.

**LaTeX reports.** Figures are placed where they are in the text (``[H]`` with the
``float`` package) instead of floating (``[htbp]``). 0.9.0 also wrote a copy of every plot
as ``<section>_<plot>.pdf`` into the folder ``vot report`` was run from; this fork does not.

**Videos.** MP4 files are encoded with the ``ffmpeg`` program when it is available (H.264,
``crf`` 23), then with scikit-video, then with OpenCV. 0.9.0 needed scikit-video and failed
without it. AVI files use XVID or MJPG instead of ``mp4v``, and an error is raised when
neither can be written; 0.9.0 wrote an empty file. A writer that failed once while a later
one worked is not tried again in the same run. The ``PreviewVideos`` report also:

* supports multistart experiments, with one video per anchor and direction;
* writes the videos of an experiment into a folder named after it;
* keeps two versions of a tracker (``tracker@v1`` and ``tracker@v2``) apart. In 0.9.0 the
  videos showed the regions of the first version for both, and with ``separate`` the video
  of the second replaced that of the first;
* uses the frame rate of the sequence (30 if unknown) instead of 10 frames per second;
* draws every stored repetition, not only the first;
* draws a title, a frame counter and, by default, a legend under the frame;
* draws the groundtruth of every object, and assigns the colours per video, groundtruth
  first.

**Other changes.**

* Reports work on Python 3.14 and later. 0.9.0 stops because there is no current event
  loop.
* A report element that applies to none of the selected experiments, for example
  ``SequenceOverlapPlots`` with only a multistart experiment, is left out. In 0.9.0 it
  stopped the report.
* The sequences of an experiment are transformed once per report. 0.9.0 transformed them
  twice for plots and overlap plots; with a transformer that changes the sequence each time,
  such as ``downsample``, the report stopped with an error.
* An analysis that gives only one limit of a plot axis gets that limit. 0.9.0 applied the
  limits only when both were given. The bundled analyses give both.
* Report aliases such as ``table`` and ``plots`` are registered as package entry points,
  like the other aliases. 0.9.0 registers only the other kinds.


Command line and installation
-----------------------------

* Python 3.10 or later is required (0.9.0: 3.7). The requirements are ``numpy>=1.21``,
  ``matplotlib>=3.6``, ``attributee>=0.1.8,!=0.1.10`` and ``typing_extensions>=4.4``.
* ``vot initialize`` without a stack, in a folder that already has a ``sequences``
  folder, initializes the workspace with those sequences and a custom ``stack.yaml`` to
  edit, as ``vot initialize custom`` does. In 0.9.0 it never found the folder and listed
  the stacks. The ``stack.yaml`` written for a custom stack has an empty set of
  experiments; in 0.9.0 it had an empty list, and the workspace could not be loaded until
  the file was edited.
* ``vot evaluate all`` evaluates every tracker in the registry. In 0.9.0 ``all`` was taken
  as a tracker name.
* ``--debug`` turns on the debug mode: errors are printed with their traceback, and reports
  run their analyses in the debug executor. ``--registry`` adds its folders to the tracker
  registry, after the registry of the workspace; relative paths are taken from the current
  folder and several are joined with the path separator (``:``, ``;`` on Windows). In 0.9.0 both options only set environment
  variables, after the toolkit had read them at import. So ``--debug`` only raised the log
  level, and ``--registry`` did nothing, not even with its default, the current folder,
  whose ``trackers.ini`` is now found.
* In the ``tests/segmentation`` stack the ``redetection`` experiment is unsupervised. In
  0.9.0 it was a multistart experiment, which stopped because the generated sequence has no
  anchors.


Python interface
----------------

Code written against the 0.9.0 modules needs these changes:

* The special codes are in :class:`vot.region.SpecialCode` (0 unknown, 1 initialization,
  2 failure, 3 crash). The constants ``Trajectory.UNKNOWN``, ``INITIALIZATION`` and
  ``FAILURE``, ``Experiment.UNKNOWN`` and ``INITIALIZATION``,
  ``SupervisedExperiment.FAILURE`` and ``Sequence.UNKNOWN`` and ``INVISIBLE`` are gone.
* ``Frame.channel()`` returns the channel, as its documentation said; 0.9.0 returned the
  image, which is ``Frame.image()``. ``Frame.objects()`` returns the ids of the objects;
  0.9.0 returned a dictionary of their regions.
* ``SequenceAggregator.aggregate`` no longer takes the tracker.
* :class:`vot.region.Region` declares ``is_empty``, ``__str__`` and ``draw`` as abstract
  methods.
* ``count_failures`` and ``locate_failures_inits`` are gone; use
  ``Trajectory.failures()``, ``crashes()`` and ``runs()``.
* The video writers are in ``vot.report.videowriter``.
* ``run_tracker_test``, the check behind ``vot test``, is in ``vot.tracker.testing``; it
  was in the test module ``vot.tracker.tests``.
* ``Registry.items()`` gives every key with its own class. In 0.9.0 the keys and the
  classes were paired in two different orders.
* The TrackingNet indexer is registered as ``trackingnet``; 0.9.0 spelt it
  ``tackingnet``.
* Two trackers are equal when their references are equal. In 0.9.0 the comparison mixed a
  reference with an identifier and was not symmetric.


Reported to the official toolkit
--------------------------------

* `#151 <https://github.com/votchallenge/toolkit/issues/151>`__, the EAO is truncated for
  trackers that fail often: fixed here, see `Measures`_.
* `#152 <https://github.com/votchallenge/toolkit/issues/152>`__, robustness is documented
  as failures per frame: the computation is the same in both toolkits, a length-weighted
  mean of failure counts, and is documented as such here.
* `#153 <https://github.com/votchallenge/toolkit/issues/153>`__, the grace period of the
  realtime runtime is documented in seconds but counts late updates, and a delay shorter
  than one frame interval is forgotten, so a tracker that needs at most two frame
  intervals per frame, such as one at 15 FPS on a 30 FPS sequence, gets every frame. Both
  are fixed in the official development branch (``d0b875c`` and ``af26758``, 1 and 7
  December 2026) and here, but not in 0.9.0. The delay a call leaves over is carried into
  the next call, so a tracker at ``f`` FPS gets ``min(1, f / fps)`` of the frames.
  ``grace`` is the number of calls after each initialization, the initialization
  included, that may take longer than the frame interval without frames being skipped;
  the default is 0.
* `#138 <https://github.com/votchallenge/toolkit/issues/138>`__, VOT2019 RGB-TIR sequences
  cannot be downloaded: handled by the second lookup described under `Reading data and
  results`_.


Additions
---------

These are off unless configured, see the :doc:`report tutorial <../tutorials/report>`:

* report elements ``failure_heatmap``, ``failure_rate_heatmap``, ``failure_plots`` and
  ``speed_plots``, a ``preview_videos`` alias and an interactive player for preview videos
  in HTML reports;
* analyses ``sequence_speed``, ``average_speed`` and ``failure_curves``, and crash counts;
* a ``sequences`` list of names or patterns per experiment, and
  ``vot evaluate --sequences``;
* an ``experiments`` filter for ``StackAnalysesTable``;
* ``late_objects`` in the ``realtime`` section of an experiment: a multi-object tracker is
  given an object that appears after the first frame, on the frame it appears in. A slow
  tracker gets that frame even when it would skip it, which is more lenient than real
  time, and the delay it has built up by then is added to the time of that frame;
* ``vot sequences`` for preparing sequences, and ``vot --version``. The commands that
  replace an output folder (``baseline``, ``speedup``, ``size-slices``) only replace a
  sequence, and never the folder of their source.

Failure rates by target size and motion (``failure_rate_heatmap``) are the closest this
fork has to the per-attribute results asked for in
`#62 <https://github.com/votchallenge/toolkit/issues/62>`__. They are computed from the
groundtruth rather than from attribute tags, and they are failure rates, not EAO.
