Experiment stack
================

The experiment stack is a collection of experiments that are run on the dataset.
It is described by a YAML file that may be provided in the toolkit
installation or created by the user manually in the workspace.

Stack file structure
--------------------

* ``title`` (string, optional) - human-readable stack title, default ``"Stack"``. Used to
  identify the stack and as the default title of reports.
* ``dataset`` (string, optional) - dataset locator, usually the URL of a dataset
  description or archive. ``#`` and names separated by commas after the URL of a
  description select sequences, for example ``description.json#sunshade,surfing``. If the
  field is set, the toolkit downloads the sequences from it when a new workspace is
  created. If you create a workspace with the sequences already in place, the field is not
  needed.
* ``url`` (string, optional) - reference URL of the challenge or stack page. Only
  informative.
* ``deprecated`` (boolean, optional) - marks an outdated stack. Only informative.
* ``experiments`` (mapping, required) - mapping from experiment identifier to the
  experiment to be performed. The key is used as the experiment identifier in results
  and reports.

Experiments
-----------

Each experiment requires a ``type``:

* ``unsupervised`` - the tracker is initialized once and runs to the end of the sequence,
* ``supervised`` - the tracker is reinitialized after every failure (the reset-based
  experiment of the VOT short-term challenges up to 2019),
* ``multistart`` - the tracker is started from several anchor frames, forward and
  backward,
* ``referral`` - the tracker is initialized from a text prompt instead of a region.

Keys that every experiment accepts:

* ``analyses`` - the analyses computed on the experiment, each with a ``type`` and its
  own parameters. The analysis types are listed in ``data/aliases/analysis.json``,
* ``sequences`` - sequence names or glob patterns the experiment runs on (default: all),
* ``realtime`` - runs the tracker in real time, with ``fps`` (default 20, used when the
  sequence does not give its own), ``grace`` (the number of calls after an initialization
  that may be slower than a frame without frames being skipped, default 0) and
  ``late_objects`` (see :doc:`differences`),
* ``transformers`` - transformations applied to the sequences before the experiment,
  for example ``redetection`` in the long-term stacks,
* ``ignore_special`` - leave out special objects, whose names start with ``_``
  (default: true).

Keys of a type:

* ``unsupervised`` and ``supervised``: ``repetitions`` (default 1) and ``early_stop``
  (default: true, stop repeating once three runs are identical),
* ``unsupervised``: ``multiobject`` (default: false) and ``recover`` (default: true, keep
  the frames before a crash),
* ``supervised``: ``skip_initialize`` (frames skipped before a reinitialization,
  default 1), ``skip_tags`` (frames with these tags are skipped too),
  ``failure_overlap`` (a failure is an overlap at or below it, default 0), ``recover``
  (default: true, restart a crashed tracker) and ``recover_limit`` (consecutive crashes
  before the sequence is given up, 0 for no limit),
* ``multistart``: ``anchor`` (name of the value file with the anchors, default
  ``anchor``),
* ``referral``: ``prompt_name`` (default ``prompts``).

Minimal template
----------------

Use the following YAML template as a starting point:

.. code-block:: yaml

    experiments:
      base:
        type: unsupervised
        repetitions: 1

Extended template with analyses for experiments
-----------------------------------------------

If you need more than a minimal stack, start from this pattern and fill values
manually where indicated:

.. code-block:: yaml

    title: "Stack Example"
    dataset: https://example.net/data/dataset.zip
    experiments:
      base:
        type: unsupervised
        repetitions: 5
        analyses:
          - type: <manual-entry>
            name: <manual-entry>
            # ... more arguments

The stacks that come with the toolkit (``vot/stack``) are complete examples.
