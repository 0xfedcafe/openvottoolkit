Toolkit Details
===============

.. toctree::
   :maxdepth: 1

   dataset
   protocols
   stack
   workspace
   differences
   limitations

Key concepts that are used throughout the toolkit are:

* **Dataset** - a collection of **sequences** used for evaluation. Datasets can be imported from
  :doc:`several formats <dataset>`.
* **Sequence** - a sequence of frames with the groundtruth annotations of one or more objects.
* **Tracker** - an algorithm that takes the frames of a sequence one by one and produces a
  **trajectory** for each object. A tracker is connected to the toolkit with one of the
  :doc:`protocols <protocols>`.
* **Experiment** - a way of running a tracker on a sequence, for example once from the first
  frame, or with a reset after every failure.
* **Analysis** - a set of **measures** computed by comparing the trajectories of a tracker
  with the groundtruth.
* **Stack** - a set of **experiments** and **analyses** run on a dataset, see :doc:`stack`.
* **Workspace** - a directory that holds the configuration, the dataset, the results of the
  trackers and the cached analyses, see :doc:`workspace`.
* **Report** - a document that presents the analyses of a stack, see :doc:`/tutorials/report`.
