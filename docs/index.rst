Welcome to the OpenVOT documentation
====================================

OpenVOT is a fork of the official evaluation toolkit for the `Visual Object Tracking (VOT)
challenge <https://votchallenge.net/>`_. It runs the VOT experiments and analyses, and adds
interactive HTML reports, speed and failure analyses, and tools that turn your own videos
and annotations into sequences. It is written in Python 3.10+.

OpenVOT is not the official toolkit and is not endorsed by the VOT initiative. Its results
are not always identical to those of the official toolkit: :doc:`details/differences` lists
every known difference, and :doc:`details/limitations` the known problems.

Contributions and development
-----------------------------

The official VOT toolkit is developed by the VOT Committee, primarily by `Luka Čehovin Zajc
<https://vicos.si/people/luka_cehovin_zajc/>`_, and the tracking community as an open-source
project (GPLv3 license). This fork is developed independently. Issues and pull requests for
the fork go to `its own repository <https://github.com/0xfedcafe/openvottoolkit>`_, those for
the official toolkit to `votchallenge/toolkit <https://github.com/votchallenge/toolkit>`_.

Index
-----

.. toctree::
   :maxdepth: 2

   cli
   details/index
   tutorials/index
   api/index
