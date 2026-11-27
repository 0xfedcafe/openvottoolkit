"""What the expected average overlap analyses of different experiments share."""

from typing import Sequence as TSequence, Any

import numpy as np

from attributee import Integer

from vot.analysis import Analysis, Measure, Result, Sorting, TrackerSeparableAnalysis
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.tracker import Tracker
from vot.utilities.data import Grid


class EAOScoreBase(TrackerSeparableAnalysis):
    """Expected average overlap score of a tracker: the mean of its EAO curve over the
    interval from ``low`` to ``high``. A subclass includes the analysis of the curve as
    ``eaocurve`` and accepts the experiments which that analysis accepts."""

    low = Integer()
    high = Integer()

    eaocurve: Any

    @property
    def _title_default(self) -> str:
        """Title of the analysis."""
        return "EAO analysis"

    def describe(self) -> tuple[Result | None, ...]:
        """Return the description of the analysis."""
        return Measure("Expected average overlap", "EAO", minimal=0, maximal=1, direction=Sorting.DESCENDING),

    def compatible(self, experiment: Experiment) -> bool:
        """Checks if the analysis of the curve is compatible with the experiment."""
        return self.eaocurve.compatible(experiment)

    def dependencies(self) -> TSequence[Analysis]:
        """Return the dependencies of the analysis."""
        return (self.eaocurve,)

    def _mean(self, interval: Any) -> float:
        """The mean of the curve over the interval."""
        return float(np.mean(interval))

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the score of a tracker from its curve.

        :returns: The score, in a tuple."""
        curve = dependencies[0][0, 0][0]

        return self._mean(curve[self.low:self.high + 1]),
