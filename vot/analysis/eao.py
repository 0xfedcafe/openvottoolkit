"""Base class of the expected average overlap (EAO) scores."""

from typing import Sequence as TSequence, Any

import numpy as np
import numpy.typing as npt

from attributee import Integer

from vot.analysis import Analysis, Measure, Result, Sorting, TrackerSeparableAnalysis
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.tracker import Tracker
from vot.utilities.data import Grid


class EAOScoreBase(TrackerSeparableAnalysis):
    """Expected average overlap (EAO) of a tracker: the mean of its EAO curve between
    the run lengths ``low`` and ``high``, in frames.

    The supervised and the multistart experiments each compute the curve their own way.
    A subclass names its curve analysis with ``eaocurve = Include(...)``; the score then
    works with the same experiments as that curve."""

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

    def _mean(self, interval: list[float] | npt.NDArray[np.floating[Any]]) -> float:
        """The mean of the curve over the interval."""
        return float(np.mean(interval))

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the score of a tracker from its curve.

        :returns: The score, in a tuple."""
        curve = dependencies[0][0, 0][0]

        return self._mean(curve[self.low:self.high + 1]),
