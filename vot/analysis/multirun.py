"""Base class for analyses of multi-run experiments."""

from collections.abc import Iterator

from vot.analysis import MissingResultsException, SeparableAnalysis
from vot.dataset import Sequence
from vot.experiment.multirun import MultiRunExperiment
from vot.tracker import Tracker
from vot.tracker.results import Trajectory


class MultiRunAnalysis(SeparableAnalysis):
    """Base class for analyses that read the runs of a multi-run experiment for one
    tracker and one sequence."""

    experiment_type = MultiRunExperiment

    @staticmethod
    def _object_trajectories(experiment: MultiRunExperiment, tracker: Tracker,
                             sequence: Sequence) -> Iterator[tuple[str, list[Trajectory]]]:
        """The trajectories of a tracker for every object of a sequence, one per repetition.

        :raises MissingResultsException: If an object has no trajectories.

        :returns: Pairs of an object and its trajectories."""
        for obj in sequence.objects():
            trajectories = experiment.gather(tracker, sequence, objects=[obj])
            if len(trajectories) == 0:
                raise MissingResultsException("No results for object {} of sequence {}".format(obj, sequence.name))

            yield obj, trajectories
