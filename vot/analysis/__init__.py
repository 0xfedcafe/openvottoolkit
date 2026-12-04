"""This module contains classes and functions for analysis of tracker performance.

The analysis is performed on the results of an experiment.
"""

import dataclasses
from dataclasses import dataclass
from enum import Enum, Flag, auto
from typing import Generic, Iterable, Sequence as TSequence, Any, cast
from typing_extensions import TypeVar
from abc import ABC, abstractmethod

from attributee import Attributee, String

from vot import ToolkitException, __version__, get_logger
from vot.tracker import Tracker
from vot.dataset import Sequence
from vot.experiment import Experiment
from vot.region import is_special as is_special
from vot.utilities import class_fullname, arg_hash, Registry
from vot.utilities.data import Grid

_T = TypeVar("_T")


def filter_by_mask(items: Iterable[_T] | None, mask: list[bool] | None) -> list[_T] | None:
    """Apply a per-frame boolean mask to a sequence.

    Returns a materialized list. If ``items`` is ``None`` the result is ``None``;
    if ``mask`` is ``None`` the input is materialized but not filtered. Used by
    analyses that subset frames via a ``filter_tag``.
    """
    if items is None:
        return None
    if mask is None:
        return list(items)
    return [item for item, keep in zip(items, mask) if keep]

class Counts:
    """Base class for a dataclass whose fields are all counts (numbers or arrays).

    Two instances add up field by field, and an instance is divided by a number the
    same way."""

    def __add__(self, other: Any) -> Any:
        return type(self)(*(mine + theirs for mine, theirs in zip(self.as_tuple(), other.as_tuple())))

    def __truediv__(self, divisor: float) -> Any:
        return type(self)(*(count / divisor for count in self.as_tuple()))

    def as_tuple(self) -> tuple[Any, ...]:
        """The counts, in the order of the fields."""
        return tuple(getattr(self, counted.name) for counted in dataclasses.fields(cast(Any, self)))

    @classmethod
    def mean(cls, counts: TSequence[Any]) -> Any:
        """The mean of several instances, field by field. Needs at least one instance
        and a class whose fields all have defaults."""
        return sum(counts, cls()) / len(counts)

class MissingResultsException(ToolkitException):
    """Exception class that denotes missing results during analysis."""
    def __init__(self, *args: object) -> None:
        """Constructor."""
        if not args:
            args = ("Missing results",)
        super().__init__(*args)

def require_results(selection: Iterable[tuple[Experiment, TSequence[Sequence]]], trackers: TSequence[Tracker]) -> None:
    """Checks that every tracker has results for every sequence before anything is analysed.

    Otherwise the failure surfaces only when the task is reached, after everything else
    was computed. Only pairs with no result files at all count as missing; experiments
    without a compatible analysis are not checked.

    :param selection: The experiments to analyse, each with its (transformed) sequences.
    :param trackers: The trackers to analyse.

    :raises MissingResultsException: If results are missing, listing them by experiment
        and tracker."""
    lines: list[str] = []
    pairs = 0
    for experiment, sequences in selection:
        if not experiment.compatible_analyses():
            continue
        for tracker in trackers:
            missing = [sequence.name for sequence in sequences if not experiment.scan(tracker, sequence)[1]]
            if not missing:
                continue
            pairs += len(missing)
            shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
            lines.append("  {} / {}: {} of {} sequences ({})".format(
                experiment.identifier, tracker.identifier, len(missing), len(sequences), shown))
    if lines:
        raise MissingResultsException(
            "Results are missing for {} tracker/sequence pairs, so nothing was computed:\n{}\n"
            "Evaluate them first, or restrict the analysis to the experiments, sequences and "
            "trackers that have results.".format(pairs, "\n".join(lines)))

def with_sequences(selection: Iterable[tuple[Experiment, list[Sequence]]]) -> list[tuple[Experiment, list[Sequence]]]:
    """Leaves out the experiments that have no sequences, so nothing to analyse.

    :param selection: The experiments to analyse, each with its (transformed) sequences.

    :raises ToolkitException: If no experiment has a sequence.
    :returns: The experiments that have sequences, each with its sequences."""
    selection = list(selection)
    kept = [(experiment, sequences) for experiment, sequences in selection if len(sequences) > 0]

    for experiment, sequences in selection:
        if len(sequences) == 0:
            get_logger().warning("Experiment %s has no sequences in the selection and is left out", experiment.identifier)

    if selection and not kept:
        raise ToolkitException("No sequences selected: no experiment has a sequence to analyse")

    return kept

class Sorting(Enum):
    """Sorting direction enumeration class."""
    UNSORTABLE = auto()
    DESCENDING = auto()
    ASCENDING = auto()

class Axes(Flag):
    """The axes of an analysis grid along which the results differ: a row per tracker,
    a column per sequence, both or neither."""
    NONE = 0
    TRACKERS = auto()
    SEQUENCES = auto()
    BOTH = TRACKERS | SEQUENCES

class Result(ABC):
    """Abstract result object base.

    This is the base class for all result descriptions.
    """

    def __init__(self, name: str, abbreviation: str | None = None, description: str | None = None) -> None:
        """Constructor.

        :param name: Name of the result, used in reports.
        :type name: str
        :param abbreviation: Shorter text representation; falls back to ``name`` if None.
        :type abbreviation: str | None, optional
        :param description: Optional longer description; empty if None.
        :type description: str | None, optional
        """
        self._name: str = name
        self._abbreviation: str = abbreviation if abbreviation is not None else name
        self._description: str = description if description is not None else ""

    @property
    def name(self) -> str:
        """Name of the result, used in reports."""
        return self._name

    @property
    def abbreviation(self) -> str:
        """Abbreviation; the name is used if none is given.

        Can be used to define a shorter text representation.
        """
        return self._abbreviation

    @property
    def description(self) -> str:
        """Description of the result, used in reports."""
        return self._description

class Label(Result):
    """Label describes a single categorical output of an analysis.

    Can have a set of possible values.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Constructor."""
        super().__init__(*args, **kwargs)

class Measure(Result):
    """Measure describes a single value numerical output of an analysis.

    Can have minimum and maximum value as well as direction of sorting.
    """

    def __init__(self, name: str, abbreviation: str | None = None, minimal: float | None = None, \
        maximal: float | None = None, direction: Sorting | None = Sorting.UNSORTABLE) -> None:
        """Constructor for Measure class.

            name {str} -- Name of the measure, used in reports

            abbreviation {str | None} -- Abbreviation, if empty, then name is used.
            Can be used to define a shorter text representation. (default: {None})
            minimal {float | None} -- Minimal value of the measure. If None, then the measure is not bounded from below. (default: {None})
            maximal {float | None} -- Maximal value of the measure. If None, then the measure is not bounded from above. (default: {None})
            direction {Sorting | None} -- Direction of sorting. If Sorting.UNSORTABLE or None, then the measure is not sortable. (default: {Sorting.UNSORTABLE})
        """

        super().__init__(name, abbreviation)
        self._minimal: float | None = minimal
        self._maximal: float | None = maximal
        self._direction: Sorting = direction if direction is not None else Sorting.UNSORTABLE

    @property
    def minimal(self) -> float | None:
        """Minimal value of the measure.

        If None, then the measure is not bounded from below.
        """
        return self._minimal

    @property
    def maximal(self) -> float | None:
        """Maximal value of the measure.

        If None, then the measure is not bounded from above.
        """
        return self._maximal

    @property
    def direction(self) -> Sorting:
        """Direction of sorting.

        If Sorting.UNSORTABLE, then the measure is not sortable.
        """
        return self._direction

class Drawable(Result):
    """Base class for results that can be visualized in plots."""

    def __init__(self, name: str, abbreviation: str | None = None, trait: str | None = None) -> None:
        """Constructor.

        :param name: Name of the result, used in reports.
        :type name: str
        :param abbreviation: Shorter text representation; falls back to ``name`` if None.
        :type abbreviation: str | None, optional
        :param trait: Trait of the data, used for specification. Defaults to None.
        :type trait: str | None, optional
        """
        super().__init__(name, abbreviation)
        self._trait: str | None = trait

    @property
    def trait(self) -> str | None:
        """Trait of the data, used for specification."""
        return self._trait

class Multidimensional(Drawable):
    """Base class for multidimensional results.

    This class is used to describe results that can be visualized in a scatter plot.
    """

    def __init__(self, name: str, dimensions: int, abbreviation: str | None = None,
        minimal: TSequence[float] | None = None,
        maximal: TSequence[float] | None = None,
        labels: TSequence[str] | None = None,
        trait: str | None = None) -> None:
        """Constructor for Multidimensional class.

            name {str} -- Name of the measure, used in reports
            dimensions {int} -- Number of dimensions of the result

            abbreviation {str | None} -- Abbreviation, if empty, then name is used.
            Can be used to define a shorter text representation. (default: {None})
            minimal {Sequence[float] | None} -- Minimal value per dimension. If None, no lower bound. (default: {None})
            maximal {Sequence[float] | None} -- Maximal value per dimension. If None, no upper bound. (default: {None})
            labels {Sequence[str] | None} -- Labels for each dimension. (default: {None})
            trait {str | None} -- Trait of the data, used for specification . Defaults to None.
        """

        assert dimensions > 1
        super().__init__(name, abbreviation, trait)
        self._dimensions: int = dimensions
        self._minimal: TSequence[float] | None = minimal
        self._maximal: TSequence[float] | None = maximal
        self._labels: TSequence[str] | None = labels

    @property
    def dimensions(self) -> int:
        """Number of dimensions of the result."""
        return self._dimensions

    def minimal(self, i: int) -> float | None:
        """Minimal value of the i-th dimension.

        If None, then the measure is not bounded from below.
        """
        if self._minimal is None:
            return None
        return self._minimal[i]

    def maximal(self, i: int) -> float | None:
        """Maximal value of the i-th dimension.

        If None, then the measure is not bounded from above.
        """
        if self._maximal is None:
            return None
        return self._maximal[i]

    def label(self, i: int) -> str | None:
        """Label for the i-th dimension."""
        if self._labels is None:
            return None
        return self._labels[i]

class Point(Multidimensional):
    """Point is a two or more dimensional numerical output that can be visualized in a
    scatter plot."""

class Plot(Drawable):
    """Plot describes a result in form of a list of values with optional minimum and
    maximum with respect to some unit.

    The results of the same analysis for different trackers should have the same number
    of measurements (independent variable).
    """

    def __init__(self, name: str, abbreviation: str | None = None, wrt: str = "frames", minimal: float | None = None, \
        maximal: float | None = None, trait: str | None = None) -> None:
        """Constructor for Plot class.

            name {str} -- Name of the measure, used in reports

            abbreviation {str | None} -- Abbreviation, if empty, then name is used.
            Can be used to define a shorter text representation. (default: {None})
            wrt {str} -- Unit of the independent variable. (default: {"frames"})
            minimal {float | None} -- Minimal value of the measure. If None, then the measure is not bounded from below. (default: {None})
            maximal {float | None} -- Maximal value of the measure. If None, then the measure is not bounded from above. (default: {None})
            trait {str | None} -- Trait of the data, used for specification . Defaults to None.
        """
        super().__init__(name, abbreviation, trait)
        self._wrt: str = wrt
        self._minimal: float | None = minimal
        self._maximal: float | None = maximal

    @property
    def minimal(self) -> float | None:
        """Minimal value of the measure.

        If None, then the measure is not bounded from below.
        """
        return self._minimal

    @property
    def maximal(self) -> float | None:
        """Maximal value of the measure.

        If None, then the measure is not bounded from above.
        """
        return self._maximal

    @property
    def wrt(self) -> str:
        """Unit of the independent variable."""
        return self._wrt

class Curve(Multidimensional):
    """Curve is a list of 2+ dimensional results.

    The number of elements in a list can vary between samples.
    """

class Analysis(Attributee):
    """Base class for all analysis classes.

    Analysis is a class that describes computation of one or more performance metrics for
    a given experiment.
    """

    name = String(default=None, description="Name of the analysis")

    #: The type of experiment the analysis works on, or several of them.
    experiment_type: type[Experiment] | tuple[type[Experiment], ...] | None = None

    def __init__(self, **kwargs: Any) -> None:
        """Constructor for Analysis class."""
        super().__init__(**kwargs)
        self._identifier_cache: str | None = None

    def compatible(self, experiment: Experiment) -> bool:
        """Checks if the analysis is compatible with the experiment: by default, if the
        experiment is of ``experiment_type``."""
        if self.experiment_type is None:
            raise NotImplementedError()

        return isinstance(experiment, self.experiment_type)

    @property
    def title(self) -> str:
        """Returns the title of the analysis.

        If name is not set, then the default title is returned.
        """

        if self.name is None:
            return self._title_default
        return self.name

    @property
    def _title_default(self) -> str:
        """Returns the default title of the analysis.

        This is used when name is not set.
        """
        raise NotImplementedError()

    def dependencies(self) -> TSequence["Analysis"]:
        """Returns the dependencies of the analysis.

        This is used to determine the order of execution of the analysis.
        May be a list or a tuple.
        """
        return ()

    @property
    def identifier(self) -> str:
        """Returns a unique identifier of the analysis.

        This is used to determine if the analysis has been already computed. Includes the
        toolkit version, so results cached by an older release are not reused.
        """

        if self._identifier_cache is not None:
            return self._identifier_cache

        params = self.dump()
        del params["name"]

        confighash = arg_hash(__version__, **params)

        identifier = class_fullname(self) + "@" + confighash
        self._identifier_cache = identifier
        return identifier

    def describe(self) -> tuple[Result | None, ...]:
        """Returns a tuple of descriptions of results of the analysis."""
        raise NotImplementedError()

    def compute(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence], dependencies: list[Grid]) -> Grid:
        """Computes the analysis for the given experiment, trackers and sequences. The
        dependencies are the results of the dependent analyses. The result is a grid
        with the results of the analysis. The grid is indexed by trackers and sequences.
        The axes are described by the axes property.

        :param experiment: Experiment to compute the analysis for.
        :type experiment: Experiment
        :param trackers: List of trackers to compute the analysis for.
        :type trackers: list[Tracker]
        :param sequences: List of sequences to compute the analysis for.
        :type sequences: list[Sequence]
        :param dependencies: List of dependencies of the analysis.
        :type dependencies: list[Grid]

        :returns: Grid with the results of the analysis.
        :rtype: Grid
        """
        raise NotImplementedError()

    @property
    def axes(self) -> Axes:
        """Returns axes semantic description for the result grid."""
        raise NotImplementedError()

    @property
    def independent(self) -> Axes:
        """The axes along which every result stands alone.

        ``TRACKERS`` means that the result for a tracker does not change when other
        trackers are computed with it; ``SEQUENCES`` means the same for sequences. The
        default is ``NONE``: a result may depend on all trackers and sequences."""
        return Axes.NONE

    @property
    def cached(self) -> bool:
        """Returns whether the analysis should be cached."""
        return True

    def commit(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence]) -> "AnalysisFuture":
        """Commits the analysis for execution on default processor."""
        return AnalysisProcessor.commit_default(self, experiment, trackers, sequences)

    def run(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence]) -> Grid:
        """Runs the analysis on default processor."""
        return AnalysisProcessor.run_default(self, experiment, trackers, sequences)

_T_Tracker = TypeVar("_T_Tracker", default=Tracker)
_T_Sequence = TypeVar("_T_Sequence", default=Sequence)
_T_Item = TypeVar("_T_Item")


@dataclass(frozen=True)
class SeparablePart:
    """A part of a separable analysis that is computed on its own."""

    trackers: list[Tracker]
    sequences: list[Sequence]

    tid: int | None
    """Row of the part in the result grid; ``None`` if the part covers all trackers."""

    sid: int | None
    """Column of the part in the result grid; ``None`` if the part covers all sequences."""

    @property
    def cell(self) -> tuple[int, int]:
        """Where the result of the part goes in the grid of the whole analysis."""
        return (self.tid or 0, self.sid or 0)


def _slices(items: list[_T_Item], separated: bool) -> list[tuple[list[_T_Item], int | None]]:
    """Splits the items of one axis. If the axis is separated, every item is a slice of
    its own, with its position. Otherwise all items are one slice, without a position."""
    if separated:
        return [([item], position) for position, item in enumerate(items)]

    return [(items, None)]


class SeparableAnalysis(Analysis, Generic[_T_Tracker, _T_Sequence]):
    """Analysis that is separable with respect to trackers and/or sequences, each part
    can be processed in parallel as a separate job.

    Parameterised by the per-part tracker and sequence types (a single item or a list,
    depending on ``axes``); see :class:`TrackerSeparableAnalysis` and
    :class:`SequenceSeparableAnalysis`.
    """

    @abstractmethod
    def subcompute(self, experiment: Experiment, tracker: _T_Tracker, sequence: _T_Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single part.

        :param experiment: Experiment from which to take results.
        :param tracker: Either one ``Tracker`` or a ``list[Tracker]`` depending on the bound type parameter.
        :param sequence: Either one ``Sequence`` or a ``list[Sequence]`` depending on the bound type parameter.
        :param dependencies: Dependency grids, already sliced by :meth:`select` to the scope of this part.

        :returns: Tuple of results of the analysis."""
        raise NotImplementedError()

    @property
    def independent(self) -> Axes:
        """The axes the analysis is separated along, without those along which one of
        its dependencies is not independent."""
        independent = self.axes
        for dependency in self.dependencies():
            independent &= dependency.independent
        return independent

    def separate(self, trackers: list[Tracker], sequences: list[Sequence]) -> list[SeparablePart]:
        """Separates the analysis into parts that can be processed separately.

        :param trackers: List of trackers to compute the analysis for.
        :type trackers: list[Tracker]
        :param sequences: List of sequences to compute the analysis for.
        :type sequences: list[Sequence]

        :returns: List of parts of the analysis, row by row of the result grid.
        :rtype: list[SeparablePart]
        """
        axes = self.axes
        if axes == Axes.NONE:
            raise ValueError(f"Cannot separate analysis with axes={axes!r}")

        return [SeparablePart(part_trackers, part_sequences, tid, sid)
                for part_trackers, tid in _slices(trackers, Axes.TRACKERS in axes)
                for part_sequences, sid in _slices(sequences, Axes.SEQUENCES in axes)]

    def join(self, trackers: list[Tracker], sequences: list[Sequence], results: list[Grid]) -> Grid:
        """Joins the results of the parts into a single grid, indexed by trackers and
        sequences.

        :param trackers: List of trackers to compute the analysis for.
        :type trackers: list[Tracker]
        :param sequences: List of sequences to compute the analysis for.
        :type sequences: list[Sequence]
        :param results: Result grids of the parts, in the order of :meth:`separate`.
        :type results: list[Grid]

        :returns: Grid with the results of the analysis.
        :rtype: Grid"""
        parts = self.separate(trackers, sequences)

        rows = len(trackers) if Axes.TRACKERS in self.axes else 1
        columns = len(sequences) if Axes.SEQUENCES in self.axes else 1
        joined = Grid(rows, columns)

        for part, result in zip(parts, results, strict=True):
            joined[part.cell] = result[0, 0]

        return joined

    @staticmethod
    def select(meta: Analysis, data: Grid, tracker: int | None, sequence: int | None) -> Grid:
        """Selects the results of a dependency that a part needs.

        If the dependency has a row per tracker and the part has a single tracker, only
        that row is selected, otherwise all rows. The same holds for sequences and
        columns.

        :param meta: Description of the dependency analysis
        :type meta: Analysis
        :param data: Returned data of the dependency
        :type data: Grid
        :param tracker: Index of the tracker of the part, or None if it covers all
        :type tracker: int | None
        :param sequence: Index of the sequence of the part, or None if it covers all
        :type sequence: int | None

        :returns: Subsection of the result, still in Grid format.
        :rtype: Grid"""
        row = tracker if Axes.TRACKERS in meta.axes else None
        column = sequence if Axes.SEQUENCES in meta.axes else None

        if row is not None and column is not None:
            return data.cell(row, column)
        if row is not None:
            return data.row(row)
        if column is not None:
            return data.column(column)
        return data

    def select_all(self, part: SeparablePart, dependencies: list[Grid]) -> list[Grid]:
        """Applies :meth:`select` to every dependency of a part."""
        return [SeparableAnalysis.select(meta, data, part.tid, part.sid)
                for meta, data in zip(self.dependencies(), dependencies)]

    def compute_part(self, experiment: Experiment, part: SeparablePart, dependencies: list[Grid]) -> Grid:
        """Computes one part by calling :meth:`subcompute`.

        A part with a single tracker passes that tracker, otherwise the list of all
        trackers. The same holds for sequences.

        :param experiment: Experiment from which to take results
        :param part: The part to compute, one of :meth:`separate`.
        :param dependencies: Results of the dependencies, as selected by :meth:`select_all`.

        :returns: The result of the part in a single cell."""
        tracker = part.trackers[0] if part.tid is not None else part.trackers
        sequence = part.sequences[0] if part.sid is not None else part.sequences

        # The casts only tell the type checker which shape ``axes`` selects.
        result = self.subcompute(experiment, cast(_T_Tracker, tracker), cast(_T_Sequence, sequence), dependencies)
        return Grid.scalar(result)

    def compute(self, experiment: Experiment, trackers: list[Tracker], sequences: list[Sequence], dependencies: list[Grid]) -> Grid:
        """The blocking non-parallel version of computation that can be called directly.
        Splits the job in parts and runs them sequentially. For parallel execution use
        the analysis processor.

        :param experiment: Experiment from which to take results
        :type experiment: Experiment
        :param trackers: Trackers to run analysis on
        :type trackers: list[Tracker]
        :param sequences: Sequences to run analysis on
        :type sequences: list[Sequence]
        :param dependencies: Results of the dependencies for the given trackers and sequences.
        :type dependencies: list[Grid]

        :returns: Results in a data grid object
        :rtype: Grid"""
        results = [self.compute_part(experiment, part, self.select_all(part, dependencies))
                   for part in self.separate(trackers, sequences)]

        return self.join(trackers, sequences, results)

    @property
    def axes(self) -> Axes:
        """Returns the axes of the analysis.

        This is used to determine how the analysis is split into parts.
        """
        return Axes.BOTH

class TrackerSeparableAnalysis(SeparableAnalysis[Tracker, list[Sequence]]):
    """Per-tracker analysis: each part receives one tracker and the full
    sequence list (``axes = TRACKERS``)."""

    @abstractmethod
    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for a single tracker over all sequences."""
        raise NotImplementedError()

    @property
    def axes(self) -> Axes:
        """The analysis is separable in trackers."""
        return Axes.TRACKERS

class SequenceSeparableAnalysis(SeparableAnalysis[list[Tracker], Sequence]):
    """Per-sequence analysis: each part receives the full tracker list and one
    sequence (``axes = SEQUENCES``)."""

    @abstractmethod
    def subcompute(self, experiment: Experiment, tracker: list[Tracker], sequence: Sequence, dependencies: list[Grid]) -> tuple[Any, ...]:
        """Compute the analysis for all trackers over a single sequence."""
        raise NotImplementedError()

    @property
    def axes(self) -> Axes:
        """The analysis is separable in sequences."""
        return Axes.SEQUENCES

class SequenceAggregator(TrackerSeparableAnalysis):
    """Base class for sequence aggregators.

    A sequence aggregator turns the per-sequence results of one analysis into a single
    result per tracker. A subclass names that analysis with ``analysis = Include(...)``
    and implements :meth:`aggregate`.

    By default the aggregator works with the same experiments as its analysis and has
    the same title and description. A subclass can override any of these.
    """

    analysis: Any

    def __init__(self, **kwargs: Any) -> None:
        """Base constructor.

        :raises ValueError: If there is not exactly one dependency, or if it does not
            give a result for every tracker and sequence."""
        super().__init__(**kwargs)

        dependencies = self.dependencies()
        if len(dependencies) != 1 or dependencies[0].axes != Axes.BOTH:
            raise ValueError("{} aggregates one analysis with a result per tracker and sequence".format(
                type(self).__name__))

    def dependencies(self) -> TSequence[Analysis]:
        """The aggregated analysis."""
        return (self.analysis,)

    def compatible(self, experiment: Experiment) -> bool:
        """Checks if the aggregated analysis is compatible with the experiment."""
        return self.dependencies()[0].compatible(experiment)

    @property
    def _title_default(self) -> str:
        """The default title of the aggregated analysis."""
        return self.dependencies()[0]._title_default

    def describe(self) -> tuple[Result | None, ...]:
        """The description of the aggregated analysis."""
        return self.dependencies()[0].describe()

    @abstractmethod
    def aggregate(self, sequences: list[Sequence], results: Grid) -> tuple[Any, ...]:
        """Aggregate the results of the analysis over sequences for a single tracker.

        :param sequences: List of sequences to aggregate the results for.
        :type sequences: list[Sequence]
        :param results: Results of the analysis for the tracker, one per sequence.
        :type results: Grid
        """
        raise NotImplementedError()

    @staticmethod
    def _sum_column(results: Grid, column: int) -> float:
        """Sum the ``column``-th element of every per-sequence result tuple."""
        return sum(a[column] for a in results)

    @staticmethod
    def _mean_column(sequences: list[Sequence], results: Grid, column: int, weighted: bool) -> float:
        """Mean over the sequences of the ``column``-th element of their result tuples.

        Sequences without a result are skipped. With ``weighted`` a sequence counts in
        proportion to its number of frames. Returns 0 if no sequence has a result."""
        total: float = 0.0
        weights: int = 0

        for sequence, result in zip(sequences, results):
            if result is None:
                continue

            weight = len(sequence) if weighted else 1
            total += result[column] * weight
            weights += weight

        return total / weights if weights > 0 else 0.0

    def subcompute(self, experiment: Experiment, tracker: Tracker, sequence: list[Sequence], dependencies: list[Grid]) -> tuple[Any, ...]:
        """Aggregates the per-sequence results of one tracker."""
        return self.aggregate(sequence, dependencies[0])

analysis_registry = Registry("analysis")

from .processor import AnalysisProcessor, AnalysisFuture
from .processor import process_stack_analyses as process_stack_analyses, AnalysisError as AnalysisError

