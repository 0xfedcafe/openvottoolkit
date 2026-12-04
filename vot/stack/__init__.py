"""Stacks are collections of experiments that are grouped together for convenience.

Stacks are used to organize experiments and to run them in batch mode.
"""
import os
from typing import Any, Mapping, Iterator, cast

import yaml

from attributee import Attributee, CoerceContext, String, Boolean, Map, Object
from attributee.io import Serializable

from vot.experiment import Experiment, experiment_registry


def experiment_resolver(typename: str, context: CoerceContext, **kwargs: Any) -> Experiment:
    """Resolves experiment objects from stack definitions. This function is used by the
    stack module to resolve experiment objects from stack definitions. It is not
    intended to be used directly.

    :param typename: Name of the experiment class
    :type typename: str
    :param context: Context of the experiment
    :type context: Attributee
    :param kwargs: Additional arguments
    :type kwargs: dict

    :returns: Experiment object
    :rtype: Experiment"""

    from vot.utilities import import_class
    # Imported lazily: a module-level import would create a circular import
    # (vot.stack -> vot.workspace.storage -> vot.workspace -> vot.stack).
    from vot.workspace.storage import NullStorage

    # Experiments are entries of the stack's ``experiments`` map, so the key is always set.
    identifier = cast(str, context.key)

    workspace = getattr(context.parent, "workspace", None)
    storage = workspace.storage if workspace is not None else NullStorage()

    if typename in experiment_registry:
        experiment = experiment_registry.get(typename, _identifier=identifier, _storage=storage, **kwargs)
        assert isinstance(experiment, Experiment)
        return experiment
    else:
        experiment_class = import_class(typename)
        assert issubclass(experiment_class, Experiment)
        return experiment_class(_identifier=identifier, _storage=storage, **kwargs)

class Stack(Attributee, Serializable):
    """Stack class represents a collection of experiments.

    Stacks are used to organize experiments and to run them in batch mode.
    """

    title = String(default="Stack")
    dataset: str | None = String(default=None)
    url = String(default="")
    deprecated = Boolean(default=False)
    experiments = Map(Object(experiment_resolver))

    #: Name the stack was resolved from; assigned by the workspace loader, absent otherwise.
    _name: str | None

    @property
    def name(self) -> str | None:
        """Returns the name of the stack."""
        return getattr(self, "_name", None)

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    def __iter__(self) -> Iterator[Experiment]:
        """Iterates over experiments in the stack."""
        return iter(self.experiments.values()) # type: ignore

    def __len__(self) -> int:
        """Returns the number of experiments in the stack."""
        return len(self.experiments) # type: ignore

    def __getitem__(self, identifier: str) -> Experiment:
        """Returns the experiment with the given identifier.

        :param identifier: Identifier of the experiment
        :type identifier: str

        :returns: Experiment object
        :rtype: Experiment"""
        return self.experiments[identifier]


def resolve_stack(name: str, *directories: str) -> str | None:
    """Searches for a stack file in the given directories, then among the integrated
    stacks, and returns its path. An absolute path is returned if the file exists.

    :param name: Name of the stack or absolute path to the stack file
    :type name: str
    :param directories: Directories that will be used
    :type directories: list[str]

    :returns: Absolute path to stack file
    :rtype: str"""
    if os.path.isabs(name):
        return name if os.path.isfile(name) else None
    for directory in directories:
        full = os.path.join(directory, name)
        if os.path.isfile(full):
            return full
    full = os.path.join(os.path.dirname(__file__), name + ".yaml")
    if os.path.isfile(full):
        return full
    return None

def list_integrated_stacks() -> Mapping[str, str]:
    """List stacks that come with the toolkit.

    :returns: A mapping of stack ids and stack title pairs
    :rtype: Map[str, str]"""

    from pathlib import Path

    stacks: dict[str, str] = {}
    root = Path(os.path.join(os.path.dirname(__file__)))

    for stack_path in root.rglob("*.yaml"):
        with open(stack_path, 'r') as fp:
            stack_metadata = yaml.load(fp, Loader=yaml.BaseLoader)
        if stack_metadata is None:
            continue
        key = str(stack_path.relative_to(root).with_name(os.path.splitext(stack_path.name)[0]))
        stacks[key] = stack_metadata.get("title", "")

    return stacks
