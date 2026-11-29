"""Stub for ``pylatex.base_classes``."""

from collections import UserList
from collections.abc import Iterable
from contextlib import AbstractContextManager
from typing import Any, TypeVar

from _typeshed import SupportsWrite

from .utils import NoEscape

_Child = TypeVar("_Child", bound="Container")

#: Arguments or options of a command: one value, several of them, or a mapping.
_Parameters = Any


class LatexObject:
    @property
    def escape(self) -> bool: ...
    @escape.setter
    def escape(self, value: bool) -> None: ...
    @property
    def latex_name(self) -> str: ...
    @latex_name.setter
    def latex_name(self, value: str) -> None: ...
    def dumps(self) -> str: ...
    def dump(self, file_w: SupportsWrite[str]) -> None: ...
    def generate_tex(self, filepath: str) -> None: ...
    def dumps_packages(self) -> str: ...
    def dumps_as_content(self) -> str: ...


class Container(LatexObject, UserList[Any]):
    content_separator: str

    def __init__(self, *, data: Any = ...) -> None: ...
    def dumps_content(self, **kwargs: Any) -> NoEscape: ...
    # Appends go to the child inside the block; the child is added when it ends.
    def create(self, child: _Child) -> AbstractContextManager[_Child]: ...


class Environment(Container):
    omit_if_empty: bool

    def __init__(
        self,
        *,
        options: _Parameters = ...,
        arguments: _Parameters = ...,
        start_arguments: _Parameters = ...,
        **kwargs: Any,
    ) -> None: ...


class Float(Environment):
    def __init__(self, *, position: str | None = ..., **kwargs: Any) -> None: ...
    def add_caption(self, caption: str) -> None: ...


class CommandBase(LatexObject):
    def __init__(
        self,
        arguments: _Parameters = ...,
        options: _Parameters = ...,
        *,
        extra_arguments: _Parameters = ...,
    ) -> None: ...


class Command(CommandBase):
    def __init__(
        self,
        command: str | None = ...,
        arguments: _Parameters = ...,
        options: _Parameters = ...,
        *,
        extra_arguments: _Parameters = ...,
        packages: Iterable[Any] | None = ...,
    ) -> None: ...


class UnsafeCommand(Command): ...
