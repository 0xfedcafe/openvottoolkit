"""Stub for ``pylatex``, which ships no type information.

Covers the classes the LaTeX report uses, with the signatures of pylatex 1.4;
the rest of the package is left out.
"""

from collections.abc import Callable
from typing import Any

from .base_classes import Command as Command
from .base_classes import Container, Environment, Float
from .base_classes import UnsafeCommand as UnsafeCommand
from .package import Package as Package


class Document(Environment):
    documentclass: Command
    preamble: list[Any]
    variables: list[Any]

    def __init__(
        self,
        default_filepath: str = ...,
        *,
        documentclass: str | Command = ...,
        document_options: Any = ...,
        fontenc: str | None = ...,
        inputenc: str | None = ...,
        font_size: str = ...,
        lmodern: bool = ...,
        textcomp: bool = ...,
        microtype: bool | None = ...,
        page_numbers: bool = ...,
        indent: bool | None = ...,
        geometry_options: Any = ...,
        data: Any = ...,
    ) -> None: ...


class Section(Container):
    marker_prefix: str
    numbering: bool

    def __init__(self, title: str, numbering: bool | None = ..., *, label: Any = ..., **kwargs: Any) -> None: ...


class Tabular(Environment):
    def __init__(
        self,
        table_spec: str,
        data: Any = ...,
        pos: Any = ...,
        *,
        row_height: float | None = ...,
        col_space: str | None = ...,
        width: int | None = ...,
        booktabs: bool | None = ...,
        **kwargs: Any,
    ) -> None: ...
    def add_hline(
        self,
        start: int | None = ...,
        end: int | None = ...,
        *,
        color: str | None = ...,
        cmidruleoption: str | None = ...,
    ) -> None: ...
    def add_empty_row(self) -> None: ...
    def add_row(
        self,
        *cells: Any,
        color: str | None = ...,
        escape: bool | None = ...,
        mapper: Callable[..., Any] | list[Callable[..., Any]] | None = ...,
        strict: bool = ...,
    ) -> None: ...


class LongTable(Tabular):
    def end_table_header(self) -> None: ...
    def end_table_footer(self) -> None: ...
    def end_table_last_footer(self) -> None: ...


class MultiColumn(Container):
    def __init__(self, size: int, *, align: str = ..., color: str | None = ..., data: Any = ...) -> None: ...


class Figure(Float):
    def add_image(self, filename: str, *, width: str | None = ..., placement: str | None = ...) -> None: ...
