"""Stub for ``attributee.containers``.

Container constructors are typed to return their coerced runtime container —
a sequence, a tuple, or a mapping — rather than the descriptor instance.
"""

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from typing import Any, Optional, TypeVar, overload

from attributee import Attribute, CoerceContext

_T = TypeVar("_T")


class ReadonlySequence: ...


class CoerceSequence(ReadonlySequence): ...


class ReadonlyMapping: ...


class CoerceMapping(ReadonlyMapping): ...


class Tuple(Attribute):
    # ``Tuple(*items)`` holds one value per item, each of its own type.
    def __new__(  # type: ignore[misc]
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[Any, ...]: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> tuple[Any, ...]: ...


class List(Attribute):
    # ``List(item)`` creates a field whose value is a sequence of the item's coerced
    # values: a ``CoerceSequence``, or a ``ReadonlySequence`` when the field is
    # read-only, never a ``list``. The item constructors here return their coerced
    # type (``String()`` is ``str``), so the elements take the type of the item.
    # A field with ``default=None`` is ``None`` until it is set.
    @overload
    def __new__(  # type: ignore[misc]
        cls,
        contains: _T,
        separator: str = ...,
        *,
        default: None,
        description: str = ...,
        readonly: bool = ...,
    ) -> Sequence[_T] | None: ...
    @overload
    def __new__(  # type: ignore[misc]
        cls,
        contains: _T,
        separator: str = ...,
        *,
        default: Iterable[object] = ...,
        description: str = ...,
        readonly: bool = ...,
    ) -> Sequence[_T]: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    # On the descriptor itself the item type is not known.
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> Sequence[Any]: ...


class Map(Attribute):
    # ``Map(item)`` creates a field whose value maps the keys of its input to the
    # item's coerced values: a ``CoerceMapping``, or a ``ReadonlyMapping`` when the
    # field is read-only.
    def __new__(  # type: ignore[misc]
        cls,
        contains: _T,
        container: type[MutableMapping[str, Any]] = ...,
        *,
        default: Mapping[str, object] = ...,
        description: str = ...,
        readonly: bool = ...,
    ) -> Mapping[str, _T]: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    # On the descriptor itself the item type is not known.
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> Mapping[str, Any]: ...
