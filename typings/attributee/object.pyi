"""Stub for ``attributee.object``.

Constructors are typed to return their coerced runtime value (the object built
by the resolver) rather than the descriptor instance, matching how
``AttributeeMeta`` strips the field at class creation time and how the
field's ``coerce`` method materialises the value at instance access time.
"""

from datetime import date, datetime
from typing import Any, Callable as PyCallable, Optional, Type, TypeVar, overload

from attributee import Attribute, Attributee, CoerceContext

_T = TypeVar("_T")
_S = TypeVar("_S")

ObjectResolver = PyCallable[..., Any]


def import_class(classpath: str) -> Type[Any]: ...
def class_fullname(o: Any) -> str: ...
def class_string(kls: Any) -> str: ...


def default_object_resolver(typename: str, context: Any, **kwargs: Any) -> Attributee: ...


class Object(Attribute):
    # ``Object(resolver)`` produces a class attribute whose instance access yields
    # the object created by ``resolver``. With a ``subclass`` class, ``coerce``
    # checks that the object is an instance of it.
    @overload
    def __new__(  # type: ignore[misc]
        cls,
        resolver: ObjectResolver,
        subclass: Type[_S],
        **kwargs: Any,
    ) -> _S: ...
    @overload
    def __new__(  # type: ignore[misc]
        cls,
        resolver: PyCallable[..., _T],
        subclass: str | None = ...,
        **kwargs: Any,
    ) -> _T: ...
    # Without a resolver, ``default_object_resolver`` builds an ``Attributee``.
    @overload
    def __new__(  # type: ignore[misc]
        cls,
        *,
        subclass: str | None = ...,
        **kwargs: Any,
    ) -> Attributee: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> Any: ...


class Callable(Attribute):
    def __new__(  # type: ignore[misc]
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> PyCallable[..., Any]: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> PyCallable[..., Any]: ...


class Date(Attribute):
    def __new__(  # type: ignore[misc]
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> date: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> date: ...


class Datetime(Attribute):
    def __new__(  # type: ignore[misc]
        cls,
        *args: Any,
        **kwargs: Any,
    ) -> datetime: ...
    def __init__(self, *args: Any, **kwargs: Any) -> None: ...
    def coerce(self, value: Any, context: Optional[CoerceContext] = ...) -> datetime: ...
