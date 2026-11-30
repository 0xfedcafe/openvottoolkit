"""Stub for ``lazy_object_proxy``, which ships no type information.

A proxy stands in for the object its factory builds, so constructing one is
typed as returning that object. Only ``Proxy`` is stubbed; it is all the
toolkit uses.
"""

from collections.abc import Callable
from typing import TypeVar

_Wrapped = TypeVar("_Wrapped")


class Proxy:
    def __new__(cls, factory: Callable[[], _Wrapped]) -> _Wrapped: ...
