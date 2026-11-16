"""Stub for ``attributee.io``. Only the helpers used by vot are declared."""

from typing import Any, Mapping, Optional, Type, TypeVar

_S = TypeVar("_S", bound="Serializable")


class Serializable:
    """Mixin adding file IO to ``Attributee`` subclasses; the format (YAML or
    JSON) is chosen from the file extension."""

    @classmethod
    def read(cls: Type[_S], source: str, defaults: Optional[Mapping[str, Any]] = ...) -> _S: ...
    def write(self, destination: str) -> None: ...
