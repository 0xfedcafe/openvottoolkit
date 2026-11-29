"""Stub for ``trax.server``."""

from types import TracebackType
from typing import Any, NamedTuple

from typing_extensions import Self

from . import Properties
from .image import Image
from .region import Region


class Request(NamedTuple):
    type: str
    image: dict[str, Image] | None
    objects: list[tuple[Region, dict[str, str]]] | None
    properties: Properties


class Server:
    def __init__(
        self,
        region_formats: list[str],
        image_formats: list[str],
        image_channels: list[str] = ...,
        tracker_name: str = ...,
        tracker_description: str = ...,
        tracker_family: str = ...,
        metadata: dict[str, Any] | None = ...,
        log: bool | str = ...,
        multiobject: bool = ...,
    ) -> None: ...
    def wait(self) -> Request: ...
    def status(
        self,
        objects: list[tuple[Region, dict[str, Any]]],
        properties: dict[str, Any] | None = ...,
    ) -> bool: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...
    def quit(self, reason: str | None = ...) -> None: ...
