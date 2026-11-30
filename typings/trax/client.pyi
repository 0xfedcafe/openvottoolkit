"""Stub for ``trax.client``."""

from collections.abc import Callable, Mapping
from typing import Any

from .image import Image
from .region import Region

#: Objects sent to a tracker: each region with its properties.
_SentObjects = list[tuple[Region, dict[str, Any]]]

#: Objects a tracker answers with; property values arrive as text.
_ReceivedObjects = list[tuple[Region, dict[str, str]]]


class Client:
    def __init__(
        self,
        stream: int | tuple[int, int] | None = ...,
        timeout: int = ...,
        log: bool | str | Callable[[str], Any] = ...,
    ) -> None: ...
    @property
    def channels(self) -> list[str]: ...
    @property
    def image_formats(self) -> list[str]: ...
    @property
    def region_formats(self) -> list[str]: ...
    @property
    def tracker_name(self) -> str: ...
    @property
    def tracker_family(self) -> str: ...
    @property
    def tracker_description(self) -> str: ...
    # Custom properties are text, except ``multiobject`` (a bool); ``None`` if not set.
    def get(self, key: str) -> Any: ...
    def initialize(
        self,
        images: Mapping[str, Image],
        objects: _SentObjects,
        properties: dict[str, Any],
    ) -> tuple[_ReceivedObjects, float]: ...
    def frame(
        self,
        images: Mapping[str, Image],
        properties: dict[str, Any] = ...,
        objects: _SentObjects | None = ...,
    ) -> tuple[_ReceivedObjects, float]: ...
    def quit(self, reason: str | None = ...) -> None: ...
