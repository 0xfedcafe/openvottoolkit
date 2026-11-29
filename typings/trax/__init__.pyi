"""Stub for ``trax``, which ships no type information.

Covers the names the toolkit imports from the package root; the native wrappers
(``Wrapper`` and its subclasses, the loggers) are left out.
"""

from typing import Any, Dict

from .image import BufferImage as BufferImage
from .image import FileImage as FileImage
from .image import Image as Image
from .image import ImageChannel as ImageChannel
from .image import MemoryImage as MemoryImage
from .image import URLImage as URLImage
from .region import Mask as Mask
from .region import Polygon as Polygon
from .region import Rectangle as Rectangle
from .region import Region as Region
from .region import Special as Special
from .server import Server as Server


class TraxException(Exception): ...


class TraxStatus:
    ERROR: str
    OK: str
    HELLO: str
    INITIALIZE: str
    FRAME: str
    QUIT: str
    STATE: str

    @staticmethod
    def decode(intcode: int) -> str: ...


class Properties:
    def __init__(self, data: Any = ..., owner: bool = ...) -> None: ...
    def copy(self, source: "Properties") -> None: ...
    @property
    def reference(self) -> Any: ...
    def __getitem__(self, key: str) -> Any: ...
    def __setitem__(self, key: str, value: str) -> None: ...
    def get(self, key: str, default: str | None = ...) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    def dict(self) -> Dict[str, str]: ...
