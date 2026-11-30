"""Stub for ``trax.image``."""

from typing import Any

import numpy.typing as npt


class ImageChannel:
    COLOR: str
    DEPTH: str
    IR: str

    @staticmethod
    def decode(intcode: int) -> str: ...
    @staticmethod
    def decode_list(intcode: int) -> list[str]: ...
    @staticmethod
    def encode(strcode: str) -> int: ...
    @staticmethod
    def encode_list(list: list[str]) -> int: ...


class Image:
    PATH: str
    URL: str
    MEMORY: str
    BUFFER: str

    def __init__(self, internal: Any) -> None: ...
    @property
    def reference(self) -> Any: ...
    @staticmethod
    def wrap(internal: Any) -> "Image | None": ...
    def type(self) -> str: ...
    @staticmethod
    def decode_list(intcode: int) -> list[str]: ...
    @staticmethod
    def encode(strcode: str) -> int: ...
    @staticmethod
    def encode_list(list: list[str]) -> int: ...


class FileImage(Image):
    @staticmethod
    def create(path: str) -> "FileImage": ...
    def path(self) -> str: ...


class URLImage(Image):
    @staticmethod
    def create(url: str) -> "URLImage": ...
    def url(self) -> str: ...


class MemoryImage(Image):
    @staticmethod
    def create(image: npt.NDArray[Any]) -> "MemoryImage": ...
    def array(self) -> npt.NDArray[Any]: ...


class BufferImage(Image):
    @staticmethod
    def create(data: bytes) -> "BufferImage": ...
    def buffer(self) -> bytes: ...
