"""Stub for ``pylatex.package``."""

from typing import Any

from .base_classes import CommandBase


class Package(CommandBase):
    def __init__(self, name: str, options: Any = ...) -> None: ...
