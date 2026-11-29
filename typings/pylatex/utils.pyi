"""Stub for ``pylatex.utils``."""


class NoEscape(str):
    # The sum is a ``NoEscape`` again only when the right side is one.
    def __add__(self, right: str) -> str: ...
