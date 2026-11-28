"""Franco-Arabic to Egyptian Arabic Script Transliteration Package."""

from typing import Any

__all__ = [
    "clean_franco",
    "clean_arabic",
    "validate_pair",
    "sanitize_dataframe",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import sanitization

        return getattr(sanitization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
