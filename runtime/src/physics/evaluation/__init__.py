"""Settle one frozen sequence with V5 and evaluate both cell representations."""


# ===========================================================
#                           Imports
# ===========================================================
from importlib import import_module


# ===========================================================
#                      Public Interfaces
# ===========================================================
_EXPORTS = {
    "dual_cells": "terminal",
    "investment": "high_confidence",
    "evaluate_input": "rescore",
    "settle": "settlement",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    """Defer scientific imports and resource access until a public interface is used."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
