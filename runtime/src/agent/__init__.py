"""Coordinate MacroReAct campaigns, route budgets, protected selections and CLI dispatch."""


# ===========================================================
#                           Imports
# ===========================================================
from importlib import import_module


# ===========================================================
#                      Public Interfaces
# ===========================================================
_EXPORTS = {
    "run_campaign": "campaign",
    "parse_args": "cli",
    "Route": "routes",
    "Portfolio": "portfolio",
    "SlateGuard": "slate_guard",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    """Defer scientific imports and resource access until a public interface is used."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
