"""Plan search waves, carry a bounded review session and account for Responses usage."""


# ===========================================================
#                           Imports
# ===========================================================
from importlib import import_module


# ===========================================================
#                      Public Interfaces
# ===========================================================
_EXPORTS = {
    "Planner": "planner",
    "SlateSession": "slate_session",
    "CompilerBudget": "transport",
    "request_metrics": "ballots",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    """Defer scientific imports and resource access until a public interface is used."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
