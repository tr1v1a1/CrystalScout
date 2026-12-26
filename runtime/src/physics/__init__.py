"""Edit symmetry orbits, screen structures, run relaxation workers and verify frozen candidates."""


# ===========================================================
#                           Imports
# ===========================================================
from importlib import import_module


# ===========================================================
#                      Public Interfaces
# ===========================================================
_EXPORTS = {
    "WyckoffOrbitSubstitutionOperator": "operators",
    "CoSubstitutionOperator": "operators",
    "aliovalent_co_actions": "charge_balance",
    "diagnostic_filling": "filling",
    "PersistentPhysicsPool": "worker_pool",
    "DynamicJointHull": "physical_gates",
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    """Defer scientific imports and resource access until a public interface is used."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
