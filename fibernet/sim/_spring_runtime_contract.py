"""Internal contracts for cached spring dynamics and sorted step waypoints."""
from functools import wraps
from threading import local

_active = local()


def nonreentrant_dynamics(func):
    """Reject nested calls before any operation touches cached solver fields."""
    @wraps(func)
    def guarded(*args, **kwargs):
        if getattr(_active, "dynamics", False):
            raise RuntimeError("Taichi dynamics cannot be called recursively from its state observer")
        _active.dynamics = True
        try:
            return func(*args, **kwargs)
        finally:
            _active.dynamics = False
    return guarded


class PreparedSchedule(tuple):
    """Immutable ordering marker for already normalized schedule rows."""
