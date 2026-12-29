"""Private mapping between stable RL action dimensions and generator slots."""
from numbers import Integral
import warnings
import numpy as np

from fibernet.gen.pattern import (
    _unit_displacement_count, _BUILTIN_UNIT_FACTORIES_2D, _UNIT_FACTORIES,
)


class UnitActionLayout:
    """Preserve the prior action prefix or explicitly expose all primitive slots.

    Slot order is the generator's primitive ordering, not node or edge IDs
    after tiling, merging, clipping or boundary repair.
    """

    def __init__(self, unit, box, points_per_primitive, options, *,
                 mode, fixed_seed, legacy_count):
        if type(mode) is not str or mode not in ("legacy", "complete"):
            raise ValueError("action_layout must be 'legacy' or 'complete'")
        if (isinstance(points_per_primitive, (bool, np.bool_))
                or not isinstance(points_per_primitive, Integral)
                or points_per_primitive < 0):
            raise ValueError("n_pts_per_side must be a nonnegative integer")
        if fixed_seed is not None and (
                isinstance(fixed_seed, (bool,np.bool_)) or not isinstance(fixed_seed,Integral)
                or fixed_seed < 0):
            raise ValueError("action_seed must be a nonnegative integer or None")
        if not isinstance(options,dict):
            raise ValueError("unit_kwargs must be a pattern_2d option dictionary")
        if set(options) & {"unit", "points", "box", "grid", "n_pts_per_side", "point_displacements", "seed"}:
            raise ValueError("unit_kwargs cannot override environment geometry/action arguments")
        factory = options.get("unit_kwargs") or {}
        if not isinstance(factory,dict):
            raise ValueError("nested unit_kwargs must be a dictionary")
        if set(factory) & {"n_pts_per_side","point_displacements"}:
            raise ValueError("factory options cannot override action displacements or their count")
        self.unit = unit
        self.box = tuple(box)
        self.points = int(points_per_primitive)
        self.factory_kwargs = dict(factory)
        self.mode = mode
        self._warned = False
        self.fixed_seed = int(fixed_seed) if fixed_seed is not None else (0 if mode == "complete" else None)
        if "seed" in factory:
            seed = factory["seed"]
            if seed is not None and (
                    isinstance(seed, (bool,np.bool_)) or not isinstance(seed,Integral) or seed < 0):
                raise ValueError("factory seed must be a nonnegative integer or None")
            if fixed_seed is not None and seed != fixed_seed:
                raise ValueError("action_seed and nested factory seed conflict")

        if mode == "legacy":
            self.primitive_count = int(legacy_count())
        else:
            self.primitive_count = self._count(self.fixed_seed)
        self.action_pairs = self.primitive_count * self.points

    def _count(self, seed):
        return _unit_displacement_count(
            self.unit, box=self.box, unit_kwargs=self.factory_kwargs, seed=seed)

    def action_vector(self, action, dtype):
        def masked(value):
            if np.ma.isMaskedArray(value):
                return True
            if isinstance(value, (list,tuple)):
                return any(masked(child) for child in value)
            if isinstance(value, np.ndarray) and value.dtype.kind == "O":
                return any(masked(child) for child in value.flat)
            return False
        if masked(action):
            raise ValueError("masked actions are not valid geometry displacements")
        vector = np.asarray(action, dtype=dtype).flatten()
        if len(vector) != 2 * self.action_pairs or not np.isfinite(vector).all():
            raise ValueError(f"action must contain {2*self.action_pairs} finite displacement coordinates")
        return vector

    def expand(self, pairs, seed, options, unit, box):
        if len(pairs) != self.action_pairs:
            raise ValueError("action displacement pair count does not match the environment")
        if self.mode == "complete" and (unit != self.unit or tuple(box) != self.box):
            raise ValueError("complete action layout requires its original unit and box")
        if not isinstance(options,dict) or set(options) & {"unit", "points", "box", "grid", "n_pts_per_side", "point_displacements", "seed"}:
            raise ValueError("unit_kwargs cannot override environment geometry/action arguments")
        factory = options.get("unit_kwargs") or {}
        if not isinstance(factory,dict) or set(factory) & {"n_pts_per_side", "point_displacements"}:
            raise ValueError("factory options cannot override action displacements or their count")
        generator_seed = self.fixed_seed if self.fixed_seed is not None else int(seed)
        effective_seed = factory.get("seed", generator_seed)
        if self.mode == "complete" and effective_seed != self.factory_kwargs.get("seed", generator_seed):
            raise ValueError("complete action layout requires its original generator seed")
        if effective_seed is not None and (isinstance(effective_seed,(bool,np.bool_))
                or not isinstance(effective_seed,Integral) or effective_seed < 0):
            raise ValueError("factory seed must be a nonnegative integer or None")
        if effective_seed is None and unit.lower() == "voronoi":
            effective_seed = 42
        name = unit.lower()
        builtin = _BUILTIN_UNIT_FACTORIES_2D.get(name)
        if self.mode == "legacy" and (builtin is None or _UNIT_FACTORIES.get(name) is not builtin):
            count = None
        else:
            count = _unit_displacement_count(unit, box=box, unit_kwargs=factory,
                                             seed=generator_seed) * self.points

        if self.mode == "complete" and count != self.action_pairs:
            raise ValueError("complete action layout no longer matches the unit generator")
        if count is None:
            applied = list(pairs)
            controlled = fixed = unused = None
        else:
            controlled = min(count,self.action_pairs)
            fixed = count - controlled
            unused = self.action_pairs - controlled
            applied = list(pairs[:controlled]) + [(0.,0.)] * fixed
        if self.mode == "legacy" and not self._warned and count != self.action_pairs:
            warnings.warn(
                "Legacy displacement policy has a restricted or unverified action layout; "
                "inspect info['action_layout'] and use action_layout='complete' "
                "for a new fully parameterized built-in policy.",
                UserWarning, stacklevel=2,
            )
            self._warned = True
        record = {
            "schema":"fibernet.unit_displacements.v1", "mode":self.mode,
            "unit":unit, "points_per_primitive":self.points,
            "action_pairs":self.action_pairs, "generator_pairs":count,
            "controlled_prefix_pairs":controlled, "fixed_zero_tail_pairs":fixed,
            "unused_action_tail_pairs":unused,
            "seed":None if effective_seed is None else int(effective_seed),
            "verified_layout":count is not None,
        }
        return applied, generator_seed, record
