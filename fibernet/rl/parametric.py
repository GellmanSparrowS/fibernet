"""
Parametric Structure Environment for RL.

Wraps FiberNet's pattern_2d with point_displacements for reinforcement learning.
Supports continuous action spaces where each action dimension controls the
(dx, dy) displacement of an intermediate graph node on the structure sides.

Examples
--------
>>> from fibernet.rl.parametric import ParametricStructureEnv
>>> env = ParametricStructureEnv(unit="square", grid=(3,3), n_pts_per_side=5)
>>> obs = env.reset()
>>> action = env.action_space.sample()  # continuous displacement vector
>>> graph, sim_result, reward, info = env.step(action)
"""

from __future__ import annotations

import numpy as np
from ._design_action_layout import UnitActionLayout
from typing import Any, Dict, Optional, Tuple

try:
    import gymnasium as gym
    from gymnasium import spaces
    HAS_GYM = True
except ImportError:
    try:
        import gym
        from gym import spaces
        HAS_GYM = True
    except ImportError:
        HAS_GYM = False

from fibernet.gen.pattern import pattern_2d
from fibernet.sim.accelerated import TaichiEngine, SimResult
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim._taichi_geometry import (
    GeometryPolicyError, preflight_taichi_geometry, validate_geometry_policy,
)


class ParametricStructureEnv:
    """RL environment for parametric fiber structure optimization.

    The action space is a continuous vector of (dx, dy) displacements
    for each intermediate graph node on the structure sides. This directly controls
    beam geometry, enabling fine-grained structural optimization.

    Parameters
    ----------
    unit : str
        Unit type: "square", "triangle", "hexagon", "voronoi", etc.
    box : tuple of float
        Cell dimensions (w, h).
    grid : tuple of int
        Tiling grid (nx, ny).
    n_pts_per_side : int
        Intermediate graph nodes per side (controls action space dimensionality),
        not edge-owned internal_points.
    target_stretch : float
        Stretch ratio for evaluation.
    stiffness : float
        Spring stiffness.
    damping : float
        Damping ratio.
    num_steps : int
        Simulation steps.
    displacement_range : float
        Max absolute displacement per axis (default: 0.3).
    reward_mode : str
        "minimize_force": reward = -max_force
        "maximize_stretch": reward = mean_stretch
        "uniform_stretch": reward = -std_stretch (uniform deformation)
    unit_kwargs : dict, optional
        Extra kwargs for pattern_2d (e.g., n_seeds for voronoi).
    geometry_policy : str, keyword-only
        "reject_internal_points" (default) rejects edge-owned internal_points.
        "endpoint_chord" explicitly ignores them mechanically. Segmented actual
        graph nodes remain eligible; neither policy proves curve equivalence.

    action_layout : str, keyword-only
        "legacy" (default) preserves old policy action sizes and the generator
        prefix, holds unused geometry slots at zero, and reports unused action
        tails. Legacy solver-failure penalties remain unchanged for replay
        and are not evidence of feasibility. "complete" exposes every built-in
        primitive slot, propagates evaluation failures and rejects nonfinite
        results. Train a new policy for changed action sizes.
    action_seed : int, optional
        Fix generator geometry. Complete mode defaults to seed=0 unless
        an explicit nested factory seed is supplied.

    Examples
    --------
    >>> env = ParametricStructureEnv(unit="square", grid=(3,3), n_pts_per_side=5)
    >>> print(f"Action space: {env.action_space}")  # Box(40,) = 20 points × 2 (dx,dy)
    >>> obs = env.reset()
    >>> action = np.random.uniform(-0.3, 0.3, env.n_actions)
    >>> graph, result, reward, info = env.step(action)
    >>> print(f"Reward: {reward:.2f}, max_force: {info['max_force']:.0f}")
    """

    def __init__(
        self,
        unit: str = "square",
        box: Tuple[float, float] = (10.0, 10.0),
        grid: Tuple[int, int] = (3, 3),
        n_pts_per_side: int = 5,
        target_stretch: float = 1.5,
        stiffness: float = 1e5,
        damping: float = 0.3,
        num_steps: int = 1000,
        displacement_range: float = 0.3,
        reward_mode: str = "minimize_force",
        unit_kwargs: Optional[Dict] = None,
        *,
        geometry_policy: str = "reject_internal_points",
        action_layout: str = "legacy",
        action_seed: Optional[int] = None,
    ):
        self.geometry_policy = validate_geometry_policy(geometry_policy)
        self.unit = unit
        self.box = box
        self.grid = grid
        self.n_pts_per_side = n_pts_per_side
        self.target_stretch = target_stretch
        self.stiffness = stiffness
        self.damping = damping
        self.num_steps = num_steps
        self.displacement_range = displacement_range
        self.reward_mode = reward_mode
        self.unit_kwargs = unit_kwargs or {}

        # The generated graph, not a sampling option, decides acceptance.
        self.engine = None

        # Calculate action space dimensionality
        self.action_layout = action_layout
        self._layout = UnitActionLayout(
            self.unit, self.box, n_pts_per_side, self.unit_kwargs,
            mode=action_layout, fixed_seed=action_seed, legacy_count=self._get_n_sides,
        )
        self.n_sides = self._layout.primitive_count
        self.n_displacement_pairs = self.n_sides * n_pts_per_side
        self.n_actions = self.n_displacement_pairs * 2  # dx, dy for each point

        if HAS_GYM:
            self.action_space = spaces.Box(
                low=-displacement_range,
                high=displacement_range,
                shape=(self.n_actions,),
                dtype=np.float32,
            )
            self.observation_space = spaces.Box(
                low=-1e6, high=1e6, shape=(10,), dtype=np.float32,
            )

        self._current_graph = None
        self._step_count = 0

    def _get_n_sides(self) -> int:
        """Get number of sides for the unit polygon."""
        sides_map = {
            "square": 4, "triangle": 3, "hexagon": 6,
            "diamond": 4, "star": 8, "cross": 12,
        }
        if self.unit in sides_map:
            return sides_map[self.unit]
        try:
            g = pattern_2d(unit=self.unit, box=self.box, grid=(1, 1),
                          n_pts_per_side=0, seed=0, **self.unit_kwargs)
            return g.num_edges
        except GeometryPolicyError:
            raise
        except Exception:
            return 4

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment. Returns initial observation."""
        self._step_count = 0
        self._current_graph = None
        return np.zeros(10, dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[StructureGraph, SimResult, float, Dict]:
        """Apply displacement action and evaluate structure.

        Parameters
        ----------
        action : np.ndarray
            Continuous displacement vector of shape (n_actions,).
            Layout: [dx0, dy0, dx1, dy1, ..., dxN, dyN]

        Returns
        -------
        graph : StructureGraph
        result : SimResult
        reward : float
        info : dict
        """
        action = self._layout.action_vector(action, float)

        # Convert action to displacement pairs
        displacements = []
        for i in range(self.n_displacement_pairs):
            dx = float(np.clip(action[2 * i], -self.displacement_range, self.displacement_range))
            dy = float(np.clip(action[2 * i + 1], -self.displacement_range, self.displacement_range))
            displacements.append((dx, dy))

        applied, generator_seed, action_record = self._layout.expand(
            displacements, self._step_count, self.unit_kwargs, self.unit, self.box)
        try:
            g = pattern_2d(
                unit=self.unit, box=self.box, grid=self.grid,
                n_pts_per_side=self.n_pts_per_side,
                point_displacements=applied,
                seed=generator_seed, **self.unit_kwargs,
            )
        except GeometryPolicyError:
            raise
        except Exception as e:
            if self.action_layout == "complete":
                raise
            return None, None, -1e6, {"error": str(e), "max_force": 1e10, "action_layout": action_record}

        try:
            geometry_record = preflight_taichi_geometry(
                g, geometry_policy=self.geometry_policy,
            )
            if self.engine is None:
                self.engine = TaichiEngine()
            r = self.engine.stretch_test(
                g, target_stretch=self.target_stretch,
                stiffness=self.stiffness, damping=self.damping,
                num_steps=self.num_steps, save_interval=self.num_steps,
                auto_steps=False,
                geometry_policy=self.geometry_policy,
            )
        except GeometryPolicyError:
            raise
        except Exception as e:
            if self.action_layout == "complete":
                raise
            return g, None, -1e6, {"error": str(e), "max_force": 1e10, "action_layout": action_record}

        if self.reward_mode == "minimize_force":
            reward = -float(r.max_force)
        elif self.reward_mode == "maximize_stretch":
            reward = float(r.mean_stretch)
        elif self.reward_mode == "uniform_stretch":
            reward = -float(r.std_stretch)
        else:
            reward = -float(r.max_force)

        if self.action_layout == "complete" and not np.isfinite([
                reward, r.max_force, r.max_stretch, r.mean_stretch, r.std_stretch]).all():
            raise ValueError("complete action evaluation requires finite physical results")
        info = {
            "max_force": float(r.max_force),
            "max_stretch": float(r.max_stretch),
            "mean_stretch": float(r.mean_stretch),
            "std_stretch": float(r.std_stretch),
            "n_nodes": g.num_nodes,
            "n_edges": g.num_edges,
            "displacements": displacements,
            "applied_displacements": applied,
            "action_layout": action_record,
            "taichi_geometry": geometry_record,
        }

        self._current_graph = g
        self._step_count += 1

        return g, r, reward, info


def create_rl_environment(
    unit: str = "square",
    grid: Tuple[int, int] = (3, 3),
    n_pts_per_side: int = 5,
    reward_mode: str = "minimize_force",
    *,
    geometry_policy: str = "reject_internal_points",
    **kwargs,
) -> ParametricStructureEnv:
    """Convenience function to create a parametric RL environment.

    Examples
    --------
    >>> env = create_rl_environment(unit="voronoi", grid=(3,3), n_pts_per_side=3,
    ...                             action_layout="complete", action_seed=42)
    >>> action = np.random.uniform(-0.3, 0.3, env.n_actions)
    >>> g, r, reward, info = env.step(action)
    """
    return ParametricStructureEnv(
        unit=unit, grid=grid, n_pts_per_side=n_pts_per_side,
        reward_mode=reward_mode, geometry_policy=geometry_policy, **kwargs,
    )
