"""
Gymnasium-Compatible RL Environments for FiberNet.

Provides properly structured environments following the Gymnasium API:
- FiberStructureEnv: Continuous action space for displacement control
- FiberDesignEnv: Discrete + continuous action space for structure design
- FiberTopologyEnv: Multi-step iterative refinement environment

The Gymnasium environments defined here:
- Follow gymnasium.spaces conventions
- Return 5-tuple from step(): (obs, reward, terminated, truncated, info)
- Support seeding and deterministic resets
- Include comprehensive info dicts

The factory's ``parametric`` route instead returns the intentional legacy
ParametricStructureEnv protocol, not a Gymnasium environment. FiberDesignEnv's
mixed Dict actions are not directly supported by the bundled SB3 algorithms;
no automatic action flattening or protocol conversion is provided.

Examples
--------
>>> from fibernet.rl.env import FiberStructureEnv, FiberDesignEnv
>>> import gymnasium as gym
>>> env = FiberStructureEnv(unit="honeycomb", grid=(3,3), action_layout="complete")
>>> obs, info = env.reset(seed=42)
>>> action = env.action_space.sample()
>>> obs, reward, terminated, truncated, info = env.step(action)
>>> print(f"Reward: {reward:.2f}, force: {info['max_force']:.0f}")
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from ._design_action_layout import UnitActionLayout

from fibernet.sim._taichi_geometry import (
    GeometryPolicyError, preflight_taichi_geometry, validate_geometry_policy,
)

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


def _require_gym():
    if not HAS_GYM:
        raise ImportError("gymnasium required: pip install gymnasium")


if HAS_GYM:
    from fibernet.gen.pattern import pattern_2d, list_units, _UNIT_FACTORIES, _unit_kagome
    from fibernet.sim.accelerated import TaichiEngine

    class FiberStructureEnv(gym.Env):
        """RL environment for parametric fiber structure optimization.

        Continuous action space controlling node displacements on structure edges.
        Properly implements Gymnasium API.

        Parameters
        ----------
        unit : str
            Unit type: "square", "honeycomb", "triangle", "voronoi", etc.
        box : (w, h)
            Cell dimensions.
        grid : (nx, ny)
            Tiling grid.
        n_pts_per_side : int
            Intermediate graph nodes per side, not edge-owned internal_points.
        target_stretch : float
            Stretch ratio for evaluation.
        stiffness : float
            Spring stiffness.
        damping : float
            Damping ratio.
        num_steps : int
            Simulation steps.
        displacement_range : float
            Max displacement per axis.
        reward_mode : str
            "minimize_force", "maximize_stretch", "uniform_stretch",
            "target_force" (requires target_force parameter)
        target_force : float, optional
            Target force for "target_force" reward mode.
        reward_scale : float
            Scale factor for rewards.
        unit_kwargs : dict, optional
            Extra kwargs for pattern_2d.
        geometry_policy : str, keyword-only
            "reject_internal_points" (default) rejects edge-owned internal_points.
            "endpoint_chord" explicitly ignores them mechanically. Actual graph
            nodes joined by straight edges remain eligible under either policy.
        action_layout : str, keyword-only
            "legacy" (default) preserves old policy action sizes and the generator
            prefix, holds unused geometry slots at zero, and reports unused action
            tails. Legacy solver-failure penalties remain unchanged for replay
            and are not evidence of feasibility. "complete" exposes every
            built-in primitive slot, propagates evaluation failures and rejects
            nonfinite results. Train a new policy for changed action sizes.
        action_seed : int, optional
            Fix generator geometry. Complete mode defaults to seed=0 unless
            an explicit nested factory seed is supplied.
        """

        metadata = {"render_modes": ["human"], "render_fps": 4}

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
            target_force: float = 100.0,
            reward_scale: float = 1e-4,
            unit_kwargs: Optional[Dict] = None,
            render_mode: Optional[str] = None,
            *,
            geometry_policy: str = "reject_internal_points",
            action_layout: str = "legacy",
            action_seed: Optional[int] = None,
        ):
            _require_gym()
            self.geometry_policy = validate_geometry_policy(geometry_policy)
            super().__init__()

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
            self.target_force = target_force
            self.reward_scale = reward_scale
            self.unit_kwargs = unit_kwargs or {}
            self.render_mode = render_mode

            # Initialize the provider only after the actual generated graph
            # passes preflight, including graphs from registered custom units.
            self.engine = None

            # Calculate dimensions
            self.action_layout = action_layout
            self._layout = UnitActionLayout(
                self.unit, self.box, n_pts_per_side, self.unit_kwargs,
                mode=action_layout, fixed_seed=action_seed, legacy_count=self._get_n_sides,
            )
            self.n_sides = self._layout.primitive_count
            self.n_disp_points = self.n_sides * n_pts_per_side
            self.n_actions = self.n_disp_points * 2

            # Action space: continuous displacements
            self.action_space = spaces.Box(
                low=-displacement_range,
                high=displacement_range,
                shape=(self.n_actions,),
                dtype=np.float32,
            )

            # Observation space: structure summary
            obs_dim = 12
            self.observation_space = spaces.Box(
                low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32,
            )

            self._current_graph = None
            self._step_count = 0
            self._last_result = None

        def _get_n_sides(self) -> int:
            sides_map = {
                "square": 4, "triangle": 3, "hexagon": 6,
                "diamond": 4, "star": 8, "cross": 12,
            }
            if self.unit in sides_map:
                return sides_map[self.unit]
            return 4

        def _get_obs(self) -> np.ndarray:
            """Build observation vector."""
            if self._current_graph is None:
                return np.zeros(12, dtype=np.float32)

            g = self._current_graph
            obs = [
                g.num_nodes, g.num_edges,
                g.num_edges / max(g.num_nodes, 1),
            ]

            # Degree stats
            degrees = [g.degree(n) for n in g.nodes]
            obs.extend([
                np.mean(degrees) if degrees else 0,
                np.std(degrees) if degrees else 0,
                np.max(degrees) if degrees else 0,
            ])

            # Last simulation result
            if self._last_result is not None:
                obs.extend([
                    float(self._last_result.max_force),
                    float(self._last_result.max_stretch),
                    float(self._last_result.mean_stretch),
                    float(self._last_result.std_stretch),
                ])
            else:
                obs.extend([0, 0, 0, 0])

            # Step count (normalized)
            obs.append(float(self._step_count) / 100.0)

            # Displacement magnitude
            obs.append(0.0)

            return np.array(obs, dtype=np.float32)

        def _compute_reward(self, result) -> float:
            """Compute reward from simulation result."""
            if self.reward_mode == "minimize_force":
                return -float(result.max_force) * self.reward_scale
            elif self.reward_mode == "maximize_stretch":
                return float(result.mean_stretch) * self.reward_scale
            elif self.reward_mode == "uniform_stretch":
                return -float(result.std_stretch) * self.reward_scale
            elif self.reward_mode == "target_force":
                error = abs(float(result.max_force) - self.target_force)
                return -error * self.reward_scale
            else:
                return -float(result.max_force) * self.reward_scale

        def reset(
            self,
            seed: Optional[int] = None,
            options: Optional[dict] = None,
        ) -> Tuple[np.ndarray, dict]:
            super().reset(seed=seed)
            self._current_graph = None
            self._step_count = 0
            self._last_result = None
            return self._get_obs(), {"step": 0}

        def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
            action = self._layout.action_vector(action, np.float32)

            # Convert to displacement pairs
            displacements = []
            for i in range(self.n_disp_points):
                dx = float(np.clip(action[2*i], -self.displacement_range, self.displacement_range))
                dy = float(np.clip(action[2*i+1], -self.displacement_range, self.displacement_range))
                displacements.append((dx, dy))

            applied, generator_seed, action_record = self._layout.expand(
                displacements, self._step_count + self.np_random.integers(0, 10000),
                self.unit_kwargs, self.unit, self.box,
            )
            try:
                g = pattern_2d(
                    unit=self.unit, box=self.box, grid=self.grid,
                    n_pts_per_side=self.n_pts_per_side,
                    point_displacements=applied,
                    seed=generator_seed,
                    **self.unit_kwargs,
                )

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

                reward = self._compute_reward(r)
                if self.action_layout == "complete" and not np.isfinite([
                        reward, r.max_force, r.max_stretch, r.mean_stretch, r.std_stretch]).all():
                    raise ValueError("complete action evaluation requires finite physical results")
                self._current_graph = g
                self._last_result = r

                info = {
                    "max_force": float(r.max_force),
                    "max_stretch": float(r.max_stretch),
                    "mean_stretch": float(r.mean_stretch),
                    "std_stretch": float(r.std_stretch),
                    "n_nodes": g.num_nodes,
                    "n_edges": g.num_edges,
                    "graph": g,
                    "step": self._step_count,
                    "taichi_geometry": geometry_record,
                    "action_layout": action_record,
                    "applied_displacements": applied,
                }

            except GeometryPolicyError:
                # Rejected geometry is a contract failure, not a poor reward.
                raise
            except Exception as e:
                if self.action_layout == "complete":
                    raise
                reward = -10.0
                info = {"error": str(e), "step": self._step_count, "action_layout": action_record,
                        "applied_displacements": applied}

            self._step_count += 1
            terminated = True  # Single-step episode by default
            truncated = False

            return self._get_obs(), reward, terminated, truncated, info

        def render(self):
            if self.render_mode == "human" and self._current_graph is not None:
                from fibernet.viz.render import render_graph
                return render_graph(self._current_graph, theme="dark")

        def close(self):
            pass


    class FiberDesignEnv(gym.Env):
        """RL environment for discrete + continuous structure design.

        Agent chooses unit type, grid size, and a uniform circular rod radius.
        The mechanical reward uses the Taichi axial spring law F = k * strain,
        with k = 1e5 * (radius / 0.1)**2 (constant effective material,
        reference radius 0.1). This is a relative EA scaling, not beam
        bending or a calibrated material model. Multi-step episodes allow
        iterative refinement.

        Parameters
        ----------
        available_units : list of str
            Unit types the agent can choose from.
        max_grid : int
            Maximum grid size.
        box : (w, h)
            Cell dimensions.
        target_properties : dict
            Target mechanical properties {"max_force": float, ...}
        max_steps : int
            Maximum steps per episode.
        geometry_policy : str, keyword-only
            "reject_internal_points" (default) rejects nonempty edge-owned
            internal_points, including those requested by the n_internal action.
            "endpoint_chord" explicitly opts into ignoring these points; the
            action space and generator requests are not changed automatically.
        """

        metadata = {"render_modes": ["human"]}

        def __init__(
            self,
            available_units: Optional[List[str]] = None,
            max_grid: int = 8,
            box: Tuple[float, float] = (10.0, 10.0),
            target_properties: Optional[Dict[str, float]] = None,
            max_steps: int = 5,
            reward_scale: float = 1e-4,
            render_mode: Optional[str] = None,
            *,
            geometry_policy: str = "reject_internal_points",
        ):
            _require_gym()
            self.geometry_policy = validate_geometry_policy(geometry_policy)
            super().__init__()

            self.available_units = list(available_units or ["honeycomb", "square", "triangle", "reentrant"])
            for unit in self.available_units:
                if not isinstance(unit, str) or unit.lower() not in _UNIT_FACTORIES:
                    raise ValueError(f"unavailable design unit: {unit!r}")
                if (unit.lower() == "kagome" and
                        _UNIT_FACTORIES["kagome"] is _unit_kagome):
                    raise ValueError("historical Kagome motif is not a validated design unit")
            self.max_grid = max_grid
            self.box = box
            self.target_properties = target_properties or {"max_force": 100.0}
            self.max_steps = max_steps
            self.reward_scale = reward_scale
            self.render_mode = render_mode

            self.engine = None

            # Action space: Dict
            n_units = len(self.available_units)
            self.action_space = spaces.Dict({
                "unit_idx": spaces.Discrete(n_units),
                "grid_x": spaces.Discrete(max_grid - 1),
                "grid_y": spaces.Discrete(max_grid - 1),
                "radius": spaces.Box(low=0.02, high=0.5, shape=(1,), dtype=np.float32),
                "n_internal": spaces.Discrete(6),
            })

            # Observation
            obs_dim = 15
            self.observation_space = spaces.Box(
                low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32,
            )

            self._step_count = 0
            self._current_graph = None
            self._history: List[Dict] = []

        def _get_obs(self) -> np.ndarray:
            obs = np.zeros(15, dtype=np.float32)
            obs[0] = self._step_count / self.max_steps

            if self._history:
                last = self._history[-1]
                obs[1] = last.get("max_force", 0)
                obs[2] = last.get("max_stretch", 0)
                obs[3] = last.get("mean_stretch", 0)
                obs[4] = last.get("std_stretch", 0)
                obs[5] = last.get("n_nodes", 0)
                obs[6] = last.get("n_edges", 0)

            # Target properties (normalized)
            obs[7] = self.target_properties.get("max_force", 0) * self.reward_scale
            obs[8] = self.target_properties.get("max_stretch", 0)
            obs[9] = self.target_properties.get("mean_stretch", 0)

            # Remaining for future use
            obs[10:] = 0
            return obs

        def _compute_reward(self, info: Dict) -> float:
            reward = 0.0
            for key, target in self.target_properties.items():
                actual = info.get(key, 0)
                error = abs(actual - target) / max(abs(target), 1.0)
                reward -= error
            return float(reward)

        def reset(
            self,
            seed: Optional[int] = None,
            options: Optional[dict] = None,
        ) -> Tuple[np.ndarray, dict]:
            super().reset(seed=seed)
            self._step_count = 0
            self._current_graph = None
            self._history = []
            return self._get_obs(), {"step": 0}

        def step(self, action: dict) -> Tuple[np.ndarray, float, bool, bool, dict]:
            unit_name = self.available_units[action["unit_idx"]]
            grid_x = int(action["grid_x"]) + 2
            grid_y = int(action["grid_y"]) + 2
            radius = float(action["radius"][0])
            if not float(np.float32(0.02)) <= radius <= 0.5:
                raise ValueError("radius must be finite and within the declared action bounds")
            n_internal = int(action["n_internal"])
            self._step_count += 1
            stiffness = 1e5 * (radius / 0.1) ** 2

            info = {"step": self._step_count, "radius": radius,
                    "axial_force_coefficient": stiffness}

            try:
                g = pattern_2d(
                    unit=unit_name, box=self.box, grid=(grid_x, grid_y),
                    n_internal=n_internal, radius=radius,
                    seed=self.np_random.integers(0, 10000),
                )

                geometry_record = preflight_taichi_geometry(
                    g, geometry_policy=self.geometry_policy,
                )
                if not g.edges or any(
                    getattr(edge, "radius", None) != radius for edge in g.edges.values()
                ):
                    raise GeometryPolicyError(
                        "design unit did not produce the requested uniform radius; "
                        "the uniform axial coefficient cannot be applied"
                    )
                if self.engine is None:
                    self.engine = TaichiEngine()
                r = self.engine.stretch_test(
                    g, target_stretch=1.5, stiffness=stiffness, damping=0.3,
                    num_steps=1000, save_interval=1000, auto_steps=False,
                    geometry_policy=self.geometry_policy,
                )

                info.update({
                    "max_force": float(r.max_force),
                    "max_stretch": float(r.max_stretch),
                    "mean_stretch": float(r.mean_stretch),
                    "std_stretch": float(r.std_stretch),
                    "n_nodes": g.num_nodes,
                    "n_edges": g.num_edges,
                    "unit": unit_name,
                    "grid": (grid_x, grid_y),
                    "graph": g,
                    "taichi_geometry": geometry_record,
                })

                self._current_graph = g
                self._history.append(info)

                reward = self._compute_reward(info)

            except GeometryPolicyError:
                # Do not turn an unsupported n_internal action into a reward
                # penalty, solver failure, or successful history entry.
                raise
            except Exception as e:
                reward = -10.0
                info["error"] = str(e)
                self._history.append(info)

            terminated = self._step_count >= self.max_steps
            truncated = False

            return self._get_obs(), reward, terminated, truncated, info

        def render(self):
            if self.render_mode == "human" and self._current_graph is not None:
                from fibernet.viz.render import render_graph
                return render_graph(self._current_graph, theme="dark")

        def close(self):
            pass


    def make_env(
        env_type: str = "structure",
        *,
        geometry_policy: str = "reject_internal_points",
        **kwargs,
    ) -> Any:
        """Factory function for creating FiberNet RL environments.

        Parameters
        ----------
        env_type : str
            "structure" (continuous), "design" (mixed), "parametric" (legacy)
        geometry_policy : str, keyword-only
            Explicit Taichi geometry acceptance policy for the chosen environment.

        Returns
        -------
        gym.Env or ParametricStructureEnv
            The structure/design routes return Gym environments. The parametric
            route preserves reset -> observation and step ->
            (graph, result, reward, info); it is not an SB3/Gym transition API.
            The broad return annotation keeps runtime annotation inspection
            independent of the legacy implementation import.
        """
        geometry_policy = validate_geometry_policy(geometry_policy)
        if env_type == "structure":
            return FiberStructureEnv(geometry_policy=geometry_policy, **kwargs)
        elif env_type == "design":
            return FiberDesignEnv(geometry_policy=geometry_policy, **kwargs)
        elif env_type == "parametric":
            from fibernet.rl.parametric import ParametricStructureEnv
            return ParametricStructureEnv(geometry_policy=geometry_policy, **kwargs)
        else:
            raise ValueError(f"Unknown env_type: {env_type}. Options: structure, design, parametric")

else:
    class FiberStructureEnv:
        def __init__(self, *a, **kw):
            _require_gym()

    class FiberDesignEnv:
        def __init__(self, *a, **kw):
            _require_gym()

    def make_env(*a, **kw):
        _require_gym()
