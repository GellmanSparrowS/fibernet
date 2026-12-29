"""
Neural ODE for FiberNet — Continuous-Time Dynamics Modeling.

Models time-dependent fiber network behavior using neural ordinary
differential equations (Neural ODEs), enabling continuous-time prediction
of stress relaxation, creep, fatigue, and dynamic loading responses.

Implements:
- ODESolver: Differentiable ODE solvers (Euler, RK4, adaptive)
- FiberNeuralODE: General neural ODE for fiber dynamics
- StressRelaxationODE: Maxwell/Kelvin-Voigt stress relaxation model
- CreepODE: Time-dependent creep deformation
- FatigueODE: Cyclic loading fatigue accumulation
- NeuralODETrainer: Training on time-series data

Features
--------
- Continuous-time modeling (arbitrary time resolution)
- Differentiable solvers via PyTorch autograd
- Multiple solver options (Euler, RK4, adaptive Dormand-Prince)
- Physics-informed ODE functions (Maxwell, Kelvin-Voigt, SLS)
- Direct autograd through accepted integration steps (no adjoint implementation)
- Irregular time series support

References
----------
- Chen et al., "Neural Ordinary Differential Equations" (NeurIPS 2018)
- Article section on time-dependent behavior: creep, relaxation, fatigue
- Findley et al., "Creep and Relaxation of Nonlinear Viscoelastic Materials"
- Lakes, "Viscoelastic Materials" (Cambridge University Press)

Examples
--------
>>> from fibernet.ml.neural_ode import FiberNeuralODE, NeuralODETrainer
>>> ode = FiberNeuralODE(state_dim=4, hidden=64)
>>> trainer = NeuralODETrainer(ode)
>>> # Train on time-series: (batch, time, state_dim)
>>> trainer.fit(time_data, state_data, epochs=200)
>>> # Predict at arbitrary future times
>>> t_future = torch.linspace(0, 100, 500)
>>> trajectory = ode.solve(x0, t_future)

>>> # Stress relaxation
>>> from fibernet.ml.neural_ode import StressRelaxationODE
>>> sr = StressRelaxationODE(model_type="maxwell", E=1e9, eta=1e12)
>>> stress_t = sr.relax(initial_stress=100.0, t_span=(0, 1000), n_steps=100)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _require_torch():
    if not HAS_TORCH:
        raise ImportError("PyTorch required: pip install torch")


if HAS_TORCH:

    # ==================================================================
    # ODE Solvers
    # ==================================================================

    class ODESolver(nn.Module):
        """Differentiable ODE solver with multiple methods.

        Solves: dx/dt = f(t, x) with initial condition x(t0) = x0

        Parameters
        ----------
        method : str
            "euler", "rk4", or "dopri5" (adaptive).
        rtol : float
            Relative tolerance (adaptive only).
        atol : float
            Absolute tolerance (adaptive only).
        adjoint : bool
            Adjoint gradients are not implemented; True is rejected.
        """

        def __init__(
            self,
            method: str = "rk4",
            rtol: float = 1e-4,
            atol: float = 1e-6,
            adjoint: bool = False,
        ):
            super().__init__()
            if method not in ("euler", "rk4", "dopri5"):
                raise ValueError("ODE method must be euler, rk4 or dopri5")
            if adjoint:
                raise NotImplementedError("adjoint integration is not implemented")
            if not all(math.isfinite(v) and v > 0 for v in (rtol, atol)):
                raise ValueError("ODE tolerances must be positive and finite")
            self.method = method
            self.rtol = rtol
            self.atol = atol
            self.adjoint = adjoint

        @staticmethod
        def _stage_times(t, dt, fractions, *, rtol=None):
            """Construct and verify representability of within-step times.

            Relative timing uncertainty is tested against the step, never
            the absolute clock. Fixed-step methods reserve half the dtype's
            significant digits for stage timing; adaptive methods also
            respect their requested relative tolerance (up to a small
            floating-point rounding allowance). Large-offset clocks may
            therefore require the caller to rebase time and the RHS.
            """
            eps = torch.finfo(t.dtype).eps
            limit = math.sqrt(eps)
            if rtol is not None:
                limit = max(16*eps,min(limit,rtol))
            stages = t + t.new_tensor(fractions)*dt
            actual = stages.detach().tolist()
            start = float(t)
            for value,fraction in zip(actual,fractions):
                relative = (float(value)-start)/dt
                if not math.isfinite(relative) or abs(relative-fraction)>limit:
                    raise ValueError("ODE internal stage times are not resolved relative to the step; rebase time")
            return tuple(stages.unbind())

        def _euler_step(self, f: Callable, t: torch.Tensor, x: torch.Tensor,
                         dt: float) -> torch.Tensor:
            """Single Euler step."""
            return x + dt * f(t, x)

        def _rk4_step(self, f: Callable, t: torch.Tensor, x: torch.Tensor,
                        dt: float) -> torch.Tensor:
            """Single RK4 step."""
            half, end = self._stage_times(t,dt,(.5,1.))
            k1 = f(t, x)
            k2 = f(half, x + 0.5 * dt * k1)
            k3 = f(half, x + 0.5 * dt * k2)
            k4 = f(end, x + dt * k3)
            return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        def _dopri5_step(self, f: Callable, t: torch.Tensor, x: torch.Tensor,
                          dt: float) -> Tuple[torch.Tensor, torch.Tensor]:
            """Dormand-Prince (RK45) step with error estimate."""
            # Butcher tableau coefficients
            a2, a3, a4, a5, a6 = 1/5, 3/10, 4/5, 8/9, 1.0
            b21 = 1/5
            b31, b32 = 3/40, 9/40
            b41, b42, b43 = 44/45, -56/15, 32/9
            b51, b52, b53, b54 = 19372/6561, -25360/2187, 64448/6561, -212/729
            b61, b62, b63, b64, b65 = 9017/3168, -355/33, 46732/5247, 49/176, -5103/18656
            # 5th order
            c1, c3, c4, c5, c6 = 35/384, 500/1113, 125/192, -2187/6784, 11/84
            # 4th order (for error)
            d1, d3, d4, d5, d6 = 5179/57600, 7571/16695, 393/640, -92097/339200, 187/2100
            d7 = 1/40

            t2,t3,t4,t5,end = self._stage_times(t,dt,(a2,a3,a4,a5,a6),rtol=self.rtol)
            k1 = f(t, x)
            k2 = f(t2, x + dt*b21*k1)
            k3 = f(t3, x + dt*(b31*k1 + b32*k2))
            k4 = f(t4, x + dt*(b41*k1 + b42*k2 + b43*k3))
            k5 = f(t5, x + dt*(b51*k1 + b52*k2 + b53*k3 + b54*k4))
            k6 = f(end, x + dt*(b61*k1 + b62*k2 + b63*k3 + b64*k4 + b65*k5))

            x5 = x + dt * (c1*k1 + c3*k3 + c4*k4 + c5*k5 + c6*k6)
            k7 = f(end, x5)
            # Evaluate the embedded difference directly, rather than
            # subtracting nearly equal rounded fifth/fourth states.
            error = dt * ((c1-d1)*k1 + (c3-d3)*k3 + (c4-d4)*k4
                          + (c5-d5)*k5 + (c6-d6)*k6 - d7*k7)

            return x5, error

        def solve(
            self,
            f: Callable,
            x0: torch.Tensor,
            t_span: torch.Tensor,
        ) -> torch.Tensor:
            """Solve ODE and return trajectory.

            Parameters
            ----------
            f : callable
                ODE function f(t, x) → dx/dt
            x0 : (state_dim,) or (batch, state_dim)
                Initial state.
            t_span : (n_times,)
                Time points to evaluate, on the state device; time dtype
                is widened to at least the state precision. Previously
                rounded time samples cannot be recovered. Output-time
                derivatives are not implemented.

            Returns
            -------
            (n_times, ...) or (n_times, batch, state_dim) trajectory
            """
            if (not torch.is_floating_point(x0) or x0.numel() == 0
                    or not torch.isfinite(x0).all() or t_span.ndim != 1
                    or not torch.is_floating_point(t_span) or not len(t_span)
                    or not torch.isfinite(t_span).all()):
                raise ValueError("finite nonempty floating state and time vector required")
            # Stage-time arithmetic must not silently have less precision
            # than the integrated state. Widen supplied time values exactly;
            # this cannot recover precision already lost in the input grid.
            if t_span.device != x0.device:
                raise ValueError("ODE time vector and state must be on the same device")
            if t_span.requires_grad:
                raise NotImplementedError("gradients with respect to output times are not implemented")
            t_span = t_span.to(dtype=torch.promote_types(t_span.dtype,x0.dtype))
            differences = torch.diff(t_span)
            if not torch.isfinite(differences).all():
                raise ValueError("ODE time intervals must be representable")
            if not (torch.all(differences >= 0) or torch.all(differences <= 0)):
                raise ValueError("ODE output time vector must be monotone")
            rhs = f
            def f(time, state):
                value = rhs(time,state)
                if (not isinstance(value,torch.Tensor) or value.shape != state.shape
                        or value.device != state.device or value.dtype != state.dtype):
                    raise ValueError("ODE derivative must match state shape, dtype and device")
                return value
            trajectory = [x0]
            x = x0

            # Accepted values retain the autograd graph. Step-size control
            # is detached: gradients are of the realized discrete path,
            # not of its discontinuous accept/reject decisions.
            suggested = None
            for i in range(1, len(t_span)):
                t = t_span[i - 1]
                dt = float(t_span[i]) - float(t)
                if dt == 0:
                    trajectory.append(x)
                    continue

                if self.method == "euler":
                    x = self._euler_step(f, t, x, dt)
                elif self.method == "rk4":
                    x = self._rk4_step(f, t, x, dt)
                else:
                    if self.rtol < 4*torch.finfo(x.dtype).eps or self.atol < torch.finfo(x.dtype).tiny:
                        raise ValueError("adaptive ODE tolerance below supported state dtype precision")
                    direction = math.copysign(1., dt)
                    target = float(t_span[i])
                    current = float(t)
                    step = abs(dt) if suggested is None else min(abs(dt), suggested)
                    for _ in range(10000):
                        remaining = abs(target - current)
                        if remaining == 0:
                            break
                        h = direction * min(step, remaining)
                        # Match the integration step to the actual stored
                        # endpoint, not a Python time that rounds differently
                        # when passed back to the RHS.
                        new_time = target if abs(h) == remaining else float(t.new_tensor(current+h))
                        stage_time = t.new_tensor(current)
                        h = new_time-current
                        if direction*h <= 0 or direction*(target-new_time)<0:
                            raise ValueError("adaptive ODE time step is below representable precision")
                        trial, error = self._dopri5_step(f, stage_time, x, h)
                        with torch.no_grad():
                            scale = self.atol + self.rtol * torch.maximum(x.abs(), trial.abs())
                            ratio = float((error.abs()/scale).max())
                            if not torch.isfinite(trial).all() or not torch.isfinite(scale).all():
                                ratio = math.inf
                        if math.isfinite(ratio) and ratio <= 1.:
                            x = trial
                            current = new_time
                        factor = 5. if ratio == 0 else (
                            min(5., max(.2, .9*ratio**(-.2))) if math.isfinite(ratio) else .2)
                        step = abs(h) * factor
                        if current == target:
                            suggested = step
                            break
                    else:
                        raise ValueError("adaptive ODE exceeded step-attempt budget")

                if x.shape != x0.shape or not torch.isfinite(x).all():
                    raise ValueError("ODE produced an invalid state")
                trajectory.append(x)

            return torch.stack(trajectory)


    # ==================================================================
    # Fiber Neural ODE
    # ==================================================================

    class FiberNeuralODE(nn.Module):
        """Neural ODE for continuous-time fiber network dynamics.

        Learns the ODE function dx/dt = f(t, x; θ) where x can represent
        stress, strain, displacement, or other state variables.

        Parameters
        ----------
        state_dim : int
            Dimension of the state vector.
        hidden : list of int
            Hidden layer sizes for the ODE function.
        solver_method : str
            ODE solver: "euler", "rk4", "dopri5".
        time_embedding : bool
            Whether to embed time as input feature.
        """

        def __init__(
            self,
            state_dim: int = 4,
            hidden: Optional[List[int]] = None,
            solver_method: str = "rk4",
            time_embedding: bool = True,
        ):
            super().__init__()
            if hidden is None:
                hidden = [64, 32]

            self.state_dim = state_dim
            self.time_embedding = time_embedding
            self.solver = ODESolver(method=solver_method)

            # Build ODE function network
            input_dim = state_dim + (1 if time_embedding else 0)
            layers = []
            prev = input_dim
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.GELU()])
                prev = h
            layers.append(nn.Linear(prev, state_dim))
            self.ode_net = nn.Sequential(*layers)

        def ode_function(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            """Neural network ODE function f(t, x).

            Parameters
            ----------
            t : scalar time
            x : (state_dim,) or (batch, state_dim) state

            Returns
            -------
            dx/dt
            """
            if x.dim() == 1:
                if self.time_embedding:
                    t_embed = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(1)
                    inp = torch.cat([x, t_embed])
                else:
                    inp = x
                return self.ode_net(inp)
            else:
                if self.time_embedding:
                    t_embed = torch.as_tensor(t, dtype=x.dtype, device=x.device).expand(x.shape[0],1)
                    inp = torch.cat([x, t_embed], dim=-1)
                else:
                    inp = x
                return self.ode_net(inp)

        def solve(
            self,
            x0: torch.Tensor,
            t_span: torch.Tensor,
        ) -> torch.Tensor:
            """Solve the learned ODE.

            Parameters
            ----------
            x0 : (state_dim,) initial state
            t_span : (n_times,) time points

            Returns
            -------
            (n_times, state_dim) trajectory
            """
            return self.solver.solve(self.ode_function, x0, t_span)

        def forward(
            self,
            x0: torch.Tensor,
            t_span: torch.Tensor,
        ) -> torch.Tensor:
            """Forward pass: solve ODE and return final state."""
            trajectory = self.solve(x0, t_span)
            return trajectory[-1]

        def predict_trajectory(
            self,
            x0: torch.Tensor,
            t_eval: torch.Tensor,
        ) -> torch.Tensor:
            """Predict full trajectory at given time points."""
            return self.solve(x0, t_eval)


    # ==================================================================
    # Physics-Based ODE Models
    # ==================================================================

    def _material_time_grid(t_span, n_steps, *, reference=None):
        if (isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer))
                or n_steps < 1 or len(t_span) != 2
                or not all(math.isfinite(t) for t in t_span)
                or not 0 <= t_span[0] <= t_span[1]):
            raise ValueError("finite nonnegative increasing material time span and positive steps required")
        kwargs = {} if reference is None else {"device": reference.device, "dtype": reference.dtype}
        t = torch.linspace(t_span[0], t_span[1], n_steps + 1, **kwargs)
        if not torch.isfinite(t).all() or (t_span[0] != t_span[1] and torch.any(t[1:]<=t[:-1])):
            raise ValueError("material output times are not resolved in the output dtype")
        return t


    class StressRelaxationODE(nn.Module):
        """Stress relaxation model for fiber networks.

        Models time-dependent stress decay under constant strain:
        - Maxwell: σ(t) = σ₀ exp(-t/τ), τ = η/E
        - Kelvin-Voigt: σ(t) = σ₀ after fixed strain has been established
        - Standard Linear Solid (SLS): combination
        - Neural: learned ODE function with physics priors

        Parameters
        ----------
        model_type : str
            "maxwell", "kelvin_voigt", "sls", or "neural".
        E : float
            Young's modulus (Maxwell branch E1 for SLS; instantaneous
            modulus in that case is E1 + E2).
        eta : float
            Viscosity.
        E2 : float
            Equilibrium spring modulus parallel to the Maxwell branch (SLS only).
        hidden : list of int
            Hidden sizes for neural model.
        """

        def __init__(
            self,
            model_type: str = "maxwell",
            E: float = 1e9,
            eta: float = 1e12,
            E2: float = 5e8,
            hidden: Optional[List[int]] = None,
        ):
            super().__init__()
            if model_type not in ("maxwell", "kelvin_voigt", "sls", "neural"):
                raise ValueError("unsupported relaxation model")
            if not all(math.isfinite(v) and v > 0 for v in (E, eta, E2)):
                raise ValueError("positive finite relaxation material parameters required")
            self.model_type = model_type
            self.E = E
            self.eta = eta
            self.E2 = E2

            if model_type == "neural":
                if hidden is None:
                    hidden = [32, 16]
                layers = []
                prev = 2  # (sigma, t)
                for h in hidden:
                    layers.extend([nn.Linear(prev, h), nn.GELU()])
                    prev = h
                layers.append(nn.Linear(prev, 1))
                self.ode_net = nn.Sequential(*layers)
            elif model_type == "sls":
                # Learnable SLS parameters
                self.log_E = nn.Parameter(torch.tensor(math.log(E)))
                self.log_eta = nn.Parameter(torch.tensor(math.log(eta)))
                self.log_E2 = nn.Parameter(torch.tensor(math.log(E2)))

        def _maxwell_rhs(self, sigma: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """dσ/dt = -(E/η) * σ for Maxwell model."""
            return -(self.E / self.eta) * sigma

        def _kelvin_voigt_rhs(self, sigma: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """After the strain ramp, a held strain has constant stress."""
            return sigma * 0.

        def _sls_parameters(self):
            return self.log_E.exp(), self.log_eta.exp(), self.log_E2.exp()

        def _sls_rhs(self, sigma, t, initial_stress):
            E1, eta_val, E2 = self._sls_parameters()
            # Maxwell branch E1 and parallel equilibrium spring E2.
            sigma_inf = E2 / (E1 + E2) * initial_stress
            return -(E1 / eta_val) * (sigma - sigma_inf)

        def _neural_rhs(self, sigma: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            """Neural network RHS for learned dynamics."""
            inp = torch.stack((sigma.reshape(-1), torch.ones_like(sigma.reshape(-1))*t), dim=-1)
            return self.ode_net(inp).reshape_as(sigma)

        def rhs(self, sigma: torch.Tensor, t: torch.Tensor, *, initial_stress=None) -> torch.Tensor:
            """SLS requires the fixed initial held-strain stress as context."""
            if self.model_type == "maxwell":
                return self._maxwell_rhs(sigma, t)
            if self.model_type == "kelvin_voigt":
                return self._kelvin_voigt_rhs(sigma, t)
            if self.model_type == "sls":
                if initial_stress is None:
                    raise ValueError("SLS RHS requires initial_stress for the equilibrium stress")
                return self._sls_rhs(sigma, t, initial_stress)
            return self._neural_rhs(sigma, t)

        def relax(
            self,
            initial_stress: float,
            t_span: Tuple[float, float] = (0, 1000),
            n_steps: int = 100,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Compute stress relaxation curve.

            Parameters
            ----------
            initial_stress : float
                Initial stress σ₀.
            t_span : (t_start, t_end)
            n_steps : int

            Returns
            -------
            times : (n_steps+1,)
            stresses : (n_steps+1,)
            """
            if not math.isfinite(initial_stress):
                raise ValueError("initial stress must be finite")
            reference = next(self.parameters(), None)
            t = _material_time_grid(t_span, n_steps, reference=reference)
            elapsed = t - t[0]
            sigma0 = t.new_tensor(initial_stress)
            if self.model_type == "maxwell":
                values = sigma0 * torch.exp(-elapsed * (self.E/self.eta))
            elif self.model_type == "kelvin_voigt":
                values = sigma0.expand_as(t)
            elif self.model_type == "sls":
                E1, eta, E2 = self._sls_parameters()
                values = sigma0 * (E2 + E1*torch.exp(-elapsed*(E1/eta))) / (E1+E2)
            else:
                values = ODESolver(method="rk4").solve(
                    lambda time, x: self.rhs(x, time), sigma0.reshape(1), t).squeeze(-1)
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite relaxation response")
            return t, values

        def analytical_solution(
            self,
            initial_stress: float,
            times: np.ndarray,
        ) -> np.ndarray:
            """Exact response at elapsed times since the hold began."""
            times = np.asarray(times, dtype=float)
            if not np.isfinite(times).all() or np.any(times < 0) or not math.isfinite(initial_stress):
                raise ValueError("finite nonnegative elapsed times required")
            if self.model_type == "maxwell":
                return initial_stress * np.exp(-times * (self.E/self.eta))
            if self.model_type == "sls":
                E1, eta, E2 = (float(v.detach()) for v in self._sls_parameters())
                return initial_stress * (E2 + E1*np.exp(-times*(E1/eta))) / (E1+E2)
            if self.model_type == "kelvin_voigt":
                return np.full_like(times, initial_stress)
            raise NotImplementedError("neural relaxation has no analytical solution")


    class CreepODE(nn.Module):
        """Creep deformation model for fiber networks.

        Models time-dependent strain increase under constant stress:
        ε(t) = ε₀ + ε_creep(t). For constant stress sigma in Pa,
        tau = eta/E in seconds; the dimensionless compliance is
        (t/tau)**n_creep/n_creep or log(1+t/tau), multiplied by sigma/E.
        These are phenomenological linear-stress laws, not calibrated
        nonlinear constitutive models. Neural creep has no stress input.

        Parameters
        ----------
        E : float
            Young's modulus.
        eta : float
            Viscosity.
        model_type : str
            "power_law", "logarithmic", or "neural".
        """

        def __init__(
            self,
            E: float = 1e9,
            eta: float = 1e12,
            model_type: str = "power_law",
            n_creep: float = 0.3,
            hidden: Optional[List[int]] = None,
        ):
            super().__init__()
            if model_type not in ("power_law", "logarithmic", "neural"):
                raise ValueError("unsupported creep model")
            if not all(math.isfinite(v) and v > 0 for v in (E, eta)):
                raise ValueError("positive finite creep material parameters required")
            if not math.isfinite(n_creep) or n_creep <= 0:
                raise ValueError("positive finite creep exponent required")
            self.E = E
            self.eta = eta
            self.model_type = model_type
            self.n_creep = n_creep

            if model_type == "neural":
                if hidden is None:
                    hidden = [32, 16]
                layers = []
                prev = 2  # (epsilon, t)
                for h in hidden:
                    layers.extend([nn.Linear(prev, h), nn.GELU()])
                    prev = h
                layers.append(nn.Linear(prev, 1))
                self.ode_net = nn.Sequential(*layers)

        def rhs(self, epsilon: torch.Tensor, t: torch.Tensor, *, applied_stress=None) -> torch.Tensor:
            """Constant-stress creep rate; time is in seconds since loading."""
            if self.model_type == "neural":
                if applied_stress is not None:
                    raise NotImplementedError("legacy neural creep is not stress-conditioned")
                inp = torch.stack((epsilon.reshape(-1), torch.ones_like(epsilon.reshape(-1))*t), dim=-1)
                return self.ode_net(inp).reshape_as(epsilon)
            if applied_stress is None or not math.isfinite(applied_stress):
                raise ValueError("constant applied_stress in Pa is required")
            if not math.isfinite(float(t)) or float(t) < 0:
                raise ValueError("creep time must be nonnegative")
            if applied_stress == 0:
                return epsilon * 0.
            tau = self.eta / self.E
            if self.model_type == "power_law":
                if float(t) == 0 and self.n_creep < 1:
                    raise ValueError("power-law rate is singular at zero; use predict_creep for exact increments")
                rate = (applied_stress/self.eta)*(float(t)/tau)**(self.n_creep-1)
            else:
                rate = (applied_stress/self.eta)/(1.+float(t)/tau)
            return torch.full_like(epsilon, rate)

        def predict_creep(
            self,
            initial_strain: float,
            applied_stress: float,
            t_span: Tuple[float, float] = (0, 1000),
            n_steps: int = 100,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Predict creep strain over time.

            Parameters
            ----------
            initial_strain : float
                Instantaneous elastic strain (σ/E).
            applied_stress : float
                Constant applied stress.
            t_span : (t_start, t_end)
            n_steps : int

            Returns
            -------
            times, strains : both (n_steps+1,), float64 analytic output
                Time is elapsed since loading; initial_strain is the strain
                at t_span[0]. Unresolved time/strain increments are rejected.
            """
            if not all(math.isfinite(v) for v in (initial_strain, applied_stress)):
                raise ValueError("initial strain and constant applied stress must be finite")
            if self.model_type == "neural":
                raise NotImplementedError("legacy neural creep has no applied-stress input")
            # Analytical time-history evaluation is binary64 even when
            # Torch's default neural-network dtype is float32. t_span is
            # absolute elapsed time since loading; initial_strain is the
            # strain at its first output time, not a second elastic jump.
            if any(isinstance(v,(int,np.integer)) and int(float(v))!=int(v) for v in t_span):
                raise ValueError("creep time is not exactly representable in binary64")
            t = _material_time_grid(t_span, n_steps,reference=torch.empty((),dtype=torch.float64))
            if applied_stress == 0 or t_span[0] == t_span[1]:
                return t, torch.full_like(t,initial_strain)
            tau = self.eta / self.E
            stress_scale = applied_stress/self.E
            if not math.isfinite(tau) or tau <= 0 or not math.isfinite(stress_scale) or stress_scale == 0:
                raise ValueError("creep time or stress scale is outside binary64 range")
            t0 = float(t[0])
            dt = t - t0
            if self.model_type == "power_law":
                m = self.n_creep
                if t0 == 0:
                    # Avoid prematurely underflowing t/tau before the power.
                    delta = torch.exp(m*(torch.log(t)-math.log(tau)))/m
                else:
                    ratio = dt/t0
                    log_ratio = torch.where(torch.isfinite(ratio),torch.log1p(ratio),
                                            torch.log(t)-math.log(t0))
                    z = m*log_ratio
                    # expm1(m log(t/t0))/m, with a cancellation-safe
                    # limiting expression for tiny m or time increments.
                    divided = torch.where(z.abs()<1e-8,log_ratio*(1+z/2),torch.expm1(z)/m)
                    base = torch.exp(t.new_tensor(m*(math.log(t0)-math.log(tau))))
                    delta = base*divided
            else:
                # log(1+t/tau)-log(1+t0/tau) = log1p(dt/(tau+t0)).
                # Scale the denominator before summing to avoid overflow.
                scale = max(tau,t0)
                ratio = (dt/scale)/(tau/scale+t0/scale)
                delta = torch.log1p(ratio)
            increment = stress_scale*delta
            values = initial_strain + increment
            if (not torch.isfinite(values).all() or not torch.isfinite(increment).all()
                    or torch.any((dt>0)&((increment==0)|(values==initial_strain)))):
                raise ValueError("creep increment is outside resolved binary64 strain range")
            return t, values


    class FatigueODE(nn.Module):
        """Fatigue damage accumulation model for fiber networks.

        Models damage variable D(t) evolution under cyclic loading:
        dD/dN = f(D, Δσ, material parameters)

        Parameters
        ----------
        hidden : list of int
            Hidden sizes for neural fatigue model.
        """

        def __init__(self, hidden: Optional[List[int]] = None):
            super().__init__()
            if hidden is None:
                hidden = [32, 16]

            # Damage evolution network: (D, Δσ, N) → dD/dN
            layers = []
            prev = 3  # (damage, stress_range, cycle_count)
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.GELU()])
                prev = h
            layers.append(nn.Linear(prev, 1))
            layers.append(nn.Softplus())  # Ensure positive damage rate
            self.damage_net = nn.Sequential(*layers)

            # Learnable Paris law parameters
            self.log_C = nn.Parameter(torch.tensor(-10.0))
            self.log_m = nn.Parameter(torch.tensor(3.0))

        def damage_rate(
            self,
            D: torch.Tensor,
            stress_range: torch.Tensor,
            N: torch.Tensor,
        ) -> torch.Tensor:
            """Compute dD/dN.

            Parameters
            ----------
            D : damage variable (0 to 1)
            stress_range : Δσ
            N : cycle count
            """
            inp = torch.stack([D, stress_range, N], dim=-1)
            if inp.dim() == 1:
                inp = inp.unsqueeze(0)
            rate = self.damage_net(inp).squeeze(-1)
            return rate

        def paris_law_rate(
            self,
            crack_length: torch.Tensor,
            stress_range: torch.Tensor,
        ) -> torch.Tensor:
            """Paris law: da/dN = C * (ΔK)^m where ΔK = Δσ * √(πa)."""
            C = self.log_C.exp()
            m = self.log_m.exp()
            delta_K = stress_range * torch.sqrt(math.pi * crack_length.abs() + 1e-12)
            return C * delta_K.pow(m)

        def predict_fatigue_life(
            self,
            initial_damage: float = 0.0,
            stress_range: float = 100.0,
            max_cycles: int = 10000,
            failure_damage: float = 1.0,
        ) -> Dict[str, Any]:
            """Predict fatigue life (cycles to failure).

            Returns
            -------
            dict with simulated cycles, damage_history, failed, and
            cycles_to_failure (None for a right-censored trajectory).
            """
            if (not all(math.isfinite(v) for v in (initial_damage, stress_range, failure_damage))
                    or initial_damage < 0 or stress_range < 0 or failure_damage <= 0
                    or isinstance(max_cycles, bool) or not isinstance(max_cycles, (int, np.integer))
                    or max_cycles < 0):
                raise ValueError("invalid fatigue damage, stress range or cycle budget")
            D = initial_damage
            damage_history = [D]
            N = 0

            for n in range(1, max_cycles + 1):
                if D >= failure_damage:
                    break
                D_t = torch.tensor([D], dtype=torch.float32)
                ds_t = torch.tensor([stress_range], dtype=torch.float32)
                N_t = torch.tensor([float(n)], dtype=torch.float32)

                with torch.no_grad():
                    dD = self.damage_rate(D_t, ds_t, N_t).item()

                if not math.isfinite(dD) or dD < 0:
                    raise ValueError("unresolved fatigue damage increment")
                D += dD
                if not math.isfinite(D):
                    raise ValueError("nonfinite cumulative fatigue damage")
                damage_history.append(D)
                N = n

                if D >= failure_damage:
                    break

            return {
                "cycles": N,
                "damage_history": np.array(damage_history),
                "cycles_to_failure": N if D >= failure_damage else None,
                "failed": D >= failure_damage,
                "final_damage": D,
            }


    # ==================================================================
    # Neural ODE Trainer
    # ==================================================================

    class NeuralODETrainer:
        """Training loop for neural ODE models on time-series data.

        Parameters
        ----------
        model : FiberNeuralODE
            Neural ODE model.
        lr : float
        weight_decay : float
        """

        def __init__(
            self,
            model: Union[FiberNeuralODE, StressRelaxationODE, CreepODE],
            lr: float = 1e-3,
            weight_decay: float = 1e-4,
        ):
            self.model = model
            self.optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, weight_decay=weight_decay
            )

        def fit(
            self,
            time_data: np.ndarray,
            state_data: np.ndarray,
            *,
            epochs: int = 200,
            batch_size: int = 32,
            val_split: float = 0.2,
            verbose: bool = True,
        ) -> Dict[str, Any]:
            """Train on time-series trajectories.

            Parameters
            ----------
            time_data : (n_trajectories, n_times) or (n_times,)
                Time points.
            state_data : (n_trajectories, n_times, state_dim)
                State trajectories.

            Returns
            -------
            dict with training history
            """
            if not callable(getattr(self.model, "solve", None)):
                raise ValueError("trajectory training requires a model.solve(x0, times) interface")
            if (not 0 <= val_split < 1 or isinstance(batch_size, bool)
                    or not isinstance(batch_size, (int, np.integer)) or batch_size < 1
                    or isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1):
                raise ValueError("invalid training split, batch size or epoch count")
            if state_data.ndim != 3 or state_data.shape[0] < 1 or state_data.shape[1] < 2:
                raise ValueError("state_data must contain nonempty time-series trajectories")
            if time_data.ndim == 1:
                time_data = np.tile(time_data, (state_data.shape[0], 1))

            t_all = torch.tensor(time_data, dtype=torch.float32)
            s_all = torch.tensor(state_data, dtype=torch.float32)

            if t_all.shape != s_all.shape[:2] or not torch.isfinite(t_all).all() or not torch.isfinite(s_all).all():
                raise ValueError("finite matching time and state trajectories required")
            n_traj = len(t_all)
            rng = torch.Generator().manual_seed(42)
            perm = torch.randperm(n_traj, generator=rng)
            n_val = max(1, int(n_traj * val_split)) if val_split else 0
            if n_val >= n_traj:
                raise ValueError("validation split leaves no training trajectories")
            val_idx = perm[:n_val]
            train_idx = perm[n_val:]

            history = {"train_loss": [], "val_loss": []}

            for epoch in range(epochs):
                self.model.train()
                train_loss = 0.0
                n_batches = 0

                # Shuffle train indices
                train_perm = train_idx[torch.randperm(len(train_idx), generator=rng)]

                for start in range(0, len(train_perm), batch_size):
                    end = min(start + batch_size, len(train_perm))
                    batch_idx = train_perm[start:end]

                    self.optimizer.zero_grad()
                    batch_loss = torch.tensor(0.0)

                    for idx in batch_idx:
                        t_traj = t_all[idx]
                        s_traj = s_all[idx]
                        x0 = s_traj[0]

                        pred_traj = self.model.solve(x0, t_traj)
                        if pred_traj.shape != s_traj.shape:
                            raise ValueError("trajectory prediction shape mismatch")
                        loss = F.mse_loss(pred_traj, s_traj)

                        batch_loss = batch_loss + loss

                    batch_loss = batch_loss / len(batch_idx)
                    batch_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                    train_loss += batch_loss.item()
                    n_batches += 1

                train_loss /= max(n_batches, 1)

                # Validation
                val_loss = None
                if len(val_idx) > 0:
                    val_loss = 0.0
                    self.model.eval()
                    with torch.no_grad():
                        for idx in val_idx:
                            t_traj = t_all[idx]
                            s_traj = s_all[idx]
                            x0 = s_traj[0]
                            pred = self.model.solve(x0, t_traj)
                            if pred.shape != s_traj.shape:
                                raise ValueError("trajectory prediction shape mismatch")
                            val_loss += F.mse_loss(pred, s_traj).item()
                        val_loss /= len(val_idx)

                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)

                if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                    value = "not evaluated" if val_loss is None else f"{val_loss:.6f}"
                    print(f"Epoch {epoch:3d} | train={train_loss:.6f} | val={value}")

            return history

else:
    class ODESolver:
        def __init__(self, *a, **kw):
            _require_torch()

    class FiberNeuralODE:
        def __init__(self, *a, **kw):
            _require_torch()

    class StressRelaxationODE:
        def __init__(self, *a, **kw):
            _require_torch()

    class CreepODE:
        def __init__(self, *a, **kw):
            _require_torch()

    class FatigueODE:
        def __init__(self, *a, **kw):
            _require_torch()

    class NeuralODETrainer:
        def __init__(self, *a, **kw):
            _require_torch()
