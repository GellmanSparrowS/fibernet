"""
Conservative Neural Networks for FiberNet — Guaranteed Conservation Laws.

Architectures that provably conserve physical quantities (energy, momentum,
mass) by construction, ensuring physically meaningful predictions for
fiber network mechanics.

Implements:
- HamiltonianNN: Learns H(q,p) and derives dynamics via Hamilton's equations
- LagrangianNN: Learns L(q,q̇) and derives dynamics via Euler-Lagrange equations
- EnergyConservingNN: Guarantees total energy conservation
- MomentumConservingNN: Translation/rotation invariant predictions
- DivergenceFreeNet: Ensures ∇·v = 0 for incompressible flow fields
- ConservativeLayer: Generic wrapper to add conservation constraints

Features
--------
- Hamiltonian mechanics via learned energy function
- Lagrangian mechanics with Euler-Lagrange equations
- Symplectic integration for long-term stability
- Anti-symmetric weight matrices for energy conservation
- Momentum conservation via equivariant architectures
- Compatible with existing FiberNet models

References
----------
- Article section 5: "Conservative neural networks ensure the conservation
  of physical quantities"
- Greydanus et al., "Neural Hamiltonian: Hamiltonian Neural Networks"
  (NeurIPS 2019)
- Cranmer et al., "Lagrangian Neural Networks" (ICLR 2020)
- Desai et al., "Energy-Conserving Neural Networks" (2022)

Examples
--------
>>> from fibernet.ml.conservative_nn import HamiltonianNN
>>> # Learn dynamics of a mass-spring system
>>> hnn = HamiltonianNN(n_coords=2, hidden=64)
>>> # Predict: (q, p) → (dq/dt, dp/dt)
>>> dq, dp = hnn(q, p)  # Hamilton's equations

>>> # Energy conservation check
>>> from fibernet.ml.conservative_nn import EnergyConservingNN
>>> ec = EnergyConservingNN(state_dim=4, hidden=64)
>>> y1 = ec(x); y2 = ec(x + small_perturbation)
>>> # Energy is preserved within numerical tolerance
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
    # Hamiltonian Neural Network
    # ==================================================================

    class HamiltonianNN(nn.Module):
        """Hamiltonian Neural Network — learns H(q, p) and derives dynamics.

        Given generalized coordinates q and conjugate momenta p, learns
        the Hamiltonian H(q, p) and derives equations of motion via
        Hamilton's equations:
            dq/dt = ∂H/∂p
            dp/dt = -∂H/∂q

        Parameters
        ----------
        n_coords : int
            Number of generalized coordinates (degrees of freedom).
        hidden : list of int
            Hidden layer sizes for H network.

        Examples
        --------
        >>> hnn = HamiltonianNN(n_coords=2, hidden=[64, 32])
        >>> q = torch.tensor([1.0, 0.0])  # position
        >>> p = torch.tensor([0.0, 1.0])  # momentum
        >>> dq, dp = hnn(q, p)  # time derivatives
        """

        def __init__(self, n_coords: int = 2, hidden: Optional[List[int]] = None):
            super().__init__()
            if hidden is None:
                hidden = [64, 32]

            self.n_coords = n_coords

            # Network that maps (q, p) → H (scalar)
            layers = []
            prev = 2 * n_coords
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.Softplus()])
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.H_net = nn.Sequential(*layers)

        def hamiltonian(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            """Compute Hamiltonian H(q, p).

            Parameters
            ----------
            q : (..., n_coords) generalized coordinates
            p : (..., n_coords) conjugate momenta

            Returns
            -------
            (...) scalar Hamiltonian value
            """
            state = torch.cat([q, p], dim=-1)
            return self.H_net(state).squeeze(-1)

        def forward(
            self,
            q: torch.Tensor,
            p: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Compute Hamilton's equations: dq/dt = ∂H/∂p, dp/dt = -∂H/∂q.

            Parameters
            ----------
            q : (..., n_coords) generalized coordinates
            p : (..., n_coords) conjugate momenta

            Returns
            -------
            dq : (..., n_coords) velocity = ∂H/∂p
            dp : (..., n_coords) force = -∂H/∂q
            """
            q = q.requires_grad_(True)
            p = p.requires_grad_(True)

            H = self.hamiltonian(q, p)

            # Gradients
            grads = torch.autograd.grad(
                H.sum(), [q, p], create_graph=True, retain_graph=True
            )
            dHdq, dHdp = grads

            # Hamilton's equations
            dq = dHdp  # ∂H/∂p
            dp = -dHdq  # -∂H/∂q

            return dq, dp

        def simulate(
            self,
            q0: torch.Tensor,
            p0: torch.Tensor,
            t_span: torch.Tensor,
            method: str = "rk4",
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Simulate Hamiltonian dynamics over time.

            Parameters
            ----------
            q0, p0 : initial conditions
            t_span : (n_times,) time points
            method : "euler", "rk4", or "symplectic"

            Returns
            -------
            q_traj, p_traj : (n_times, n_coords) trajectories
            """
            if method not in ("symplectic","rk4","euler"):
                raise ValueError("unknown Hamiltonian integration method")
            if (q0.ndim != 1 or q0.shape != p0.shape or q0.shape != (self.n_coords,)
                    or not torch.is_floating_point(q0) or p0.dtype != q0.dtype
                    or not torch.isfinite(q0).all() or not torch.isfinite(p0).all()
                    or t_span.ndim != 1 or len(t_span) == 0 or not torch.isfinite(t_span).all()):
                raise ValueError("Hamiltonian simulation needs finite single-state inputs and time vector")
            q_list = [q0]
            p_list = [p0]
            q, p = q0.clone().detach(), p0.clone().detach()

            for i in range(1, len(t_span)):
                dt = (t_span[i] - t_span[i - 1]).item()

                if method == "symplectic":
                    # Implicit symplectic Euler for a general H(q,p):
                    # p_next = p + dt*dp(q,p_next), q_next = q + dt*dq(q,p_next).
                    # The explicit kick is valid only for separable H.
                    # Bounded fixed-point iteration; never return a falsely
                    # symplectic step when the implicit equation is unresolved.
                    guess = p
                    eps = torch.finfo(p.dtype).eps
                    for _ in range(128):
                        _, force = self.forward(q.detach().requires_grad_(True),
                                                guess.detach().requires_grad_(True))
                        increment = dt * force.detach()
                        updated = p + increment
                        if not torch.isfinite(updated).all():
                            raise ValueError("nonfinite implicit symplectic step")
                        scale = torch.maximum(torch.maximum(p.abs(), updated.abs()), increment.abs())
                        scale = scale.clamp_min(torch.finfo(p.dtype).tiny)
                        if torch.all((updated-guess).abs() <= 8*eps*scale):
                            # Re-evaluate the actual candidate's equation;
                            # a small previous iterate alone is not a residual test.
                            velocity, force2 = self.forward(q.detach().requires_grad_(True),
                                                           updated.detach().requires_grad_(True))
                            residual = updated - (p + dt*force2.detach())
                            if torch.all(residual.abs() <= 8*eps*scale):
                                p = updated
                                q = q + dt*velocity.detach()
                                break
                        guess = updated
                    else:
                        raise ValueError("implicit symplectic step did not converge; reduce time step")
                elif method == "rk4":
                    def dynamics(state):
                        s_q = state[:self.n_coords].requires_grad_(True)
                        s_p = state[self.n_coords:].requires_grad_(True)
                        dq_val, dp_val = self.forward(s_q, s_p)
                        return torch.cat([dq_val.detach(), dp_val.detach()])

                    state = torch.cat([q, p])
                    k1 = dynamics(state)
                    k2 = dynamics(state + 0.5 * dt * k1)
                    k3 = dynamics(state + 0.5 * dt * k2)
                    k4 = dynamics(state + dt * k3)
                    state_new = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
                    q = state_new[:self.n_coords]
                    p = state_new[self.n_coords:]
                else:
                    dq, dp = self.forward(q.detach().requires_grad_(True),
                                          p.detach().requires_grad_(True))
                    q = q + dt * dq.detach()
                    p = p + dt * dp.detach()

                if not torch.isfinite(q).all() or not torch.isfinite(p).all():
                    raise ValueError("nonfinite Hamiltonian trajectory")
                q_list.append(q.clone().detach())
                p_list.append(p.clone().detach())

            return torch.stack(q_list), torch.stack(p_list)


    # ==================================================================
    # Lagrangian Neural Network
    # ==================================================================

    class LagrangianNN(nn.Module):
        """Lagrangian Neural Network — learns L(q, q̇) and derives dynamics.

        Uses Euler-Lagrange equations:
            d/dt(∂L/∂q̇) - ∂L/∂q = 0

        Parameters
        ----------
        n_coords : int
            Number of generalized coordinates.
        hidden : list of int
            Hidden layer sizes.
        """

        def __init__(self, n_coords: int = 2, hidden: Optional[List[int]] = None):
            super().__init__()
            if hidden is None:
                hidden = [64, 32]

            self.n_coords = n_coords

            # Network: (q, q_dot) → L (scalar)
            layers = []
            prev = 2 * n_coords
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.Softplus()])
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.L_net = nn.Sequential(*layers)

        def lagrangian(self, q: torch.Tensor, q_dot: torch.Tensor) -> torch.Tensor:
            """Compute Lagrangian L(q, q̇)."""
            state = torch.cat([q, q_dot], dim=-1)
            return self.L_net(state).squeeze(-1)

        def forward(
            self,
            q: torch.Tensor,
            q_dot: torch.Tensor,
        ) -> torch.Tensor:
            """Compute q̈ via Euler-Lagrange equations.

            d/dt(∂L/∂q̇) - ∂L/∂q = 0
            → ∂²L/∂q̇² · q̈ = ∂L/∂q - ∂²L/∂q∂q̇ · q̇

            Parameters
            ----------
            q : (..., n_coords) positions
            q_dot : (..., n_coords) velocities

            Returns
            -------
            q_ddot : (..., n_coords) accelerations
            """
            n = self.n_coords
            if (q.ndim < 1 or q.shape != q_dot.shape or q.shape[-1] != n
                    or not torch.is_floating_point(q) or q.dtype != q_dot.dtype
                    or q.device != q_dot.device or not torch.isfinite(q).all()
                    or not torch.isfinite(q_dot).all()):
                raise ValueError("finite matching Lagrangian coordinate and velocity tensors required")
            q = q.requires_grad_(True)
            q_dot = q_dot.requires_grad_(True)

            def gradients(value, inputs):
                if not value.requires_grad:
                    return [torch.zeros_like(x) for x in inputs]
                g = torch.autograd.grad(value.sum(), inputs, create_graph=True,
                                        retain_graph=True, allow_unused=True)
                return [torch.zeros_like(x) if v is None else v for x,v in zip(inputs,g)]

            L = self.lagrangian(q, q_dot)
            dL_dq, dL_dqdot = gradients(L, (q,q_dot))
            mass_rows = []
            mixed_rows = []
            for i in range(n):
                mixed, mass = gradients(dL_dqdot[...,i], (q,q_dot))
                mass_rows.append(mass)
                mixed_rows.append(mixed)
            M = torch.stack(mass_rows, dim=-2)
            coupling = torch.stack(mixed_rows, dim=-2)
            rhs = dL_dq - (coupling@q_dot.unsqueeze(-1)).squeeze(-1)

            # Reject singular/numerically unresolved Hessians instead of
            # adding an arbitrary mass that changes the learned equation.
            with torch.no_grad():
                if not torch.isfinite(M).all() or not torch.isfinite(rhs).all():
                    raise ValueError("nonfinite Lagrangian derivatives")
                singular = torch.linalg.svdvals(M)
                if torch.any(singular[...,-1] <= n*torch.finfo(q.dtype).eps*singular[...,0]):
                    raise ValueError("singular or unresolved Lagrangian mass Hessian")
            q_ddot = torch.linalg.solve(M,rhs.unsqueeze(-1)).squeeze(-1)
            if not torch.isfinite(q_ddot).all():
                raise ValueError("nonfinite Lagrangian acceleration")
            return q_ddot


    # ==================================================================
    # Energy-Conserving NN
    # ==================================================================

    class EnergyConservingNN(nn.Module):
        """Neural network with guaranteed energy conservation.

        Uses anti-symmetric weight matrices to ensure the dynamics preserve
        a learned energy function.

        Parameters
        ----------
        state_dim : int
            Dimension of state space.
        hidden : list of int
            Hidden layer sizes.
        """

        def __init__(self, state_dim: int = 4, hidden: Optional[List[int]] = None):
            super().__init__()
            if hidden is None:
                hidden = [64, 32]

            self.state_dim = state_dim

            # Energy function: state → scalar
            layers = []
            prev = state_dim
            for h in hidden:
                layers.extend([nn.Linear(prev, h), nn.Softplus()])
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.energy_net = nn.Sequential(*layers)

            # Anti-symmetric dynamics matrix (energy-preserving linear part)
            self.A = nn.Parameter(torch.randn(state_dim, state_dim) * 0.01)

            # Nonlinear dynamics
            layers_dyn = []
            prev = state_dim
            for h in hidden:
                layers_dyn.extend([nn.Linear(prev, h), nn.Tanh()])
                prev = h
            layers_dyn.append(nn.Linear(prev, state_dim))
            self.dynamics_net = nn.Sequential(*layers_dyn)

        def get_energy(self, x: torch.Tensor) -> torch.Tensor:
            """Compute energy E(x)."""
            return self.energy_net(x).squeeze(-1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Compute dx/dt that conserves energy.

            The dynamics are constructed so that dE/dt = ∇E · ẋ = 0:
            ẋ = A·x + f(x) - (∇E · (A·x + f(x))) / |∇E|² · ∇E

            where A is anti-symmetric (∇E · Ax = 0 when E is quadratic).

            Parameters
            ----------
            x : (..., state_dim) current state

            Returns
            -------
            dx : (..., state_dim) time derivative
            """
            x_req = x if x.requires_grad else x.detach().requires_grad_(True)
            E = self.get_energy(x_req)
            grad_E = torch.autograd.grad(
                E.sum(), x_req, create_graph=True
            )[0]

            # Anti-symmetric linear dynamics
            A_sym = self.A - self.A.t()  # Force anti-symmetric
            lin_dyn = x @ A_sym.t()

            # Nonlinear dynamics
            nonlin_dyn = self.dynamics_net(x)

            # Raw dynamics
            raw_dyn = lin_dyn + nonlin_dyn

            # Project to energy-conserving subspace
            # Remove component along ∇E
            dot_product = (raw_dyn * grad_E).sum(dim=-1, keepdim=True)
            grad_norm_sq = (grad_E ** 2).sum(dim=-1, keepdim=True) + 1e-12
            correction = (dot_product / grad_norm_sq) * grad_E

            dx = raw_dyn - correction

            return dx

        def check_conservation(self, x: torch.Tensor, dt: float = 0.01,
                                n_steps: int = 100) -> Dict[str, Any]:
            """Check energy conservation over a trajectory.

            Returns
            -------
            dict with energy_values, max_drift, trajectory
            """
            trajectory = [x.detach().clone()]
            x_curr = x.detach().clone()

            for _ in range(n_steps):
                dx = self.forward(x_curr)
                x_curr = x_curr + dt * dx.detach()
                trajectory.append(x_curr.clone())

            trajectory = torch.stack(trajectory)
            energies = self.get_energy(trajectory)

            return {
                "energy_values": energies.detach().numpy(),
                "max_drift": float((energies.max() - energies.min()).item()),
                "relative_drift": float((
                    (energies.max() - energies.min()) / (energies.abs().max() + 1e-12)
                ).item()),
                "trajectory": trajectory.detach().numpy(),
            }


    # ==================================================================
    # Momentum-Conserving NN (Equivariant)
    # ==================================================================

    class MomentumConservingNN(nn.Module):
        """Translation-equivariant neural network for momentum conservation.

        Predictions are invariant under global translations of input coordinates,
        ensuring total momentum conservation in force predictions.

        Parameters
        ----------
        n_nodes : int
            Number of nodes/particles.
        coord_dim : int
            Spatial dimension (2 or 3).
        feature_dim : int
            Features per node.
        hidden : int
            Hidden dimension.
        """

        def __init__(
            self,
            n_nodes: int = 10,
            coord_dim: int = 2,
            feature_dim: int = 3,
            hidden: int = 64,
        ):
            super().__init__()
            self.n_nodes = n_nodes
            self.coord_dim = coord_dim
            self.hidden = hidden

            # Edge MLP: processes relative positions (translation invariant)
            self.edge_mlp = nn.Sequential(
                nn.Linear(2 * feature_dim + coord_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
            )

            # Force head: edge features → force vector
            self.force_head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Linear(hidden // 2, 1),  # scalar magnitude
            )

            # Node update
            self.node_mlp = nn.Sequential(
                nn.Linear(feature_dim + hidden, hidden),  # edge_out_dim == hidden
                nn.GELU(),
                nn.Linear(hidden, feature_dim),
            )

        def forward(
            self,
            positions: torch.Tensor,
            features: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Predict forces with momentum conservation.

            Parameters
            ----------
            positions : (N, coord_dim) node positions
            features : (N, feature_dim) node features

            Returns
            -------
            forces : (N, coord_dim) predicted forces (sum ≈ 0)
            updated_features : (N, feature_dim)
            """
            n = positions.shape[0]
            # edge_mlp output dim = hidden (the last Linear layer outputs 'hidden' dim)
            edge_agg = torch.zeros(n, self.hidden, device=positions.device)

            # Compute edge messages using relative positions (translation invariant)
            edge_features_list = []
            for i in range(n):
                agg = torch.zeros(self.edge_mlp[0].in_features, device=positions.device)
                count = 0
                for j in range(n):
                    if i != j:
                        rel_pos = positions[j] - positions[i]  # translation invariant
                        edge_inp = torch.cat([features[i], features[j], rel_pos])
                        msg = self.edge_mlp(edge_inp.unsqueeze(0)).squeeze(0)
                        # Force magnitude
                        mag = self.force_head(msg.unsqueeze(0)).squeeze()
                        # Force direction: along relative position
                        direction = rel_pos / (rel_pos.norm() + 1e-12)
                        force_ij = mag * direction
                        edge_agg[i] = edge_agg[i] + msg
                        count += 1

            # Node update
            updated = self.node_mlp(torch.cat([features, edge_agg], dim=-1))

            # Compute pairwise forces (antisymmetric → momentum conserved)
            forces = torch.zeros(n, self.coord_dim, device=positions.device)
            for i in range(n):
                for j in range(i + 1, n):
                    rel_pos = positions[j] - positions[i]
                    edge_inp = torch.cat([features[i], features[j], rel_pos])
                    msg = self.edge_mlp(edge_inp.unsqueeze(0)).squeeze(0)
                    mag = self.force_head(msg.unsqueeze(0)).squeeze()
                    direction = rel_pos / (rel_pos.norm() + 1e-12)
                    f_ij = mag * direction
                    forces[i] = forces[i] + f_ij
                    forces[j] = forces[j] - f_ij  # Newton's 3rd law

            return forces, updated

        def check_momentum_conservation(self, positions: torch.Tensor,
                                         features: torch.Tensor) -> Dict[str, Any]:
            """Verify that total predicted force sums to zero."""
            forces, _ = self.forward(positions, features)
            total_force = forces.sum(dim=0)
            return {
                "total_force": total_force.detach().numpy(),
                "total_force_norm": float(total_force.norm().item()),
                "individual_forces": forces.detach().numpy(),
            }


    # ==================================================================
    # Divergence-Free Network
    # ==================================================================

    class DivergenceFreeNet(nn.Module):
        """Neural network that produces divergence-free vector fields.

        Useful for modeling incompressible flow in porous fiber networks.
        Uses a stream function / vector potential to ensure ∇·v = 0.

        Parameters
        ----------
        dim : int
            Spatial dimension (2 or 3).
        hidden : list of int
            Hidden sizes.
        """

        def __init__(self, dim: int = 2, hidden: Optional[List[int]] = None):
            super().__init__()
            if hidden is None:
                hidden = [64, 32]

            self.dim = dim

            if dim == 2:
                # 2D: Use stream function ψ
                # v_x = ∂ψ/∂y, v_y = -∂ψ/∂x → ∇·v = 0 automatically
                layers = []
                prev = 2  # (x, y)
                for h in hidden:
                    layers.extend([nn.Linear(prev, h), nn.GELU()])
                    prev = h
                layers.append(nn.Linear(prev, 1))
                self.psi_net = nn.Sequential(*layers)
            else:
                # 3D: Use vector potential A = (Ax, Ay, Az)
                # v = ∇ × A → ∇·v = 0 automatically
                layers = []
                prev = 3  # (x, y, z)
                for h in hidden:
                    layers.extend([nn.Linear(prev, h), nn.GELU()])
                    prev = h
                layers.append(nn.Linear(prev, 3))  # 3 components of A
                self.A_net = nn.Sequential(*layers)

        def forward(self, coords: torch.Tensor) -> torch.Tensor:
            """Compute divergence-free velocity field.

            Parameters
            ----------
            coords : (N, dim) spatial coordinates

            Returns
            -------
            velocity : (N, dim) divergence-free velocities
            """
            coords_req = coords.requires_grad_(True)

            if self.dim == 2:
                psi = self.psi_net(coords_req).squeeze(-1)
                # v_x = ∂ψ/∂y, v_y = -∂ψ/∂x
                grads = torch.autograd.grad(
                    psi.sum(), coords_req, create_graph=True
                )[0]
                v_x = grads[:, 1]
                v_y = -grads[:, 0]
                return torch.stack([v_x, v_y], dim=-1)
            else:
                A = self.A_net(coords_req)  # (N, 3) vector potential
                # v = ∇ × A
                grad_A = []
                for i in range(3):
                    g = torch.autograd.grad(
                        A[:, i].sum(), coords_req, create_graph=True, retain_graph=True
                    )[0]
                    grad_A.append(g)

                # curl: v_x = ∂Az/∂y - ∂Ay/∂z, etc.
                v_x = grad_A[2][:, 1] - grad_A[1][:, 2]
                v_y = grad_A[0][:, 2] - grad_A[2][:, 0]
                v_z = grad_A[1][:, 0] - grad_A[0][:, 1]
                return torch.stack([v_x, v_y, v_z], dim=-1)

        def check_divergence(self, coords: torch.Tensor) -> torch.Tensor:
            """Compute divergence ∇·v at given coordinates (should be ~0)."""
            coords_req = coords.requires_grad_(True)
            v = self.forward(coords_req)
            div = torch.zeros(coords.shape[0], device=coords.device)
            for d in range(self.dim):
                g = torch.autograd.grad(
                    v[:, d].sum(), coords_req, retain_graph=True
                )[0]
                div = div + g[:, d]
            return div


    # ==================================================================
    # Conservative Training Wrapper
    # ==================================================================

    class ConservativeLoss(nn.Module):
        """Combined loss with conservation constraint penalties.

        Parameters
        ----------
        energy_weight : float
            Weight for energy conservation loss.
        momentum_weight : float
            Weight for momentum conservation loss.
        divergence_weight : float
            Weight for divergence-free constraint.
        """

        def __init__(
            self,
            energy_weight: float = 1.0,
            momentum_weight: float = 1.0,
            divergence_weight: float = 0.5,
        ):
            super().__init__()
            self.energy_weight = energy_weight
            self.momentum_weight = momentum_weight
            self.divergence_weight = divergence_weight

        def energy_loss(
            self,
            model: EnergyConservingNN,
            states: torch.Tensor,
            dt: float = 0.01,
        ) -> torch.Tensor:
            """Penalty for energy drift."""
            E_before = model.get_energy(states)
            dx = model(states)
            states_after = states + dt * dx
            E_after = model.get_energy(states_after)
            return (E_after - E_before).pow(2).mean()

        def momentum_loss(
            self,
            model: MomentumConservingNN,
            positions: torch.Tensor,
            features: torch.Tensor,
        ) -> torch.Tensor:
            """Penalty for momentum non-conservation."""
            forces, _ = model(positions, features)
            total_force = forces.sum(dim=0)
            return (total_force ** 2).sum()

        def divergence_loss(
            self,
            model: DivergenceFreeNet,
            coords: torch.Tensor,
        ) -> torch.Tensor:
            """Numerical divergence diagnostic (no training gradient).
            
            The curl/stream-function construction is analytically
            divergence-free; this diagnostic checks floating-point evaluation.
            """
            div = model.check_divergence(coords)
            return (div ** 2).mean().detach()


    class ConservativeTrainer:
        """Trainer for conservative neural networks.

        Parameters
        ----------
        model : nn.Module
            Any conservative NN model.
        loss_fn : ConservativeLoss
        lr : float
        """

        def __init__(
            self,
            model: nn.Module,
            loss_fn: Optional[ConservativeLoss] = None,
            lr: float = 1e-3,
        ):
            self.model = model
            self.loss_fn = loss_fn or ConservativeLoss()
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        def fit_hamiltonian(
            self,
            q_data: np.ndarray,
            p_data: np.ndarray,
            dq_data: np.ndarray,
            dp_data: np.ndarray,
            epochs: int = 200,
            batch_size: int = 64,
            verbose: bool = True,
        ) -> Dict[str, Any]:
            """Train HamiltonianNN on phase-space trajectory data."""
            q_t = torch.tensor(q_data, dtype=torch.float32)
            p_t = torch.tensor(p_data, dtype=torch.float32)
            dq_t = torch.tensor(dq_data, dtype=torch.float32)
            dp_t = torch.tensor(dp_data, dtype=torch.float32)

            n = len(q_t)
            history = {"train_loss": []}

            for epoch in range(epochs):
                self.model.train()
                perm = torch.randperm(n)
                epoch_loss = 0.0
                n_batches = 0

                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    idx = perm[start:end]

                    self.optimizer.zero_grad()
                    dq_pred, dp_pred = self.model(q_t[idx], p_t[idx])
                    loss = F.mse_loss(dq_pred, dq_t[idx]) + F.mse_loss(dp_pred, dp_t[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                epoch_loss /= max(n_batches, 1)
                history["train_loss"].append(epoch_loss)

                if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                    print(f"Epoch {epoch:3d} | loss={epoch_loss:.6f}")

            return history

        def fit_energy(
            self,
            state_data: np.ndarray,
            energy_data: np.ndarray,
            epochs: int = 200,
            batch_size: int = 64,
            verbose: bool = True,
        ) -> Dict[str, Any]:
            """Train EnergyConservingNN on state-energy pairs."""
            states = torch.tensor(state_data, dtype=torch.float32)
            energies = torch.tensor(energy_data, dtype=torch.float32)

            n = len(states)
            history = {"train_loss": []}

            for epoch in range(epochs):
                self.model.train()
                perm = torch.randperm(n)
                epoch_loss = 0.0
                n_batches = 0

                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    idx = perm[start:end]

                    self.optimizer.zero_grad()

                    # Energy prediction loss
                    E_pred = self.model.get_energy(states[idx])
                    data_loss = F.mse_loss(E_pred, energies[idx])

                    # Conservation loss
                    conservation_loss = self.loss_fn.energy_loss(
                        self.model, states[idx]
                    ) if hasattr(self.model, 'get_energy') else torch.tensor(0.0)

                    loss = data_loss + 0.1 * conservation_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                epoch_loss /= max(n_batches, 1)
                history["train_loss"].append(epoch_loss)

                if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                    print(f"Epoch {epoch:3d} | loss={epoch_loss:.6f}")

            return history

else:
    class HamiltonianNN:
        def __init__(self, *a, **kw):
            _require_torch()

    class LagrangianNN:
        def __init__(self, *a, **kw):
            _require_torch()

    class EnergyConservingNN:
        def __init__(self, *a, **kw):
            _require_torch()

    class MomentumConservingNN:
        def __init__(self, *a, **kw):
            _require_torch()

    class DivergenceFreeNet:
        def __init__(self, *a, **kw):
            _require_torch()

    class ConservativeLoss:
        def __init__(self, *a, **kw):
            _require_torch()

    class ConservativeTrainer:
        def __init__(self, *a, **kw):
            _require_torch()
