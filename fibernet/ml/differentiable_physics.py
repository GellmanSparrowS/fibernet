"""
Differentiable Physics Simulation for FiberNet.

Transforms fiber network mechanics into differentiable computations,
enabling end-to-end gradient-based optimization from structure parameters
to mechanical properties.

Implements:
- DifferentiableSpringNetwork: Differentiable spring/beam network solver
- DifferentiableFEA: Lightweight differentiable finite element analysis
- PhysicsOptimizer: Gradient-based structure optimization
- DifferentiableMaterialModel: Learnable constitutive law

Features
--------
- Backpropagation through simulation (structure → mechanics → loss)
- Automatic differentiation via PyTorch autograd
- Initial-configuration linear elastic mechanics (infinitesimal displacement/rotation)
- Supports truss/beam elements with axial + bending stiffness
- Gradient-based topology and sizing optimization
- Compatible with StructureGraph input

References
----------
- Article section 5: "Differentiable physics simulations transform
  traditional FEA into differentiable computational graphs"
- Degrave et al., "A Differentiable Physics Engine for Deep Learning
  in Robotics" (Frontiers in Neurorobotics, 2019)
- Werling et al., "Fast and Feature-Complete Differentiable Physics
  Engine for Articulated Rigid-Body Dynamics" (RSS 2021)

Examples
--------
>>> from fibernet.ml.differentiable_physics import DifferentiableSpringNetwork
>>> sim = DifferentiableSpringNetwork(n_nodes=10, youngs_modulus=1e9)
>>> # Set design variables (cross-section radii)
>>> radii = torch.ones(n_edges, requires_grad=True) * 0.01
>>> displacement, stress = sim.solve(edge_index, node_pos, radii, forces)
>>> loss = (displacement[target_nodes] - target_disp).pow(2).sum()
>>> loss.backward()  # Gradients flow through simulation!
>>> # Optimize radii to minimize displacement
>>> optimizer = torch.optim.Adam([radii], lr=0.01)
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

    def _edge_length(d: torch.Tensor) -> torch.Tensor:
        """True geometric length, never a dimensionful epsilon in the norm."""
        length = torch.linalg.vector_norm(d)
        if not bool(torch.isfinite(length)) or bool(length <= 0):
            raise ValueError("edge length must be finite, positive and representable")
        return length


    def _validate_index_rows(edge_index, node_pos, radii, fixed_nodes=None):
        """Bind connectivity, radius and fixed-node arrays to physical rows."""
        if not isinstance(node_pos, torch.Tensor) or node_pos.ndim != 2:
            raise ValueError("node_pos must be a two-dimensional tensor")
        n = node_pos.shape[0]
        if (not isinstance(edge_index, torch.Tensor) or edge_index.ndim != 2
                or edge_index.shape[0] != 2 or edge_index.shape[1] == 0
                or edge_index.dtype not in (torch.int32, torch.int64)):
            raise ValueError("edge_index must be a nonempty (2, n_edges) integer row tensor")
        if bool((edge_index < 0).any()) or bool((edge_index >= n).any()):
            raise ValueError("edge_index endpoints must be node rows in [0, n_nodes)")
        if (not isinstance(radii, torch.Tensor) or radii.ndim != 1
                or radii.numel() != edge_index.shape[1]):
            raise ValueError("radii must contain exactly one value per edge")
        if fixed_nodes is not None:
            if (not isinstance(fixed_nodes, torch.Tensor) or fixed_nodes.ndim != 1
                    or fixed_nodes.dtype not in (torch.int32, torch.int64)):
                raise ValueError("fixed_nodes must be a one-dimensional integer row tensor")
            if bool((fixed_nodes < 0).any()) or bool((fixed_nodes >= n).any()):
                raise ValueError("fixed_nodes must be node rows in [0, n_nodes), not graph IDs")


    def _mechanical_inputs(node_pos, radii, forces, dim, beam=False):
        if (node_pos.ndim != 2 or node_pos.shape[1] != dim or
                node_pos.dtype not in (torch.float32, torch.float64)):
            raise ValueError(f"expected floating node_pos of shape (n_nodes, {dim})")
        if not bool(torch.isfinite(node_pos).all()):
            raise ValueError("node_pos must be finite")
        radii = radii.to(node_pos)
        forces = forces.to(node_pos)
        if radii.ndim != 1 or not bool(torch.isfinite(radii).all()) or bool((radii <= 0).any()):
            raise ValueError("radii must be finite and positive")
        allowed = (2, 3) if beam else (dim,)
        if (forces.ndim != 2 or forces.shape[0] != node_pos.shape[0] or
                forces.shape[1] not in allowed or not bool(torch.isfinite(forces).all())):
            raise ValueError("forces must match the model dimension and be finite")
        return radii, forces


    def _physical_solve(K: torch.Tensor, f: torch.Tensor, *, damping=0.,
                        allow_unloaded_coordinate_null=False) -> torch.Tensor:
        """Diagonal congruence scaling, then solve the constrained equations.

        A singular free mode is not silently deleted by a pseudoinverse.
        A truss may have exactly zero coordinate rows with exactly zero load;
        their arbitrary displacement is defined as zero (no strain energy).
        All other unresolved modes are refused.
        """
        if K.shape[0] == 0:
            return f
        if not bool(torch.isfinite(K).all()) or not bool(torch.isfinite(f).all()):
            raise ValueError("nonfinite stiffness or force")
        diagonal = K.diagonal()
        if bool((diagonal < 0).any()):
            raise ValueError("negative diagonal in constrained physical stiffness")
        active = diagonal > 0
        if bool((~active).any()):
            if (not allow_unloaded_coordinate_null or bool((K[~active] != 0).any())
                    or bool((f[~active] != 0).any())):
                raise ValueError("unsupported unloaded or loaded singular stiffness mode")
            if not bool(active.any()):
                # No stiffness or load: every coordinate is free and the
                # zero displacement representative has zero strain.
                return f * 0
            inner = _physical_solve(K[active][:, active], f[active], damping=damping)
            return f.new_zeros(f.shape).masked_scatter(active, inner)

        # S = D K D, with D = 1/sqrt(K_ii), removes the artificial
        # comparison between translational and rotational DOF magnitudes.
        D = diagonal.rsqrt()
        S = (D[:, None] * K) * D[None, :]
        rhs = D * f
        if not bool(torch.isfinite(S).all()) or not bool(torch.isfinite(rhs).all()):
            raise ValueError("scaled stiffness or force is not representable")
        eps = torch.finfo(K.dtype).eps
        # A rank check independent of the load prevents artificial damping
        # from making an unsupported stiffness mechanism look resolvable.
        with torch.no_grad():
            eig = torch.linalg.eigvalsh(S.detach())
            if (not bool(torch.isfinite(eig).all()) or
                    bool(eig[0] <= 10 * S.shape[0] * eps * eig[-1])):
                raise ValueError("constrained stiffness has unresolved modes; use a supported model or higher precision")

        # Only trusses with explicitly supplied damping can reach this path.
        # The physical (unregularized) residual must still be satisfied.
        operator = S + torch.diag(damping * D.square()) if damping else S
        z = torch.linalg.solve(operator, rhs)
        u = D * z
        physical_residual = S @ z - rhs
        # Use scaled equations, rather than an unscaled residual dominated
        # by the stiffest units. The documented solution is not a least-
        # squares fit to incompatible prescribed boundary conditions.
        floor = torch.finfo(K.dtype).tiny
        residual_scale = torch.linalg.vector_norm(rhs).clamp_min(floor)
        tolerance = max(1e-9, 64 * eps)
        if (not bool(torch.isfinite(u).all()) or
                bool(torch.linalg.vector_norm(physical_residual) > tolerance * residual_scale)):
            raise ValueError("physical equilibrium unresolved in constrained stiffness solve")
        return u

    # ==================================================================
    # Differentiable Spring/Truss Network
    # ==================================================================

    class DifferentiableSpringNetwork(nn.Module):
        """Differentiable spring/truss network solver.

        Solves static equilibrium for a network of spring/truss elements
        using the direct stiffness method, fully differentiable. Stiffness and
        axial strain are based on the supplied reference geometry, not updated
        deformed geometry. This is not a finite-rotation solver.

        Parameters
        ----------
        youngs_modulus : float
            Material Young's modulus E (Pa).
        dim : int
            Spatial dimension (2 or 3).
        solver : str
            "direct" (solve Ku=f) or "iterative" (conjugate gradient).
        damping : float
            Explicit translational regularization; defaults to zero. A
            nonzero value is accepted only if the unregularized physical
            equilibrium residual remains resolved.

        Examples
        --------
        >>> sim = DifferentiableSpringNetwork(youngs_modulus=1e9)
        >>> # Define 2D truss: 4 nodes, 4 edges
        >>> node_pos = torch.tensor([[0,0],[1,0],[1,1],[0,1]], dtype=torch.float32)
        >>> edge_index = torch.tensor([[0,1],[1,2],[2,3],[3,0]], dtype=torch.long)
        >>> radii = torch.ones(4, requires_grad=True) * 0.01
        >>> forces = torch.zeros(4, 2)
        >>> forces[1] = torch.tensor([100.0, 0.0])  # apply force at node 1
        >>> fixed_nodes = torch.tensor([0, 3])
        >>> u, sigma = sim.solve(edge_index, node_pos, radii, forces, fixed_nodes)
        """

        def __init__(
            self,
            youngs_modulus: float = 1e9,
            dim: int = 2,
            solver: str = "direct",
            damping: float = 0.,
        ):
            super().__init__()
            self.E = youngs_modulus
            if dim not in (2, 3):
                raise ValueError("spring dimension must be 2 or 3")
            self.dim = dim
            self.solver = solver
            self.damping = damping

        def compute_element_stiffness(
            self,
            pos_i: torch.Tensor,
            pos_j: torch.Tensor,
            area: torch.Tensor,
        ) -> torch.Tensor:
            """Compute 2D truss element stiffness matrix (4x4).

            Parameters
            ----------
            pos_i, pos_j : (dim,) node positions
            area : scalar, cross-section area

            Returns
            -------
            (2*dim, 2*dim) element stiffness matrix
            """
            d = pos_j - pos_i
            L = _edge_length(d)
            c = d / L  # direction cosines

            # Axial stiffness k = EA/L
            k = self.E * area / L

            # Outer product for direction coupling
            cc = torch.outer(c, c)  # (dim, dim)

            # Element stiffness in global coords (block form)
            # K_e = k * [cc, -cc; -cc, cc]
            K = pos_i.new_zeros(2 * self.dim, 2 * self.dim)
            K[:self.dim, :self.dim] = k * cc
            K[:self.dim, self.dim:] = -k * cc
            K[self.dim:, :self.dim] = -k * cc
            K[self.dim:, self.dim:] = k * cc

            return K

        def assemble_global_stiffness(
            self,
            edge_index: torch.Tensor,
            node_pos: torch.Tensor,
            radii: torch.Tensor,
        ) -> torch.Tensor:
            """Assemble global stiffness matrix K.

            Parameters
            ----------
            edge_index : (2, n_edges) edge connectivity
            node_pos : (n_nodes, dim) node positions
            radii : (n_edges,) element radii (for area = πr²)

            Returns
            -------
            (n_nodes*dim, n_nodes*dim) global stiffness matrix
            """
            if node_pos.ndim != 2 or node_pos.shape[1] != self.dim:
                raise ValueError("node_pos dimension does not match spring model")
            radii = radii.to(node_pos)
            n_nodes = node_pos.shape[0]
            n_dof = n_nodes * self.dim
            K = node_pos.new_zeros(n_dof, n_dof)

            areas = math.pi * radii ** 2

            for e in range(edge_index.shape[1]):
                i = edge_index[0, e].item()
                j = edge_index[1, e].item()

                K_e = self.compute_element_stiffness(
                    node_pos[i], node_pos[j], areas[e]
                )

                # Scatter into global matrix
                dof_i = list(range(i * self.dim, (i + 1) * self.dim))
                dof_j = list(range(j * self.dim, (j + 1) * self.dim))
                dofs = dof_i + dof_j

                for a in range(2 * self.dim):
                    for b in range(2 * self.dim):
                        K[dofs[a], dofs[b]] = K[dofs[a], dofs[b]] + K_e[a, b]

            return K

        def solve(
            self,
            edge_index: torch.Tensor,
            node_pos: torch.Tensor,
            radii: torch.Tensor,
            forces: torch.Tensor,
            fixed_nodes: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Solve Ku = f with boundary conditions.

            Parameters
            ----------
            edge_index : (2, n_edges)
            node_pos : (n_nodes, dim)
            radii : (n_edges,) element radii
            forces : (n_nodes, dim) external forces
            fixed_nodes : (n_fixed,) indices of fixed nodes

            Returns
            -------
            displacements : (n_nodes, dim) nodal displacements
            stresses : (n_edges,) signed cross-section-average axial stress (N/A)
            """
            _validate_index_rows(edge_index, node_pos, radii, fixed_nodes)
            radii, forces = _mechanical_inputs(node_pos, radii, forces, self.dim)
            n_nodes = node_pos.shape[0]
            n_dof = n_nodes * self.dim

            K = self.assemble_global_stiffness(edge_index, node_pos, radii)

            if not math.isfinite(self.damping) or self.damping < 0:
                raise ValueError("damping must be finite and nonnegative")

            # Flatten forces
            f = forces.flatten()

            # Apply boundary conditions (fix specified nodes)
            if fixed_nodes is not None and len(fixed_nodes) > 0:
                fixed_dofs = []
                for fn in fixed_nodes:
                    fn_val = fn.item() if hasattr(fn, 'item') else fn
                    for d in range(self.dim):
                        fixed_dofs.append(fn_val * self.dim + d)

                free_dofs = sorted(set(range(n_dof)) - set(fixed_dofs))
                K_free = K[free_dofs][:, free_dofs]
                f_free = f[free_dofs]

                u_free = _physical_solve(K_free, f_free, damping=self.damping,
                                         allow_unloaded_coordinate_null=True)

                u = node_pos.new_zeros(n_dof)
                for idx, dof in enumerate(free_dofs):
                    u[dof] = u_free[idx]
            else:
                u = _physical_solve(K, f, damping=self.damping,
                                    allow_unloaded_coordinate_null=True)

            displacements = u.reshape(n_nodes, self.dim)

            # Compute element stresses
            areas = math.pi * radii ** 2
            stresses = []
            for e in range(edge_index.shape[1]):
                i = edge_index[0, e].item()
                j = edge_index[1, e].item()
                d = node_pos[j] - node_pos[i]
                L = _edge_length(d)
                direction = d / L
                # Axial strain = (u_j - u_i) · direction / L
                du = displacements[j] - displacements[i]
                strain = (du * direction).sum() / L
                stress = self.E * strain
                stresses.append(stress)

            stresses = torch.stack(stresses)

            return displacements, stresses

        def compliance(self, displacements: torch.Tensor,
                       forces: torch.Tensor) -> torch.Tensor:
            """Compute structural compliance C = f^T u (to minimize)."""
            return (forces.to(displacements).flatten() * displacements.flatten()).sum()


    class DifferentiableBeamNetwork(nn.Module):
        """Differentiable Euler-Bernoulli beam network solver.

        Extends spring/truss with bending stiffness for more realistic
        fiber network mechanics. Uses initial-configuration linear elastic
        stiffness and infinitesimal rotations, not a geometrically nonlinear
        or finite-rotation formulation. Bending enters stiffness but is not
        included in the returned axial stress.

        Parameters
        ----------
        youngs_modulus : float
            Young's modulus E.
        dim : int
            Must be 2 for beam elements.
        include_bending : bool
            Must be True. Use the spring model for axial-only elements.
        damping : float
            Must be zero; mixed translational/rotational diagonal damping
            does not represent a physical elastic stiffness.
        """

        def __init__(
            self,
            youngs_modulus: float = 1e9,
            dim: int = 2,
            include_bending: bool = True,
            damping: float = 0.,
        ):
            super().__init__()
            self.E = youngs_modulus
            if dim != 2:
                raise ValueError("differentiable beam model supports only 2D geometry")
            self.dim = dim
            self.include_bending = include_bending
            self.damping = damping

        def solve(
            self,
            edge_index: torch.Tensor,
            node_pos: torch.Tensor,
            radii: torch.Tensor,
            forces: torch.Tensor,
            fixed_nodes: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """Solve beam network with axial + bending DOFs.

            Parameters
            ----------
            edge_index : (2, n_edges)
            node_pos : (n_nodes, 2)
            radii : (n_edges,) element radii
            forces : (n_nodes, 2) or (n_nodes, 3) if including moments
            fixed_nodes : fixed node indices

            Returns
            -------
            displacements : (n_nodes, 3) [ux, uy, theta]
            stresses : (n_edges,) signed cross-section-average axial stress (N/A),
                excluding bending stress
            """
            _validate_index_rows(edge_index, node_pos, radii, fixed_nodes)
            radii, forces = _mechanical_inputs(node_pos, radii, forces, 2, beam=True)
            if not self.include_bending:
                raise ValueError("use DifferentiableSpringNetwork for an axial-only model")
            if self.damping != 0:
                raise ValueError("beam damping adds artificial mixed-unit stiffness; use damping=0")
            n_nodes = node_pos.shape[0]
            # 3 DOFs per node: ux, uy, theta (rotation)
            n_dof = n_nodes * 3

            K = node_pos.new_zeros(n_dof, n_dof)

            areas = math.pi * radii ** 2
            I_vals = math.pi * radii ** 4 / 4  # second moment of area

            for e in range(edge_index.shape[1]):
                i = edge_index[0, e].item()
                j = edge_index[1, e].item()
                d = node_pos[j] - node_pos[i]
                L = _edge_length(d)
                c = d / L
                cx, cy = c[0], c[1]

                A = areas[e]
                I_val = I_vals[e]

                # Axial stiffness terms
                EA_L = self.E * A / L
                EI_L = self.E * I_val / L
                EI_L2 = self.E * I_val / (L ** 2)
                EI_L3 = self.E * I_val / (L ** 3)

                # Simplified 6x6 beam element stiffness (local → global)
                # For 2D: DOFs are [ux_i, uy_i, theta_i, ux_j, uy_j, theta_j]
                k_local = node_pos.new_zeros(6, 6)

                # Axial terms
                k_local[0, 0] = EA_L
                k_local[0, 3] = -EA_L
                k_local[3, 0] = -EA_L
                k_local[3, 3] = EA_L

                # Bending terms (Euler-Bernoulli)
                k_local[1, 1] = 12 * EI_L3
                k_local[1, 2] = 6 * EI_L2
                k_local[1, 4] = -12 * EI_L3
                k_local[1, 5] = 6 * EI_L2

                k_local[2, 1] = 6 * EI_L2
                k_local[2, 2] = 4 * EI_L
                k_local[2, 4] = -6 * EI_L2
                k_local[2, 5] = 2 * EI_L

                k_local[4, 1] = -12 * EI_L3
                k_local[4, 2] = -6 * EI_L2
                k_local[4, 4] = 12 * EI_L3
                k_local[4, 5] = -6 * EI_L2

                k_local[5, 1] = 6 * EI_L2
                k_local[5, 2] = 2 * EI_L
                k_local[5, 4] = -6 * EI_L2
                k_local[5, 5] = 4 * EI_L

                # Rotation matrix (local to global)
                T = node_pos.new_zeros(6, 6)
                T[0, 0] = cx; T[0, 1] = cy
                T[1, 0] = -cy; T[1, 1] = cx
                T[2, 2] = 1.0
                T[3, 3] = cx; T[3, 4] = cy
                T[4, 3] = -cy; T[4, 4] = cx
                T[5, 5] = 1.0

                K_e = T.t() @ k_local @ T

                # Assemble
                dofs_i = [i * 3, i * 3 + 1, i * 3 + 2]
                dofs_j = [j * 3, j * 3 + 1, j * 3 + 2]
                dofs = dofs_i + dofs_j
                for a in range(6):
                    for b in range(6):
                        K[dofs[a], dofs[b]] = K[dofs[a], dofs[b]] + K_e[a, b]

            # Flatten forces (pad to 3 DOFs if needed)
            if forces.shape[1] == 2:
                f = node_pos.new_zeros(n_dof)
                for n in range(n_nodes):
                    f[n * 3] = forces[n, 0]
                    f[n * 3 + 1] = forces[n, 1]
            else:
                f = forces.flatten()

            # Boundary conditions
            if fixed_nodes is not None and len(fixed_nodes) > 0:
                fixed_dofs = []
                for fn in fixed_nodes:
                    fn_val = fn.item() if hasattr(fn, 'item') else fn
                    fixed_dofs.extend([fn_val * 3, fn_val * 3 + 1, fn_val * 3 + 2])
                free_dofs = sorted(set(range(n_dof)) - set(fixed_dofs))
                K_free = K[free_dofs][:, free_dofs]
                f_free = f[free_dofs]
                u_free = _physical_solve(K_free, f_free)
                u = node_pos.new_zeros(n_dof)
                for idx, dof in enumerate(free_dofs):
                    u[dof] = u_free[idx]
            else:
                u = _physical_solve(K, f)

            displacements = u.reshape(n_nodes, 3)

            # Element stresses
            stresses = []
            for e in range(edge_index.shape[1]):
                i_node = edge_index[0, e].item()
                j_node = edge_index[1, e].item()
                d = node_pos[j_node] - node_pos[i_node]
                L = _edge_length(d)
                direction = d / L
                du = displacements[j_node, :2] - displacements[i_node, :2]
                axial_strain = (du * direction).sum() / L
                stress = self.E * axial_strain
                stresses.append(stress)

            return displacements, torch.stack(stresses)


    # ==================================================================
    # Differentiable FEA Wrapper
    # ==================================================================

    class DifferentiableFEA(nn.Module):
        """High-level differentiable FEA wrapper for structure optimization.

        Wraps DifferentiableSpringNetwork or DifferentiableBeamNetwork
        with convenient interface for topology/sizing optimization. Both solvers
        use initial-configuration linear stiffness; neither performs finite
        rotations or geometrically nonlinear equilibrium.

        Parameters
        ----------
        youngs_modulus : float
            Material Young's modulus.
        element_type : str
            "spring" or "beam".
        include_bending : bool
            Must be True for beam elements. Use spring for axial-only mechanics.
        dim : int
            Spatial dimension, 2 or 3 for springs and 2 for beams.
        """

        def __init__(
            self,
            youngs_modulus: float = 1e9,
            element_type: str = "beam",
            include_bending: bool = True,
            dim: int = 2,
        ):
            super().__init__()
            self.youngs_modulus = youngs_modulus
            self.element_type = element_type

            if element_type == "beam":
                self.solver = DifferentiableBeamNetwork(
                    youngs_modulus=youngs_modulus,
                    include_bending=include_bending,
                    dim=dim,
                )
            elif element_type == "spring":
                self.solver = DifferentiableSpringNetwork(
                    youngs_modulus=youngs_modulus,
                    dim=dim,
                )
            else:
                raise ValueError("element_type must be spring or beam")

        def forward(
            self,
            edge_index: torch.Tensor,
            node_pos: torch.Tensor,
            radii: torch.Tensor,
            forces: torch.Tensor,
            fixed_nodes: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            """Run differentiable FEA and return results dict.

            Returns
            -------
            dict with keys:
                - displacements: (n_nodes, dim)
                - stresses: (n_edges,) signed cross-section-average axial stress
                - compliance: scalar
                - max_abs_axial_stress: scalar, max(abs(stresses))
                - max_stress: legacy alias of max_abs_axial_stress, not the
                  maximum outer-fiber normal stress (bending is excluded)
                - volume: scalar
            """
            u, sigma = self.solver.solve(edge_index, node_pos, radii, forces, fixed_nodes)
            compliance = self.solver.compliance(u, forces) if hasattr(self.solver, 'compliance') else (forces.to(u).flatten() * u[:, :forces.shape[1]].flatten()).sum()

            volumes = math.pi * radii.to(node_pos) ** 2 * self._edge_lengths(edge_index, node_pos)

            max_abs_axial_stress = sigma.abs().max()
            return {
                "displacements": u,
                "stresses": sigma,
                "compliance": compliance,
                "max_stress": max_abs_axial_stress,
                "max_abs_axial_stress": max_abs_axial_stress,
                "volume": volumes.sum(),
            }

        def _edge_lengths(self, edge_index: torch.Tensor, node_pos: torch.Tensor) -> torch.Tensor:
            lengths = []
            for e in range(edge_index.shape[1]):
                i = edge_index[0, e].item()
                j = edge_index[1, e].item()
                d = node_pos[j] - node_pos[i]
                lengths.append(_edge_length(d))
            return torch.stack(lengths)

        @classmethod
        def from_structure_graph(cls, g, youngs_modulus=1e9, element_type="beam"):
            """Create a model preserving graph dimension and sorted node IDs.

            A 3D graph is supported by the spring solver, never silently
            projected to the planar beam solver. Node rows follow sorted IDs;
            edge columns retain the input graph edge order.
            For example, map a fixed graph ID with
            {nid: row for row, nid in enumerate(sorted(g.nodes))}[fixed_id].
            Reference coordinates use float64 to retain StructureGraph geometry
            even when short rods are far from the coordinate origin.
            """
            node_ids = sorted(g.nodes.keys())
            node_map = {nid: i for i, nid in enumerate(node_ids)}
            dim = g.dimension
            if element_type == "beam" and dim != 2:
                raise ValueError("3D graph requires a 3D spring model; the differentiable beam model is 2D")
            raw = [g.nodes[nid].position for nid in node_ids]
            if dim == 2 and raw and any(pos[2] != raw[0][2] for pos in raw):
                raise ValueError("2D graph contains nonplanar heights; explicit projection is required")
            positions = [pos[:dim].tolist() for pos in raw]
            node_pos = torch.tensor(positions, dtype=torch.float64).reshape(len(node_ids), dim)

            src, dst = [], []
            for edge in g.edges.values():
                src.append(node_map[edge.node_i])
                dst.append(node_map[edge.node_j])
            edge_index = torch.tensor([src, dst], dtype=torch.long)

            return cls(youngs_modulus=youngs_modulus, element_type=element_type, dim=dim), node_pos, edge_index


    # ==================================================================
    # Physics-Based Structure Optimizer
    # ==================================================================

    class PhysicsOptimizer:
        """Gradient-based optimizer for structure design using differentiable physics.

        Optimizes cross-section radii (and optionally node positions) to minimize
        compliance or maximum absolute cross-section-average axial stress
        subject to volume constraints. The stress objective does not include
        bending normal stress.

        Parameters
        ----------
        fea : DifferentiableFEA
            Differentiable FEA solver.
        lr : float
            Learning rate.
        volume_constraint : float or None
            Hard upper bound on total reference fiber volume (None = unconstrained).
        penalty_weight : float
            Retained for API compatibility; hard feasibility is enforced by
            projection rather than a penalty.
        """

        def __init__(
            self,
            fea: DifferentiableFEA,
            lr: float = 0.01,
            volume_constraint: Optional[float] = None,
            penalty_weight: float = 1.0,
        ):
            self.fea = fea
            self.lr = lr
            self.volume_constraint = volume_constraint
            self.penalty_weight = penalty_weight

        def optimize(
            self,
            edge_index: torch.Tensor,
            node_pos: torch.Tensor,
            initial_radii: torch.Tensor,
            forces: torch.Tensor,
            fixed_nodes: Optional[torch.Tensor] = None,
            n_iterations: int = 100,
            min_radius: float = 0.001,
            max_radius: float = 0.1,
            objective: str = "compliance",
            verbose: bool = True,
        ) -> Dict[str, Any]:
            """Run topology/sizing optimization.

            Parameters
            ----------
            objective : str
                "compliance" (minimize compliance) or
                "stress" (minimize maximum absolute cross-section-average
                axial stress, excluding bending). Historical history["max_stress"]
                records this axial measure, not maximum normal stress.

            Returns
            -------
            dict with optimized radii, history, etc.
            """
            _validate_index_rows(edge_index, node_pos, initial_radii, fixed_nodes)
            radii = initial_radii.clone().requires_grad_(True)
            budget = self.volume_constraint
            if budget is not None:
                if (not math.isfinite(budget) or budget <= 0 or
                        not math.isfinite(min_radius) or not math.isfinite(max_radius) or
                        not 0 < min_radius <= max_radius):
                    raise ValueError("invalid volume budget or radius bounds")
                with torch.no_grad():
                    lengths = self.fea._edge_lengths(edge_index, node_pos).detach()
                    if (radii.ndim != 1 or radii.numel() != lengths.numel() or
                            not bool(torch.isfinite(radii).all())):
                        raise ValueError("initial radii must be finite and match edges")
                    lower = torch.full_like(radii, min_radius)
                    upper = torch.full_like(radii, max_radius)
                    if (not bool((lower > 0).all()) or not bool(torch.isfinite(upper).all())):
                        raise ValueError("radius bounds are not representable")

                def volume(values):
                    return (math.pi * values.to(node_pos) ** 2 * lengths).sum().item()

                with torch.no_grad():
                    minimum_volume = volume(lower)
                    if not math.isfinite(minimum_volume) or minimum_volume > budget:
                        raise ValueError("volume budget is infeasible at the minimum radius")

                def enforce_volume():
                    # Shrink radii along a feasible monotonic path toward their
                    # common lower bound. Bisection uses the actual rounded
                    # volume, so a tight budget cannot become an overshoot.
                    with torch.no_grad():
                        radii.clamp_(min_radius, max_radius)
                        current_volume = volume(radii)
                        if not math.isfinite(current_volume):
                            raise ValueError("nonfinite candidate volume")
                        if current_volume <= budget:
                            return
                        span = radii - lower
                        feasible = lower
                        a, b = 0., 1.
                        for _ in range(53 if radii.dtype == torch.float64 else 24):
                            mid = (a + b) / 2
                            candidate = (lower + mid * span).clamp(min_radius, max_radius)
                            if volume(candidate) <= budget:
                                a, feasible = mid, candidate
                            else:
                                b = mid
                        radii.copy_(feasible)

                enforce_volume()

            optimizer = torch.optim.Adam([radii], lr=self.lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_iterations, eta_min=1e-4
            )

            history = {"objective": [], "volume": [], "max_stress": []}

            for it in range(n_iterations):
                optimizer.zero_grad()
                result = self.fea(edge_index, node_pos, radii, forces, fixed_nodes)

                if objective == "compliance":
                    obj = result["compliance"]
                else:
                    obj = result["max_stress"]

                obj.backward()
                optimizer.step()
                scheduler.step()

                # Clamp radii
                with torch.no_grad():
                    radii.clamp_(min_radius, max_radius)

                if budget is not None:
                    enforce_volume()
                    # Record the actual feasible post-step design rather
                    # than its previous (potentially different) design.
                    with torch.no_grad():
                        result = self.fea(edge_index, node_pos, radii, forces, fixed_nodes)
                        obj = result["compliance"] if objective == "compliance" else result["max_stress"]

                history["objective"].append(obj.item())
                history["volume"].append(result["volume"].item())
                history["max_stress"].append(result["max_stress"].item())

                if verbose and (it % max(n_iterations // 10, 1) == 0 or it == n_iterations - 1):
                    print(f"Iter {it:3d} | obj={obj.item():.6f} | "
                          f"vol={result['volume'].item():.4f} | "
                          f"max_abs_axial_stress={result['max_stress'].item():.2f}")

            final_result = self.fea(edge_index, node_pos, radii.detach(), forces, fixed_nodes)
            if budget is not None:
                final_volume = final_result["volume"].item()
                if (not math.isfinite(final_volume) or final_volume > budget or
                        bool((radii < lower).any()) or bool((radii > upper).any())):
                    raise ValueError("final design violates the hard volume or radius bounds")
            return {
                "optimized_radii": radii.detach(),
                "history": history,
                "final_result": final_result,
            }


    # ==================================================================
    # Differentiable Material Model
    # ==================================================================

    class DifferentiableMaterialModel(nn.Module):
        """Learnable differentiable constitutive law.

        Maps strain to stress using a neural network, trained to satisfy
        physical constraints (monotonicity, positive tangent modulus).

        Parameters
        ----------
        hidden : list of int
            Hidden layer sizes.
        ensure_monotonic : bool
            Enforce monotonic stress-strain via positive weights.
        """

        def __init__(self, hidden: Optional[List[int]] = None, ensure_monotonic: bool = False):
            super().__init__()
            if hidden is None:
                hidden = [32, 16]
            self.ensure_monotonic = ensure_monotonic

            layers = []
            prev = 1  # strain input
            for h in hidden:
                layers.append(nn.Linear(prev, h))
                if ensure_monotonic:
                    layers.append(nn.Softplus())
                else:
                    layers.append(nn.GELU())
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)

            if ensure_monotonic:
                self._enforce_positive_weights()

        def _enforce_positive_weights(self):
            """Ensure all linear layer weights are positive for monotonicity."""
            with torch.no_grad():
                for layer in self.net:
                    if isinstance(layer, nn.Linear):
                        layer.weight.abs_()
                        layer.bias.zero_()

        def forward(self, strain: torch.Tensor) -> torch.Tensor:
            """Map strain → stress.

            Parameters
            ----------
            strain : (N,) or (N, 1) strain values

            Returns
            -------
            (N,) stress values
            """
            if strain.dim() == 1:
                strain = strain.unsqueeze(-1)
            stress = self.net(strain).squeeze(-1)
            return stress

        def tangent_modulus(self, strain: torch.Tensor) -> torch.Tensor:
            """Compute dσ/dε (tangent modulus) via autograd.

            Parameters
            ----------
            strain : (N,) strain values

            Returns
            -------
            (N,) tangent modulus values
            """
            s = strain.detach().requires_grad_(True)
            sigma = self.forward(s)
            dsigma = torch.autograd.grad(
                sigma.sum(), s, create_graph=True
            )[0]
            return dsigma

        def fit(
            self,
            strain_data: np.ndarray,
            stress_data: np.ndarray,
            epochs: int = 200,
            lr: float = 1e-3,
            verbose: bool = True,
        ) -> Dict[str, Any]:
            """Train material model on experimental data.

            Parameters
            ----------
            strain_data, stress_data : 1D arrays
            epochs : int
            lr : float

            Returns
            -------
            dict with training history
            """
            optimizer = torch.optim.Adam(self.parameters(), lr=lr)
            strain_t = torch.tensor(strain_data, dtype=torch.float32)
            stress_t = torch.tensor(stress_data, dtype=torch.float32)

            history = {"train_loss": []}
            for epoch in range(epochs):
                optimizer.zero_grad()
                pred = self.forward(strain_t)
                loss = F.mse_loss(pred, stress_t)

                # Optional: monotonicity penalty
                if self.ensure_monotonic:
                    tangent = self.tangent_modulus(strain_t)
                    mono_penalty = F.relu(-tangent).mean()
                    loss = loss + 10.0 * mono_penalty

                loss.backward()
                optimizer.step()

                if self.ensure_monotonic:
                    self._enforce_positive_weights()

                history["train_loss"].append(loss.item())

                if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                    print(f"Epoch {epoch:3d} | loss={loss.item():.6f}")

            return history

else:
    class DifferentiableSpringNetwork:
        def __init__(self, *a, **kw):
            _require_torch()

    class DifferentiableBeamNetwork:
        def __init__(self, *a, **kw):
            _require_torch()

    class DifferentiableFEA:
        def __init__(self, *a, **kw):
            _require_torch()

    class PhysicsOptimizer:
        def __init__(self, *a, **kw):
            _require_torch()

    class DifferentiableMaterialModel:
        def __init__(self, *a, **kw):
            _require_torch()
