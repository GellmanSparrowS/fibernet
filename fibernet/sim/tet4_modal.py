"""Bounded linear modal analysis on a restrained conforming Tet4 solid."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh

from . import tet4 as core

__all__ = ['Tet4ModalResult', 'solve_modal_tet4']


@dataclass(frozen=True)
class Tet4ModalResult:
    """Ascending frequencies, with shape (mode, node, xyz) eigenvectors.

    Eigenvectors are normalized to unit modal mass, with held components
    zero. Their signs and bases within repeated eigenspaces are not physical
    amplitudes or unique vibration trajectories.
    """

    node_ids: tuple
    frequencies_hz: np.ndarray
    modes: np.ndarray
    total_mass_kg: float
    relative_residuals: np.ndarray
    mass_orthogonality_error: float


def _density_table(mesh, values):
    if not isinstance(values, Mapping) or len(values) != len(mesh.materials):
        raise ValueError('density_kg_per_m3_by_material must specify each material ID')
    out = {}
    for key, value in values.items():
        mid = core._integer(key, 'material ID')
        density = core._float64(value, 'density in kg/m³')
        if mid not in mesh.materials or mid in out or density <= 0.:
            raise ValueError('density must be positive and specified once for each material ID')
        out[mid] = density
    return out


def _consistent_mass(mesh, density):
    tets = mesh.tetrahedra
    x = mesh.points * core._LENGTH_TO_M[mesh.length_unit]
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        p = x[tets]
        volume = np.abs(np.linalg.det(p[:, 1:] - p[:, :1])) / 6.
        mass = volume * np.fromiter((density[int(i)] for i in mesh.material_ids),
                                   dtype=np.float64, count=len(tets))
        if not np.isfinite(mass).all() or np.any(mass <= 0.):
            raise ValueError('could not represent positive tetrahedral mass in SI units')
        total = math.fsum(mass)
        local = (mass[:, None, None] / 20.) * (np.ones((4, 4)) + np.eye(4))
        if not np.isfinite(total) or np.any(local <= 0.):
            raise ValueError('could not represent the total or consistent tetrahedral mass')
        row = np.broadcast_to(tets[:, :, None], local.shape)
        col = np.broadcast_to(tets[:, None, :], local.shape)
        scalar = sparse.coo_matrix((local.ravel(), (row.ravel(), col.ravel())),
                                   shape=(len(x), len(x))).tocsr()
        scalar = .5 * scalar + .5 * scalar.T
        if not np.isfinite(scalar.data).all():
            raise ValueError('assembled consistent mass is outside supported range')
        if not math.isclose(float(scalar.sum()), total, rel_tol=1e-12):
            raise ValueError('tetrahedral consistent mass does not conserve total mass')
    return sparse.kron(scalar, sparse.eye(3), format='csr'), total


def solve_modal_tet4(bundle, *, fixed_dofs_by_id, density_kg_per_m3_by_material,
                     mode_count=6, solver='banded') -> Tet4ModalResult:
    """Solve for the lowest restrained 3D elastic vibration modes on a Tet4Bundle.

    Nodal Cartesian restraints use stable IDs and must remove rigid motion of
    each solid. Density is in kg/m³ and independent of the elastic material
    table. Uses small-strain isotropic stiffness with a consistent mass matrix.
    Version one does not admit free-free, damping, prestress, or buckling.
    The default banded solver retains its existing limits. The optional
    ``amg-cg`` solver requires the ``solid-iterative`` extra and admits one
    restrained, face-connected solid with at most 8,000 nodes and 30,000
    tetrahedra. It reduces peak memory on some meshes, not necessarily runtime.
    Both solvers return at most 24 modes.
    """
    count = core._integer(mode_count, 'mode_count')
    if not 1 <= count <= 24:
        raise ValueError('mode_count must be in 1..24')
    if not isinstance(solver, str) or solver not in ('banded', 'amg-cg'):
        raise ValueError('Tet4 modal solver must be banded or amg-cg')
    if solver == 'amg-cg':
        if not isinstance(bundle, core.Tet4Bundle):
            raise TypeError('expected a Tet4Bundle')
        if (core._row_count(bundle.points, 'points') > 8_000 or
                core._row_count(bundle.tetrahedra, 'tetrahedra') > 30_000):
            raise ValueError('iterative Tet4 modal mesh limits')
        mesh, parents = core._owned_amg_mesh(bundle)
    else:
        mesh = core._validate_static_mesh(bundle)
    density = _density_table(mesh, density_kg_per_m3_by_material)
    rows = {int(i): j for j, i in enumerate(mesh.node_ids)}
    fixed = core._fixed_axes(rows, fixed_dofs_by_id)
    if solver == 'banded':
        plan = core._static_topology_plan(mesh, fixed)
        free = plan.free
    else:
        free = np.flatnonzero(~fixed.ravel())
    if count >= len(free):
        raise ValueError('mode_count must be less than the number of free Cartesian DOFs')

    try:
        with np.errstate(divide='raise', over='raise', invalid='raise'):
            if solver == 'amg-cg':
                plan, K, iterative = core._assemble_amg_system(mesh, fixed, parents)
                ks, Khat, knorm, _, _, factor = core._prepare_fixed_solve(
                    K, plan, iterative_factor=iterative,
                )
                calls = 0

                def bounded_inverse(rhs):
                    nonlocal calls
                    calls += 1
                    if calls > 192:
                        raise ValueError('iterative Tet4 modal inverse budget exceeded')
                    answer = factor(rhs)
                    scale = float(np.max(np.abs(rhs), initial=0.))
                    residual = float(np.max(np.abs(Khat @ answer - rhs), initial=0.))
                    if not math.isfinite(residual) or residual > 1e-8 * scale:
                        raise ValueError('iterative Tet4 modal inverse failed residual check')
                    return answer

                inverse = bounded_inverse
            else:
                K = core._assemble(mesh)
                ks, Khat, knorm, _, _, inverse = core._prepare_fixed_solve(K, plan)
            M, total = _consistent_mass(mesh, density)
            Mr = M[free, :][:, free]
            ms = float(np.max(Mr.diagonal()))
            core._check_normal_or_zero(ms, 'free mass scale')
            if ms <= 0.:
                raise ValueError('free mass scale must be positive')
            Mhat = Mr / ms
            if np.any(Mhat.diagonal() <= 0.) or not np.isfinite(Mhat.data).all():
                raise ValueError('normalized free mass is outside supported range')
            inv = LinearOperator(Khat.shape, matvec=inverse, dtype=np.float64)
            v0 = np.random.default_rng(2404).standard_normal(len(free))
            vals, vectors = eigsh(Khat, k=count, M=Mhat, sigma=0., which='LM',
                                  OPinv=inv, tol=1e-11, maxiter=1200, v0=v0)
            order = np.argsort(vals)
            vals, vectors = vals[order], vectors[:, order]
            if not np.isfinite(vals).all() or np.any(vals <= 0.):
                raise ValueError('modal solve did not return positive elastic eigenvalues')
            mv = Mhat @ vectors
            ratio = np.max(np.abs(Khat @ vectors - mv * vals), axis=0)
            mnorm = float(np.asarray(abs(Mhat).sum(axis=1)).max(initial=0.))
            residual = ratio / ((knorm + vals * mnorm) * np.max(np.abs(vectors), axis=0))
            gram_error = float(np.max(np.abs(vectors.T @ mv - np.eye(count))))
            if (not np.isfinite(residual).all() or np.max(residual) > 1e-9
                    or not 0. <= gram_error <= 1e-8):
                raise ValueError('tetrahedral modes failed residual or mass normalization checks')
            hz = (math.sqrt(ks) / math.sqrt(ms)) * (np.sqrt(vals) / (2 * math.pi))
            full = np.zeros((len(mesh.node_ids) * 3, count), dtype=np.float64)
            full[free, :] = vectors / math.sqrt(ms)
            if not np.isfinite(full).all() or not np.isfinite(hz).all() or np.any(hz <= 0.):
                raise ValueError('could not represent physical modal outputs')
    except (FloatingPointError, OverflowError, ArpackError) as exc:
        raise ValueError('Tet4 mode solve did not converge within supported numerical range') from exc

    modes = full.T.copy().reshape(count, len(mesh.node_ids), 3)
    for value in (modes, hz, residual):
        value.setflags(write=False)
    return Tet4ModalResult(tuple(map(int, mesh.node_ids)), hz, modes, total, residual, gram_error)
