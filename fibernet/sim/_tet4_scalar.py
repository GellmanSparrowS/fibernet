"""Shared scalar Tet4 geometry and bounded linear-system primitives."""
from inspect import signature

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import cg

from fibernet.sim import tet4 as core

_CG_RTOL_NAME = 'rtol' if 'rtol' in signature(cg).parameters else 'tol'
CG_RELATIVE_TOLERANCE = 1e-11
_CG_MAX_ITERATIONS = 2500


def equilibrated_cg(m, rhs, *, purpose):
    """Diagonal equilibration and bounded CG for the symmetric Dirichlet operator."""
    diagonal = m.diagonal()
    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0.):
        raise ValueError(f'invalid {purpose} Dirichlet diagonal')
    d = 1. / np.sqrt(diagonal)
    D = diags(d)
    eq = (D @ m @ D).tocsr()
    eq_rhs = d * rhs
    if not np.isfinite(eq.data).all() or not np.isfinite(eq_rhs).all():
        raise ValueError(f'nonfinite equilibrated {purpose} system')
    it = 0

    def tick(_):
        nonlocal it
        it += 1

    x, status = cg(eq, eq_rhs, atol=0., maxiter=_CG_MAX_ITERATIONS, callback=tick,
                   **{_CG_RTOL_NAME: CG_RELATIVE_TOLERANCE})
    if status or not np.isfinite(x).all():
        raise ValueError(f'bounded {purpose} conjugate-gradient solve did not converge')
    return d*x, it


CELL_BATCH_SIZE = 8192
MIN_CELL_VOLUME_M3 = 1e-24
MAX_CELL_VOLUME_M3 = 1.0
MAX_GRADIENT_PER_M = 1e12


def checked_geometry_row(x, cell, row, *, purpose):
    g, volume = core._shape_gradients_and_volume_m(x, cell, row)
    if (not MIN_CELL_VOLUME_M3 <= volume <= MAX_CELL_VOLUME_M3
            or not np.isfinite(g).all() or np.max(abs(g)) > MAX_GRADIENT_PER_M):
        raise ValueError(f'{purpose} cell outside volume/gradient envelope')
    return g, volume


def batched_geometry(x, cells, *, batch_size, checked_row, scalar_volume_power=False):
    """Compute gradients and volumes in blocks; keep scalar cutoffs at the margins."""
    gradients = np.empty((len(cells), 4, 3))
    volume = np.empty(len(cells))
    approach = 1e-10
    for start in range(0, len(cells), batch_size):
        sl = slice(start, start + batch_size)
        tet = cells[sl]
        d = (x[tet[:, 1:]] - x[tet[:, :1]]).transpose(0, 2, 1)
        scale = np.abs(d).max(axis=(1, 2))
        if not np.all(np.isfinite(scale) & (scale > 0.)):
            row = start + int(np.flatnonzero(~(np.isfinite(scale) & (scale > 0.)))[0])
            raise ValueError(f'Tet4 row {row}: invalid geometry after conversion to m')
        with np.errstate(over='ignore', divide='ignore', invalid='ignore', under='ignore'):
            normalized = d / scale[:, None, None]
            try:
                trial = np.linalg.inv(normalized)
            except np.linalg.LinAlgError:
                trial = None
            if trial is not None:
                # If R = AB - I and ||R||_F < 1, then
                # cond_2(A) <= ||A||_F ||B||_F / (1 - ||R||_F).
                # Accept only a bound far below the condition cutoff and
                # with a small residual, leaving ample room for rounding.
                # Uncertified cells use the original SVD and scalar checks.
                correction = normalized @ trial - np.eye(3)
                residual_sq = np.einsum('nij,nij->n', correction, correction)
                matrix_sq = np.einsum('nij,nij->n', normalized, normalized)
                inverse_sq = np.einsum('nij,nij->n', trial, trial)
                certified = (residual_sq < 1e-20) & (matrix_sq * inverse_sq < 64.0**2)
            else:
                certified = np.zeros(len(normalized), dtype=bool)
            ordinary = certified.copy()
            uncertified = np.flatnonzero(~certified)
            if len(uncertified):
                conditions = np.linalg.cond(normalized[uncertified])
                ordinary[uncertified] = np.isfinite(conditions) & (conditions <= 1e8)
            regular = np.flatnonzero(ordinary)
            grads = gradients[sl]
            vols = volume[sl]
            verts = normalized[regular]
            batch_inverse = np.linalg.inv(verts) if trial is None else trial[regular]
            inverse = batch_inverse / scale[regular, None, None]
            grads[regular, 1:] = inverse
            grads[regular, 0] = -inverse.sum(axis=1)
            regular_scale = scale[regular]
            if scalar_volume_power:
                # The direct heat solver's scalar cube defines the exact
                # cell-volume bits used by the Joule transfer contract.
                scale_cubed = np.fromiter((item**3 for item in regular_scale),
                                          dtype=np.float64, count=len(regular))
            else:
                scale_cubed = regular_scale**3
            vols[regular] = np.abs(np.linalg.det(verts)) * scale_cubed / 6.
            abs_g = np.abs(grads[regular]).max(axis=(1, 2))
            # At or outside a numerical boundary, defer to the original
            # scalar evaluation. That preserves its exact admission rule.
            near_boundary = (
                ~np.isfinite(vols[regular]) | ~np.isfinite(abs_g)
                | (vols[regular] <= MIN_CELL_VOLUME_M3 * (1. + approach))
                | (vols[regular] >= MAX_CELL_VOLUME_M3 * (1. - approach))
                | (abs_g >= MAX_GRADIENT_PER_M * (1. - approach)))
            ordinary[regular[near_boundary]] = False
        for i in np.flatnonzero(~ordinary):
            grads[i], vols[i] = checked_row(x, tet[i], start + int(i))
    return gradients, volume
