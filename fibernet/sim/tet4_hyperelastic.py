# SPDX-License-Identifier: MIT
"""Optional compressible hyperelastic equilibrium on straight P1 tetrahedra."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Union

import numpy as np

from fibernet.io.tet4_meshio import Tet4Bundle, _float64, _integer, _row_count
from fibernet.sim.tet4 import (
    _LENGTH_TO_M, _check_rigid_modes, _loads_and_constraints, _validate_static_mesh,
)

__all__ = ['HyperelasticTet4Result', 'solve_hyperelastic_tet4']
_MAX_POINTS = 6000
_MAX_TETS = 30000
_MIN_J = 0.1
_MIN_GENT_MARGIN = 0.012


@dataclass(frozen=True)
class HyperelasticTet4Result:
    """Detached SI arrays in the original stable node/cell-ID row order."""
    node_ids: np.ndarray
    cell_ids: np.ndarray
    displacement_m: np.ndarray
    reaction_N: np.ndarray
    strain_energy_J: float
    external_work_trapezoid_J: float
    jacobian_by_cell: np.ndarray
    first_piola_Pa_by_cell: np.ndarray
    accepted_steps: int
    rejected_steps: int
    max_relative_free_residual: float


def _readonly(a):
    a = np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


_MAX_SEGMENT_GUARD_DEPTH = 8
_MAX_SEGMENT_GUARD_WORK = 96_000


def _interval_product(a, b, c, d):
    products = np.stack((a*c,a*d,b*c,b*d))
    return np.nextafter(np.min(products,axis=0),-np.inf), np.nextafter(np.max(products,axis=0),np.inf)


def _interval_det_lower(lo, hi):
    """Outward-rounded determinant of interval endpoint matrices."""
    value = np.zeros(len(lo))
    points = lo is hi
    for j, k, l, positive in ((0,1,2,True),(1,2,0,True),(2,0,1,True),
                               (0,2,1,False),(1,0,2,False),(2,1,0,False)):
        if points:
            # Exact represented endpoints need only a signed two-product
            # enclosure, not the four products for two interval operands.
            product = lo[:,0,j]*lo[:,1,k]
            scalar = lo[:,2,l] if positive else -lo[:,2,l]
            product = np.nextafter(product,np.where(scalar>=0,-np.inf,np.inf))
            term = np.nextafter(product*scalar,-np.inf)
        else:
            u, v = _interval_product(lo[:,0,j],hi[:,0,j],lo[:,1,k],hi[:,1,k])
            u, v = _interval_product(u,v,lo[:,2,l],hi[:,2,l])
            term = u if positive else -v
        value = np.nextafter(value+term,-np.inf)
    return value


def _interval_segment_unresolved(al, ah, bl, bh, gent_m):
    # Propagate actual floating-point enclosures on refined endpoint F,
    # including roundoff from the new midpoint arithmetic.
    points = al is ah and bl is bh
    lower = np.minimum(_interval_det_lower(al,ah),_interval_det_lower(bl,bh))
    for source_l,source_h,other_l,other_h in ((al,ah,bl,bh),(bl,bh,al,ah)):
        total = np.zeros(len(al))
        for k in range(3):
            lo = source_l.copy()
            lo[:,:,k] = other_l[:,:,k]
            if points:
                hi = lo
            else:
                hi = source_h.copy()
                hi[:,:,k] = other_h[:,:,k]
            total = np.nextafter(total+_interval_det_lower(lo,hi),-np.inf)
        lower = np.minimum(lower,np.nextafter(total/3.0,-np.inf))
    if not np.isfinite(lower).all():
        raise ArithmeticError('unresolved Jacobian between accepted increments')
    unsafe = lower <= _MIN_J
    active = np.isfinite(gent_m) & ~unsafe
    gent = np.zeros(len(al),dtype=bool)
    if np.any(active):
        def norm_upper(lo, hi):
            size = np.maximum(np.abs(lo[active]),np.abs(hi[active])).reshape(-1,9)
            square = np.nextafter(size*size,np.inf)
            upper = np.zeros(len(size))
            for k in range(9):
                upper = np.nextafter(upper+square[:,k],np.inf)
            return upper
        # Same Gent enclosure: Imax*Jlower^(-2/3) < 3+qcap.
        # Compare positive cubes instead to avoid an unbounded pow rounding.
        I = np.maximum(norm_upper(al,ah),norm_upper(bl,bh))
        J = lower[active]
        cap_factor = np.nextafter(1.0-_MIN_GENT_MARGIN,-np.inf)
        cap = np.nextafter(cap_factor*gent_m[active],-np.inf)
        right = np.nextafter(3+cap,-np.inf)
        I3 = np.nextafter(np.nextafter(I*I,np.inf)*I,np.inf)
        J2 = np.nextafter(J*J,-np.inf)
        rhs = np.nextafter(np.nextafter(np.nextafter(right*right,-np.inf)*right,-np.inf)*J2,-np.inf)
        if not np.isfinite([I3,rhs]).all():
            raise ArithmeticError('unresolved Gent domain between accepted increments')
        gent[active] = I3 >= rhs
    return unsafe | gent, bool(np.any(unsafe))


def _verify_segment_domain(fa, fb, gent_m):
    """Certify the straight interpolation or reject without a state.

    Bisection sharpens the same bounds only for unresolved cells and does
    not evaluate extra nonlinear equilibrium states.
    """
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        # Initial F arrays are the exact represented endpoint coordinates.
        # A rounded LU determinant is not an admissible fast certificate
        # at a strict physical threshold, even on an otherwise easy cell.
        unresolved,jacobian = _interval_segment_unresolved(fa,fa,fb,fb,gent_m)
        if not np.any(unresolved):
            return
        al,bl,gent_m = fa[unresolved],fb[unresolved],gent_m[unresolved]
        ah,bh = al,bl
        work = 0
        for _ in range(_MAX_SEGMENT_GUARD_DEPTH):
            count = 2*len(al)
            if work+count > _MAX_SEGMENT_GUARD_WORK:
                break
            work += count
            ml = np.nextafter(np.nextafter(al+bl,-np.inf)*0.5,-np.inf)
            mh = np.nextafter(np.nextafter(ah+bh,np.inf)*0.5,np.inf)
            al,ah,bl,bh = (np.concatenate((al,ml)),np.concatenate((ah,mh)),
                            np.concatenate((ml,bl)),np.concatenate((mh,bh)))
            gent_m = np.tile(gent_m,2)
            unresolved,jacobian = _interval_segment_unresolved(al,ah,bl,bh,gent_m)
            if not np.any(unresolved):
                return
            al,ah,bl,bh,gent_m = (al[unresolved],ah[unresolved],bl[unresolved],
                                  bh[unresolved],gent_m[unresolved])
    term = 'Jacobian' if jacobian else 'Gent domain'
    raise ArithmeticError(f'unresolved {term} between accepted increments')


def solve_hyperelastic_tet4(
    bundle: Tet4Bundle,
    *,
    forces_by_id: Mapping[int, Union[Sequence[float], np.ndarray]],
    fixed_dofs_by_id: Mapping[int, Sequence[str]],
    prescribed_displacements_m_by_id: Optional[Mapping[int, Mapping[str, float]]] = None,
    gent_jm_by_material_id: Optional[Mapping[int, float]] = None,
    load_steps: int = 12,
) -> HyperelasticTet4Result:
    """Find a static equilibrium along a proportional nodal load ramp.

    E (Pa) and nu are read from isotropic bundle materials. Omit a material ID
    from the dimensionless Gent Jm map to use compressible Neo-Hookean there.
    Forces are fixed in the global Cartesian frame (N); prescribed node
    displacements are in metres regardless of the bundle geometry unit.

    Uses straight P1 tets and admits 0.1 <= K/mu <= 10. No near-incompressible,
    contact, follower-force or stability model is provided. Failed nonlinear
    increments are reduced within a fixed budget; failure returns no state.
    """
    if not isinstance(bundle, Tet4Bundle):
        raise TypeError('expected a Tet4Bundle')
    if _row_count(bundle.points, 'points') > _MAX_POINTS or _row_count(bundle.tetrahedra, 'tetrahedra') > _MAX_TETS:
        raise ValueError('hyperelastic Tet4 mesh budget exceeded')
    m = _validate_static_mesh(bundle)
    if not isinstance(load_steps, int) or isinstance(load_steps, bool) or (not 1 <= load_steps <= 128):
        raise ValueError('invalid load_steps')
    target, fixed, held = _loads_and_constraints(m, forces_by_id, fixed_dofs_by_id, prescribed_displacements_m_by_id)
    _check_rigid_modes(m, fixed)
    a = {} if gent_jm_by_material_id is None else gent_jm_by_material_id
    if not isinstance(a, Mapping) or len(a) > len(m.materials):
        raise ValueError('Gent Jm must map material IDs')
    gent = {}
    for key, v in a.items():
        key = _integer(key, 'Gent material ID')
        v = _float64(v, 'Gent Jm')
        if key not in m.materials or key in gent or (not 0.02 <= v <= 1000):
            raise ValueError('invalid Gent material ID or Jm outside [.02,1000]')
        gent[key] = v
    mids = sorted(m.materials)
    if len(mids) > 32:
        raise ValueError('hyperelastic Tet4 material count budget exceeded')
    E = np.array([m.materials[k]['young_modulus_pa'] for k in mids])
    nu = np.array([m.materials[k]['poisson_ratio'] for k in mids])
    ratio = 2 * (1 + nu) / (3 * (1 - 2 * nu))
    if not np.all((ratio >= 0.1) & (ratio <= 10)) or E.min() / E.max() < 1e-05:
        raise ValueError('unsupported compressibility or material contrast for hyperelastic P1 Tet4')
    es = float(E.max())
    mu = E / es / (2 * (1 + nu))
    K = mu * ratio
    G = np.array([gent.get(k, np.inf) for k in mids])
    is_g = np.isfinite(G)
    midrow = {k: i for i, k in enumerate(mids)}
    tags = np.array([midrow[int(x)] for x in m.material_ids])
    unit = _LENGTH_TO_M[m.length_unit]
    raw = m.points - m.points[0]
    span = float(np.max(np.abs(raw)))
    ell = span * unit
    fscale = es * ell * ell
    wscale = fscale * ell
    if not np.all(np.isfinite([ell, fscale, wscale])) or min(ell, fscale, wscale) < np.finfo(float).tiny:
        raise ValueError('invalid SI normalization')
    x = raw / span
    t = np.array(m.tetrahedra, dtype=np.int64)
    B = np.stack([x[t[:, i]] - x[t[:, 0]] for i in (1, 2, 3)], axis=2)
    det = np.linalg.det(B)
    if not np.all(np.isfinite(det)) or np.min(np.abs(det)) < 1e-12 or np.max(np.linalg.cond(B)) > 10000.0:
        raise ValueError('ill-scaled or poor-quality reference Tet4')
    vol = np.abs(det) / 6
    grad = np.empty((len(t), 4, 3))
    grad[:, 1:] = np.linalg.inv(B)
    grad[:, 0] = -grad[:, 1:].sum(axis=1)
    target = target / fscale
    held = np.zeros_like(target) if held is None else held.reshape(-1, 3) / ell
    if not np.all(np.isfinite([target, held])) or np.max(np.abs(target)) > 1 or np.max(np.abs(held)) > 2:
        raise ValueError('normalized load outside admitted range')
    magnitude = max(np.max(np.abs(target)), np.max(np.abs(held)))
    if 0 < magnitude < 1e-08:
        raise ValueError('normalized load below the admitted resolution')
    try:
        import ngsolve as ng
        from ngsolve.nonlinearsolvers import NewtonSolver
        from netgen.meshing import Mesh, MeshPoint, Element3D
        from netgen.csg import Pnt
    except (ImportError, OSError) as e:
        raise ImportError(
            'solve_hyperelastic_tet4 requires optional NGSolve/Netgen (tested with ngsolve==6.2.2608)'
        ) from e
    native = Mesh(dim=3)
    pts = [native.Add(MeshPoint(Pnt(*p))) for p in x]
    for i in range(len(mids)):
        native.SetMaterial(i + 1, 'mat' + str(i))
    for q, tag, d in zip(t, tags, det):
        # Netgen uses the negative reference vertex orientation.
        q = q if d < 0 else q[[1, 0, 2, 3]]
        native.Add(Element3D(int(tag) + 1, [pts[int(i)] for i in q]))
    mesh = ng.Mesh(native)
    space = ng.H1(mesh, order=1) ** 3
    vertices = list(mesh.vertices)
    if any((v.nr != i or not np.array_equal(np.asarray(tuple(v.point)), x[i]) for i, v in enumerate(vertices))):
        raise RuntimeError('unexpected native Tet4 vertex numbering or geometry')
    ids = np.array([list(space.GetDofNrs(v)) for v in vertices])
    if ids.shape != x.shape or sorted(ids.ravel()) != list(range(space.ndof)) or mesh.ne != len(t):
        raise RuntimeError('unexpected native Tet4 node mapping')
    free = ng.BitArray(space.ndof)
    free.Set()
    for dof in ids[fixed]:
        free[int(dof)] = False
    u = ng.GridFunction(space)
    uv = u.vec.FV().NumPy()
    f = ng.Id(3) + ng.Grad(space.TrialFunction())
    j = ng.Det(f)
    # Clamp only trial evaluation. The independent domain checks exclude
    # these continuations from any accepted state or reported response.
    safej = ng.IfPos(j - _MIN_J, j, _MIN_J)
    q = ng.InnerProduct(f, f) * safej ** (-2.0 / 3.0) - 3
    mc = mesh.MaterialCF({'mat' + str(i): float(v) for i, v in enumerate(mu)})
    kc = mesh.MaterialCF({'mat' + str(i): float(v) for i, v in enumerate(K)})
    gm = mesh.MaterialCF({'mat' + str(i): float(G[i]) if is_g[i] else 1.0 for i in range(len(mids))})
    mask = mesh.MaterialCF({'mat' + str(i): float(is_g[i]) for i in range(len(mids))})
    lock = 1 - q / gm
    safe_lock = ng.IfPos(lock - _MIN_GENT_MARGIN, lock, _MIN_GENT_MARGIN)
    gent_energy = ng.IfPos(lock - _MIN_GENT_MARGIN, -0.5 * mc * gm * ng.log(safe_lock), 10000.0)
    we = ng.IfPos(mask - 0.5, gent_energy, 0.5 * mc * q)
    w = ng.IfPos(j - _MIN_J, we + 0.5 * kc * (j - 1) ** 2, 10000.0)
    a = ng.BilinearForm(space)
    a += ng.Variation(w * ng.dx)
    rhs = SimpleNamespace(vec=u.vec.CreateVector())
    rhsv = rhs.vec.FV().NumPy()

    class Potential:
        # Native Newton subtracts rhs from the gradient, but its line search
        # calls Energy separately. Both must see the same total potential.

        def __getattr__(self, key):
            return getattr(a, key)

        def Energy(self, v):
            return a.Energy(v) - ng.InnerProduct(rhs.vec, v)
    newton = None if fixed.all() else NewtonSolver(Potential(), u, rhs=rhs, freedofs=free, inverse='umfpack')
    rvec = u.vec.CreateVector()

    def verify(fields=False):
        un = uv[ids]
        F = np.eye(3) + np.einsum('eia,eib->eab', un[t], grad)
        J = np.linalg.det(F)
        if not np.all(np.isfinite(J)) or np.min(J) <= _MIN_J:
            raise ArithmeticError('unresolved positive Jacobian margin')
        s = J ** (-2 / 3)
        I = np.sum(F ** 2, axis=(1, 2))
        Q = I * s - 3.0
        g = G[tags]
        mask = is_g[tags]
        z = np.ones_like(s)
        z[mask] = 1 - Q[mask] / g[mask]
        if not np.all(np.isfinite(z)) or np.min(z) <= _MIN_GENT_MARGIN:
            raise ArithmeticError('unresolved Gent locking margin')
        if not fields:
            return
        lam = mu[tags] * s / z
        FinvT = np.linalg.inv(F).transpose(0, 2, 1)
        P = lam[:, None, None] * (F - I[:, None, None] * FinvT / 3) + (K[tags] * (J - 1) * J)[:, None, None] * FinvT
        W = 0.5 * mu[tags] * Q
        W[mask] = -0.5 * mu[tags][mask] * g[mask] * np.log1p(-Q[mask] / g[mask])
        W += 0.5 * K[tags] * (J - 1) ** 2
        hn = np.zeros_like(target)
        np.add.at(hn, t, np.einsum('eab,eib,e->eia', P, grad, vol))
        a.Apply(u.vec, rvec)
        r = rvec.FV().NumPy()[ids]
        pe = float(W @ vol)
        ne = a.Energy(u.vec)
        ref = max(np.linalg.norm(hn), np.linalg.norm(r), np.linalg.norm(rhsv), 1e-12)
        if (not np.all(np.isfinite([hn, r])) or np.linalg.norm(r - hn) > 5e-9 * ref + 1e-14
                or abs(pe - ne) > 5e-9 * abs(pe) + 1e-14):
            raise ArithmeticError('native variation and independent cell energy/force disagree')
        return (pe, r, J, P)

    def segment_ok(old):
        fa = np.eye(3) + np.einsum('eia,eib->eab', old[ids][t], grad)
        fb = np.eye(3) + np.einsum('eia,eib->eab', uv[ids][t], grad)
        _verify_segment_domain(fa,fb,G[tags])

    def trial(lam):
        uv[ids[fixed]] = lam * held[fixed]
        rhsv[ids] = lam * target
        verify()
        status = 0
        if newton is not None:
            status, _ = newton.Solve(
                maxit=28, maxerr=2e-11, linesearch=True, printing=False, callback=lambda *_: verify(),
            )
        W, r, J, P = verify(True)
        eq = r - lam * target
        ref = max(np.linalg.norm(r), lam * np.linalg.norm(target), 1e-12)
        residual = float(np.linalg.norm(eq[~fixed]))
        if status or residual > 3e-07 * ref + 1e-14:
            raise ArithmeticError('nonlinear free residual did not converge')
        # Angular momentum uses current, not reference coordinates.
        load = lam * target + np.where(fixed, eq, 0.0)
        force_error = np.linalg.norm(load.sum(axis=0))
        moment_error = np.linalg.norm(np.cross(x + uv[ids], load).sum(axis=0))
        if max(force_error, moment_error) > 2e-6 * max(ref, np.linalg.norm(load), 1e-12) + 1e-14:
            raise ArithmeticError('global force or moment balance did not converge')
        return (W, np.where(fixed, eq, 0.0), J, P, residual / ref)
    uv[:] = 0.0
    rhsv[:] = 0.0
    steps = list(np.linspace(0.0, 1.0, load_steps + 1)[1:][::-1])
    accepted = rejected = 0
    lam0 = 0.0
    work = 0.0
    maxres = 0.0
    old = np.zeros_like(uv)
    r0 = np.zeros_like(target)
    while steps:
        lam = steps.pop()
        try:
            W, r, J, P, res = trial(lam)
            segment_ok(old)
        except (ArithmeticError, RuntimeError) as e:
            # Restore the last accepted state and dead load before retrying.
            uv[:] = old
            rhsv[ids] = lam0 * target
            rejected += 1
            if rejected > 12 or lam - lam0 < 1 / (load_steps * 128):
                raise RuntimeError('guarded hyperelastic ramp did not converge; no state returned') from e
            steps.extend([lam, 0.5 * (lam + lam0)])
            continue
        work += 0.5 * (
            np.sum((lam + lam0) * target * (uv[ids] - old[ids]))
            + np.sum((r + r0) * (lam - lam0) * held)
        )
        old = uv.copy()
        r0 = r
        lam0 = lam
        accepted += 1
        maxres = max(maxres, res)
    um = uv[ids] * ell
    rn = r * fscale
    pp = P * es
    wj = W * wscale
    ww = work * wscale
    if not all((np.all(np.isfinite(y)) for y in [um, rn, pp, wj, ww])):
        raise ArithmeticError('nonfinite SI recovery')
    return HyperelasticTet4Result(
        node_ids=_readonly(m.node_ids), cell_ids=_readonly(m.cell_ids),
        displacement_m=_readonly(um), reaction_N=_readonly(rn),
        strain_energy_J=float(wj), external_work_trapezoid_J=float(ww),
        jacobian_by_cell=_readonly(J), first_piola_Pa_by_cell=_readonly(pp),
        accepted_steps=accepted, rejected_steps=rejected, max_relative_free_residual=maxres,
    )
