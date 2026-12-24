"""Bounded scalar or anisotropic DC conduction on an owned Tet4 mesh."""
from collections.abc import Mapping
from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

from fibernet.io.tet4_meshio import Tet4Bundle, _validate
from fibernet.sim import tet4 as core
from fibernet.sim._tet4_scalar import (
    CELL_BATCH_SIZE, CG_RELATIVE_TOLERANCE, batched_geometry, checked_geometry_row, equilibrated_cg,
)

__all__ = ['Tet4DCResult', 'Tet4TerminalDCResult', 'solve_dc_tet4', 'solve_terminal_dc_tet4', 'solve_terminal_dc_tet4_cases']

def _locked(array):
    return np.frombuffer(array.tobytes(),dtype=array.dtype).reshape(array.shape)


def _table(data, keys, low, high, name, complete=False):
    if not isinstance(data, Mapping) or len(data)>len(keys):
        raise ValueError(f'expected bounded {name} mapping')
    out={}
    for j,(key,value) in enumerate(data.items()):
        key=core._integer(key,name)
        value=core._float64(value,name)
        if j>=len(keys) or key not in keys or key in out or not low<=value<=high:
            raise ValueError(f'invalid {name} ID or value')
        out[key]=value
    if complete and set(out)!=keys:
        raise ValueError(f'missing {name} IDs')
    return out


def _conductivity_table(data, keys):
    """Preserve scalar admission; explicit SPD tensors use the global axes."""
    name='DC conductivity'
    if not isinstance(data, Mapping) or len(data)>len(keys):
        raise ValueError(f'expected bounded {name} mapping')
    out={}
    for j,(key,value) in enumerate(data.items()):
        key=core._integer(key,name)
        if j>=len(keys) or key not in keys or key in out:
            raise ValueError(f'invalid {name} ID or value')
        if isinstance(value,(list,tuple,np.ndarray)):
            core._unmasked_field(value,name)
            try:
                raw=np.asarray(value,dtype=object)
            except (TypeError,ValueError) as exc:
                raise ValueError('DC conductivity tensor must be a real 3x3 array') from exc
            if raw.shape!=(3,3):
                raise ValueError('DC conductivity tensor must be a real 3x3 array')
            c=np.asarray([core._float64(v,name) for v in raw.flat]).reshape(3,3)
            if not np.array_equal(c,c.T):
                raise ValueError('DC conductivity tensor must be exactly symmetric')
            core._check_normal_or_zero(c,name)
            scale=float(np.max(abs(c)))
            if not 0.<scale<=1e6:
                raise ValueError('DC conductivity tensor outside admitted scale')
            eig=np.linalg.eigvalsh(c/scale)
            if not (eig[0]>1e-10*eig[-1] and eig[0]*scale>=1e-6
                    and eig[-1]*scale<=1e6):
                raise ValueError('DC conductivity tensor must be resolved positive definite with eigenvalues in 1e-6..1e6 S/m')
            c.setflags(write=False); out[key]=c
        else:
            v=core._float64(value,name)
            if not 1e-6<=v<=1e6:
                raise ValueError(f'invalid {name} ID or value')
            out[key]=v
    if set(out)!=keys:
        raise ValueError(f'missing {name} IDs')
    return out


def _conductivity_rows(table, material_ids):
    values=[table[int(i)] for i in material_ids]
    if all(not isinstance(v,np.ndarray) for v in table.values()):
        return np.asarray(values)
    return np.asarray([v if isinstance(v,np.ndarray) else np.eye(3)*v for v in values])


@dataclass(frozen=True)
class Tet4DCResult:
    """Detached SI fields; currents are positive into the solid at electrodes."""
    node_ids: np.ndarray
    cell_ids: np.ndarray
    voltage_V: np.ndarray
    centered_voltage_V: np.ndarray
    reference_voltage_V: np.ndarray
    electrode_mask: np.ndarray
    electrode_current_into_solid_A: np.ndarray
    current_density_A_per_m2: np.ndarray
    joule_density_W_per_m3: np.ndarray
    joule_power_W_by_cell: np.ndarray
    terminal_power_W: float
    total_joule_power_W: float
    max_free_residual_A: float
    net_electrode_current_A: float
    power_closure_W: float
    factor_entries: int
    solver: str = "banded"
    iterations: int = 0  # Sum over independently solved active components.


def _check_backward(matrix, rhs, solution, tolerance):
    den = float(abs(matrix).sum(axis=1).max())*float(np.max(np.abs(solution)))
    den += float(np.max(np.abs(rhs)))
    err = float(np.max(np.abs(matrix@solution-rhs)))
    if not np.isfinite(den) or not err <= tolerance*den:
        raise ValueError('DC backward residual')


def _iterative_dc(m, rhs):
    return equilibrated_cg(m, rhs, purpose='DC')


_DC_CELL_BATCH = CELL_BATCH_SIZE


def _checked_geometry_row(x, cell, row):
    return checked_geometry_row(x, cell, row, purpose='DC')


def _batched_geometry(x, cells, *, scalar_volume_power=False):
    return batched_geometry(x, cells, batch_size=_DC_CELL_BATCH,
                            checked_row=_checked_geometry_row, scalar_volume_power=scalar_volume_power)


def solve_dc_tet4(bundle, *, conductivity_S_per_m_by_material, electrode_voltage_V_by_id,
                  solver="banded"):
    """Solve fixed-voltage DC conduction with an insulating exterior.

    Every material tag maps to a scalar conductivity or an exactly symmetric
    positive-definite 3x3 tensor in global axes, in S/m. Tensor eigenvalues
    lie in 1e-6..1e6 S/m, with ratio below 1e10; rank-deficient tensors are
    rejected, not regularized.

    solver="banded" retains the original direct solver and limits.
    solver="cg" uses bounded, diagonally equilibrated conjugate
    gradients on each active component and does not form a band factor.
    Both paths check recovered current and power before returning SI fields.
    """
    if not isinstance(bundle,Tet4Bundle): raise TypeError("expected a Tet4Bundle")
    if not isinstance(solver,str) or solver not in ('banded','cg'):
        raise ValueError('DC solver must be banded or cg')
    n, e = core._row_count(bundle.points,'points'), core._row_count(bundle.tetrahedra,'tetrahedra')
    if solver == 'banded':
        if n>1024 or e>8000: raise ValueError('DC pilot mesh limits')
        mesh=core._validate_static_mesh(bundle)
    else:
        if n>60_000 or e>200_000: raise ValueError('DC CG mesh limits')
        mesh=_validate(bundle.points, bundle.tetrahedra, bundle.node_ids, bundle.cell_ids,
                       bundle.material_ids, bundle.materials, bundle.length_unit)
        core._validate_packed_topology(mesh.tetrahedra)
    x=mesh.points*core._LENGTH_TO_M[mesh.length_unit]; cells=mesh.tetrahedra
    if np.max(abs(x),initial=0)>1.: raise ValueError('DC coordinate limit')
    s=_conductivity_table(conductivity_S_per_m_by_material,set(mesh.materials))
    rows={int(key):i for i,key in enumerate(mesh.node_ids)}
    v=_table(electrode_voltage_V_by_id,set(rows),-100.,100.,'electrode voltage')
    core._check_normal_or_zero(list(v.values()),'electrode V')
    n=len(x); held=np.zeros(n,dtype=bool); absolute=np.zeros(n)
    for key,value in v.items(): held[rows[key]]=True; absolute[rows[key]]=value
    # Three undirected links connect each cell's four vertices. This
    # partition needs no clique; band ordering below still uses the clique.
    links=sparse.coo_matrix((np.ones(3*e,dtype=bool),
                            (np.repeat(cells[:,0],3),cells[:,1:].ravel())),shape=(n,n)).tocsr()
    component_count,labels=connected_components(links,directed=False)
    del links
    if solver == "cg" and component_count>64:
        raise ValueError("DC CG component limit")
    if set(labels[held])!=set(labels):
        raise ValueError('each DC component needs an electrode node')
    refs=np.empty(n); psi=np.zeros(n); enabled=np.zeros(n,dtype=bool)
    for lab in np.unique(labels):
        ix=labels==lab; ih=ix&held; lo=absolute[ih].min(); hi=absolute[ih].max()
        if hi!=lo and hi-lo<1e-6: raise ValueError('unresolved active electrode span')
        refs[ix]=lo; psi[ih]=absolute[ih]-lo; enabled[ix]=hi!=lo
        # Equal electrodes are allowed; unequal represented levels must stay
        # strictly ordered when transformed to the component gauge.
        levels=np.unique(absolute[ih])
        if (np.any(np.diff(levels-lo)<=0.)
                or np.any((absolute[ih]!=lo)&(psi[ih]==0.))
                or np.any((absolute[ih]!=0.)&((lo+psi[ih])==0.))):
            raise ValueError('electrode contrast lost during centering')
    try:
        g, vol = _batched_geometry(x, cells, scalar_volume_power=(solver == "banded"))
    except ValueError:
        if solver != 'banded':
            raise
        # Preserve the direct solver's first-invalid-cell diagnosis.
        values = [_checked_geometry_row(x, cell, i) for i, cell in enumerate(cells)]
        g, vol = map(np.asarray, zip(*values))
    sig=_conductivity_rows(s,mesh.material_ids)
    A=_dc_conductance(g,vol,sig,cells,n)
    ids=np.flatnonzero(~held&enabled); cap=np.flatnonzero(held)
    entries = iterations = 0
    if len(ids):
        if solver == 'banded':
            graph=core._free_node_topology(cells,n,ids)
            order=core._canonical_node_order(graph,x[ids],mesh.node_ids[ids])
            ranks=np.empty_like(order); ranks[order]=np.arange(len(order))
            i,j=graph.nonzero()
            h=int(np.max(abs(ranks[i]-ranks[j]),initial=0))
            entries=(2*len(ids)-h)*(h+1)
            plan=core._BandPlan(ids,order,h,entries,len(ids)*(h+1))
            a=A[ids][:,ids]; scale=float(abs(a).sum(axis=1).max())
            if not np.isfinite(scale) or scale<=0: raise ValueError('unresolved DC operator scale')
            m=a/scale; rhs=-np.asarray(A[ids][:,cap]@psi[cap])/scale
            tol=64*np.finfo(np.float64).eps*max(1,len(ids))
            psi[ids]=core._factor_band(m,tol,plan)(rhs)
            _check_backward(m, rhs, psi[ids], tol)
        else:
            for lab in np.unique(labels[ids]):
                block=ids[labels[ids]==lab]
                terminals=cap[labels[cap]==lab]
                a=A[block][:,block]
                scale=float(abs(a).sum(axis=1).max())
                if not np.isfinite(scale) or scale<=0:
                    raise ValueError('unresolved DC operator scale')
                m=a/scale
                rhs=-np.asarray(A[block][:,terminals]@psi[terminals])/scale
                psi[block],count=_iterative_dc(m,rhs)
                iterations += count
                _check_backward(m,rhs,psi[block],CG_RELATIVE_TOLERANCE)
    V=refs+psi; V[held]=absolute[held]
    if not np.all(np.isfinite(V)&(abs(V)<=100.)): raise ValueError('DC potential outside pilot range')
    grad=np.einsum('ni,nik->nk',psi[cells[:,1:]]-psi[cells[:,:1]],g[:,1:])
    if sig.ndim==1:
        J=-sig[:,None]*grad
        q=sig*np.einsum('ni,ni->n',grad,grad)
    else:
        J=-np.einsum('nij,nj->ni',sig,grad)
        q=-np.einsum('ni,ni->n',J,grad)
    P=vol*q
    el=-vol[:,None]*np.einsum('nki,ni->nk',g,J)
    nodal=np.zeros(n); np.add.at(nodal,cells,el)
    I=np.where(held,nodal,0.)
    action=A@psi
    if not all(np.isfinite(z).all() for z in (psi,nodal,J,P,q,action)):
        raise ValueError('nonfinite DC recovered fields')
    if np.any((np.any(grad!=0.,axis=1))&((q<=0.)|(P<=0.))):
        raise ValueError('nonzero DC gradient lost dissipated power')
    for z in (J,q,P): core._check_normal_or_zero(z,'recovered DC fields')
    cell_labels=labels[cells[:,0]]
    for lab in np.unique(labels):
        ix=labels==lab; ic=cell_labels==lab; fr=ix&~held
        span=float(np.ptp(psi[ix]))
        if np.max(abs((V[ix]-refs[ix])-psi[ix]),initial=0.)>2e-10*span:
            raise ValueError('unresolved absolute DC voltage reconstruction')
        gross=math.fsum(abs(el[ic]).ravel())
        eps=1e-9*gross
        if max(abs(math.fsum(nodal[ix])),abs(math.fsum(I[ix])),
               float(abs(nodal[fr]).max(initial=0.)),float(abs(nodal[ix]-action[ix]).max(initial=0.)))>eps:
            raise ValueError('DC current consistency')
        energy=math.fsum(P[ic]); term=math.fsum(psi[ix]*I[ix]); virtual=math.fsum(psi[fr]*nodal[fr])
        if abs(math.fsum((energy,-term,-virtual)))>1e-9*energy or abs(energy-term)>abs(virtual)+1e-9*energy:
            raise ValueError('DC terminal power consistency')
    energy=math.fsum(P); term=math.fsum(psi*I); virtual=math.fsum(psi[~held]*nodal[~held])
    return Tet4DCResult(*map(_locked,(mesh.node_ids,mesh.cell_ids,V,psi,refs,held,I,J,q,P)),
                       term,energy,float(np.max(abs(nodal[~held]),initial=0.)),
                       math.fsum(I),math.fsum((energy,-term,-virtual)),entries,solver,iterations)


def _dc_conductance(g, vol, sig, cells, n):
    if sig.ndim==1:
        local=(sig*vol)[:,None,None]*(g@g.transpose(0,2,1))
    else:
        local=vol[:,None,None]*((g@sig)@g.transpose(0,2,1))
    rr=np.broadcast_to(cells[:,:,None],local.shape); cc=np.broadcast_to(cells[:,None,:],local.shape)
    A=sparse.coo_matrix((local.ravel(),(rr.ravel(),cc.ravel())),shape=(n,n)).tocsr()
    A=.5*A+.5*A.T; A.eliminate_zeros()
    if not np.isfinite(A.data).all(): raise ValueError('nonfinite DC matrix')
    return A


@dataclass(frozen=True)
class Tet4TerminalDCResult:
    """SI terminal voltages, max current imbalance, total Joule power, and CG iterations."""

    terminal_voltage_V: np.ndarray
    max_current_residual_A: float
    total_joule_power_W: float
    iterations: int


def solve_terminal_dc_tet4(
    bundle, *, conductivity_S_per_m_by_material, electrode_node_ids, currents_A,
    solver="cg",
):
    """Solve terminal voltages for prescribed net currents on a connected Tet4 solid.

    Supply 2–8 disjoint, nonempty groups of stable node IDs. Each group is
    equipotential, and its current is positive into the solid. A zero-net
    current group floats; individual nodes in it may still carry current.
    Voltages follow input group order, with the last group at zero volts as
    the reference. The currents must balance to floating-point precision.

    Conductivity uses the same scalar or SPD tensor mapping and limits as
    solve_dc_tet4.

    Limits are 16,000 nodes, 60,000 tetrahedra, and nonzero current magnitudes
    of 1e-12 to 1 A. Returns terminal readouts, not spatial electrical fields.

    Use the default "cg" unless the reduced matrix has a narrow band.
    The explicit "banded" option checks its factor-entry budget before band
    allocation and does not fall back. Direct solves have zero CG iterations.
    """
    return _run_terminal_dc_cases(
        bundle, conductivity_S_per_m_by_material, electrode_node_ids, (currents_A,),
        solver=solver,
    )[0]


def solve_terminal_dc_tet4_cases(
    bundle, *, conductivity_S_per_m_by_material, electrode_node_ids, current_cases_A,
    solver="cg",
):
    """Solve 1–8 ordered net-current cases on the same solid and electrode groups.

    The mesh, conductivity and electrode groups are identical across cases.
    Supply a list or tuple of current vectors in A; each vector follows the
    group order and current limits of :func:`solve_terminal_dc_tet4`.
    Returns a tuple of :class:`Tet4TerminalDCResult` in input order. Each
    case is solved and checked independently using the same DC matrix.
    "banded" reuses one checked factor within the call; the default is "cg".
    """
    return _run_terminal_dc_cases(
        bundle, conductivity_S_per_m_by_material, electrode_node_ids, current_cases_A,
        solver=solver,
    )


def _terminal_band_factor(matrix, coordinates, stable_ids):
    """Select and bound an ordering on the assembled reduced DC matrix."""
    n = matrix.shape[0]
    rows, cols = matrix.nonzero()
    rank = np.empty(n, dtype=np.intp)
    best_width, best_order = n, None
    # A slender solid may not align with the world axes. Consider its main
    # geometric direction as one additional ordering, not a capacity waiver.
    centered = coordinates - coordinates.mean(axis=0)
    try:
        direction = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    except np.linalg.LinAlgError:
        projected = None
    else:
        if direction[np.argmax(np.abs(direction))] < 0.:
            direction = -direction
        projected = centered @ direction
    for axis in range(5):
        if axis == 3:
            if projected is None:
                continue
            order = np.lexsort((stable_ids, projected))
        elif axis == 4:
            order = reverse_cuthill_mckee(matrix, symmetric_mode=True)
        else:
            a, b, c = np.roll(coordinates, -axis, axis=1).T
            order = np.lexsort((stable_ids, c, b, a))
        rank[order] = np.arange(n)
        width = int(np.max(np.abs(rank[rows] - rank[cols]), initial=0))
        if width < best_width:
            best_width, best_order = width, order
    width = best_width
    plan = core._BandPlan(np.arange(n), best_order, width,
                          (2*n-width)*(width+1), n*(width+1))
    if max(plan.L_plus_U_capacity, plan.padded_factor_entries) > core._MAX_FACTOR_ENTRIES:
        raise core._BandBudgetExceeded(plan)
    scale = float(np.max(np.asarray(abs(matrix).sum(axis=1)), initial=0.))
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("unresolved terminal DC operator scale")
    factor = core._factor_band(
        matrix/scale, 64*np.finfo(float).eps*max(1, n), plan,
    )
    return factor, scale


def _run_terminal_dc_cases(bundle, conductivity_S_per_m_by_material, pads, current_cases_A,
                           *, solver="cg"):
    if not isinstance(bundle,Tet4Bundle):
        raise TypeError("expected Tet4Bundle")
    if not isinstance(solver, str) or solver not in ("cg", "banded"):
        raise ValueError("terminal DC solver must be cg or banded")
    n=core._row_count(bundle.points,"points")
    e=core._row_count(bundle.tetrahedra,"tetrahedra")
    if not 4<=n<=16000 or not 1<=e<=60000:
        raise ValueError("terminal DC mesh limit")
    if not isinstance(pads,(list,tuple)) or not 2<=len(pads)<=8:
        raise ValueError("expected 2–8 electrode groups")
    count=len(pads)
    if not isinstance(current_cases_A, (list, tuple)) or not 1 <= len(current_cases_A) <= 8:
        raise ValueError("expected one to eight terminal current cases")
    cases = tuple(current_cases_A[k] for k in range(len(current_cases_A)))
    for currents_A in cases:
        if not isinstance(currents_A, (list, tuple)) or len(currents_A) != count:
            raise ValueError("expected one current per electrode group")
    known=_validate(bundle.points,bundle.tetrahedra,bundle.node_ids,bundle.cell_ids,
                    bundle.material_ids,bundle.materials,bundle.length_unit)
    core._validate_packed_topology(known.tetrahedra)
    ids={int(k):i for i,k in enumerate(known.node_ids)}
    cols=np.full(n,-1,dtype=np.intp)
    for j,pad in enumerate(pads):
        if not isinstance(pad,(list,tuple)) or not 1<=len(pad)<=n:
            raise ValueError("expected a nonempty electrode group")
        for raw in pad:
            key=core._integer(raw,"electrode node ID")
            row=ids.get(key)
            if row is None or cols[row]>=0:
                raise ValueError("unknown or repeated electrode node ID")
            cols[row]=j
    unheld=cols<0
    cols[unheld]=count+np.arange(np.count_nonzero(unheld))
    checked = []
    for currents_A in cases:
        I=np.asarray([core._float64(i,"current in A") for i in currents_A])
        iref=float(np.max(abs(I)))
        if iref>1. or (0.<iref<1e-12) or np.any((I!=0.)&(abs(I)<1e-12)):
            raise ValueError("unsupported terminal DC current magnitude")
        if abs(math.fsum(I))>8*np.finfo(float).eps*math.fsum(abs(I)):
            raise ValueError("prescribed terminal currents must sum to zero")
        checked.append((I, iref))
    x=known.points*core._LENGTH_TO_M[known.length_unit]
    cells=known.tetrahedra
    if np.max(abs(x))>1.:
        raise ValueError("DC coordinate limit")
    # Intentionally reject disconnected input before ideal pad contraction.
    r=np.repeat(cells[:,0],3)
    c=cells[:,1:].ravel()
    links=sparse.coo_matrix((np.ones(c.size,dtype=bool),(r,c)),shape=(n,n))
    if connected_components(links,directed=False,return_labels=False)!=1:
        raise ValueError("terminal DC requires one connected solid")
    del links
    sig=_conductivity_table(conductivity_S_per_m_by_material,set(known.materials))
    g,vol=_batched_geometry(x,cells)
    sig = _conductivity_rows(sig,known.material_ids)
    size = int(cols.max())+1
    cell_cols = cols[cells]
    A = _dc_conductance(g, vol, sig, cell_cols, size)
    anchor=count-1
    free=np.r_[0:anchor,anchor+1:size]
    A_free = A[free,:][:,free] if any(iref for I, iref in checked) else None
    band_factor = None
    if solver == "banded" and A_free is not None:
        pad_rows = ~unheld
        pad_xyz = np.zeros((count, 3))
        np.add.at(pad_xyz, cols[pad_rows], x[pad_rows])
        pad_xyz /= np.bincount(cols[pad_rows], minlength=count)[:, None]
        pad_ids = np.full(count, np.iinfo(np.uint64).max, dtype=np.uint64)
        np.minimum.at(pad_ids, cols[pad_rows], known.node_ids[pad_rows])
        coordinates = np.concatenate((pad_xyz, x[unheld]))[free]
        stable = np.concatenate((pad_ids, known.node_ids[unheld]))[free]
        band_factor, band_scale = _terminal_band_factor(A_free, coordinates, stable)
        A_free = None
    cell_weights = sig * vol if sig.ndim==1 else None

    def solve_case(I, iref):
        f=np.zeros(size); f[:count]=I
        u=np.zeros(size)
        iterations=0
        if iref:
            if band_factor is None:
                u[free],iterations=_iterative_dc(A_free,f[free])
            else:
                u[free] = band_factor(f[free]/band_scale)
        au=A@u
        if not (np.isfinite(u).all() and np.max(abs(u))<=100.):
            raise ValueError("terminal DC potential outside admitted range")
        error=float(np.max(abs(au-f)))
        if not error<=1e-8*iref:
            raise ValueError("terminal or interior current does not close")
        driven=I!=0.
        if np.any(abs(au[:count][driven]-I[driven])>1e-8*abs(I[driven])):
            raise ValueError("a driven terminal does not meet relative current tolerance")
        if not math.isclose(float(u@au),float(u@f),rel_tol=1e-8,abs_tol=0.):
            raise ValueError("DC work does not close")
        # Cell-wise work uses potential differences, independently of sparse COO
        # contraction. Contraction-induced local entry cancellation must not pass.
        nodal=u[cell_cols]
        grad=np.einsum("ni,nik->nk",nodal[:,1:]-nodal[:,:1],g[:,1:])
        if sig.ndim==1:
            cell_power=math.fsum(cell_weights*np.einsum("ni,ni->n",grad,grad))
        else:
            cell_power=math.fsum(vol*np.einsum("ni,nij,nj->n",grad,sig,grad))
        power=float(u@f)
        if not math.isclose(cell_power,power,rel_tol=1e-8,abs_tol=0.):
            raise ValueError("direct terminal work differs from cell Joule work")
        return Tet4TerminalDCResult(_locked(u[:count]), error, cell_power, iterations)

    return tuple(solve_case(I, iref) for I, iref in checked)
