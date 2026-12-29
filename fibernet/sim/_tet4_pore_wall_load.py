# SPDX-License-Identifier: MIT
"""Work-conjugate pressure traction on a conforming stationary pore wall."""
import numpy as np
from math import fsum
from .tet4_pore import _solve_x_periodic_stokes
from .tet4_pore_interface import PoreWallLoadResult
from skfem import FacetBasis,ElementTetP1,ElementTetP2,LinearForm,asm

def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def solve_wall_load(wall,bundle,*,pressure_gradient_Pa_per_m,viscosity_Pa_s,
                    mean_pressure_Pa,workspace_limit_bytes,solver):
    from . import tet4 as core
    from .tet4_pore import _matched_volume_range
    from ..io.tet4_meshio import Tet4Bundle
    if not isinstance(bundle,Tet4Bundle):raise TypeError("wall load requires Tet4Bundle")
    ref=wall._reference
    if not (bundle.length_unit==ref.length_unit and np.array_equal(bundle.node_ids,ref.node_ids)
            and np.array_equal(bundle.cell_ids,ref.cell_ids) and np.array_equal(bundle.tetrahedra,ref.tetrahedra)
            and np.array_equal(bundle.material_ids,ref.material_ids)):
        raise ValueError("wall map and current stable pore topology mismatch")
    if np.shape(bundle.points)!=np.shape(ref.points):
        raise ValueError("wall load requires the prepared pore vertex rows")
    outer=np.any((ref.points==ref.points.min(axis=0))|(ref.points==ref.points.max(axis=0)),axis=1)
    if not np.array_equal(np.asarray(bundle.points)[outer],ref.points[outer]):
        raise ValueError("wall load requires the prepared outer box to remain fixed")
    driver=core._float64(pressure_gradient_Pa_per_m,'axial pressure gradient')
    visc=core._float64(viscosity_Pa_s,'dynamic viscosity')
    pressure=core._float64(mean_pressure_Pa,'mean physical fluid pressure')
    if driver==0 or visc<=0:raise ValueError("wall load requires nonzero signed driver and positive viscosity")
    _matched_volume_range(wall._reference,bundle)
    def recover(result,c):
        return _recover(bundle,wall,driver,visc,pressure,result,c)
    return _solve_x_periodic_stokes(bundle,viscosity_Pa_s=visc,pressure_gradient_Pa_per_m=driver,
        workspace_limit_bytes=workspace_limit_bytes,solver=solver,_wall_load_callback=recover)

def _recover(bundle,wall,driver,visc,mean_pressure_Pa,result,c,pressure_label_shift_Pa=0.):
    if not np.isfinite([driver,visc,mean_pressure_Pa,pressure_label_shift_Pa]).all() or driver==0 or visc<=0:
        raise ValueError('wall traction requires finite nonzero signed driver, positive viscosity and finite pressure datum')
    mesh,sv,bp,M,rhs,u,nv,width,x,m,walls=[c[key] for key in ('mesh','sv','bp','M','rhs','reconstructed','nv','width','x','m','walls')]
    if not (np.array_equal(mesh.p.T,x) and np.array_equal(m.node_ids,bundle.node_ids)
            and np.array_equal(bp.nodal_dofs.ravel(),np.arange(len(x)))
            and np.max(np.abs(bp.doflocs.T-x),initial=0.)<=2e-15):
        raise ValueError('unexpected owner nodal layout')
    ref=wall._reference
    if not (bundle.length_unit==ref.length_unit and np.array_equal(bundle.node_ids,ref.node_ids)
            and np.array_equal(bundle.cell_ids,ref.cell_ids) and np.array_equal(bundle.tetrahedra,ref.tetrahedra)
            and np.array_equal(bundle.material_ids,ref.material_ids)):
        raise ValueError('wall map and current stable pore topology mismatch')
    solid_rows=wall._solid_rows;prows=wall._pore_rows
    solid_map=np.full(len(x),-1,int);solid_map[prows]=solid_rows
    faces=mesh.facets[:,walls].T
    inner=walls[np.all(solid_map[faces]>=0,axis=1)]
    outer=walls[~np.all(solid_map[faces]>=0,axis=1)]
    if np.any(solid_map[mesh.facets[:,outer]]>=0):raise ValueError('solid shares outer-wall facet')
    if pressure_label_shift_Pa!=0.:
        u=u.copy();u[nv:]+=pressure_label_shift_Pa/(driver*width)
    vel=u[:nv].reshape(-1,3);p=u[nv:]
    raw=(M@u-rhs)[:nv].reshape(-1,3)
    innerd=sv.get_dofs(facets=inner).all()
    alld=sv.get_dofs(facets=walls).all()
    if np.any(vel[innerd]!=0.):raise ValueError('no-slip wall not held')
    @LinearForm
    def body(v,w):return v
    mass=asm(body,bp);volume=float(mass.sum())
    # In normalized coordinates full physical pressure is p_fluct-x-pbar,
    # with the volume average fixed to zero. Recover the constant physical
    # pressure gauge separately, without dividing it by the drive.
    pbar=float(mass@(p-bp.doflocs[0])/volume)
    # Weak residual is outward pseudo traction on fluid, so negative is
    # fluid force on solid. Transfer P2 edge work to P1 solid endpoints.
    vertex_dofs=sv.nodal_dofs.ravel()
    edge_dofs=sv.edge_dofs.ravel()
    if (len(vertex_dofs)!=len(x) or len(edge_dofs)!=mesh.edges.shape[1]
        or np.max(np.abs(sv.doflocs[:,vertex_dofs].T-x),initial=0.)>2e-15
        or np.max(np.abs(sv.doflocs[:,edge_dofs].T-.5*(x[mesh.edges[0]]+x[mesh.edges[1]])),initial=0.)>2e-15):
        raise ValueError('unexpected P2 node layout')
    p2_to_v=np.full(sv.N,-1,int);p2_to_v[vertex_dofs]=np.arange(len(x))
    p2_to_e=np.full(sv.N,-1,int);p2_to_e[edge_dofs]=np.arange(len(edge_dofs))
    f=np.zeros((len(wall._solid_ids),3))
    # Unbuffered sparse scatter; repeated contributions at a solid vertex
    # must all be accumulated, including one half of each P2 edge force.
    vd=innerd[p2_to_v[innerd]>=0];ed=innerd[p2_to_v[innerd]<0]
    vr=solid_map[p2_to_v[vd]]
    if np.any(vr<0):raise ValueError('missing solid vertex mapping')
    np.add.at(f,vr,-raw[vd])
    ix=p2_to_e[ed]
    if np.any(ix<0):raise ValueError('missing P2 edge mapping')
    er=solid_map[mesh.edges[:,ix]]
    if np.any(er<0):raise ValueError('missing solid edge endpoints')
    np.add.at(f,er[0],-.5*raw[ed]);np.add.at(f,er[1],-.5*raw[ed])
    weak_sum=f.sum(axis=0)
    if np.linalg.norm(weak_sum+raw[innerd].sum(axis=0))>1e-10*max(np.linalg.norm(raw[innerd].sum(axis=0)),1e-30):
        raise RuntimeError('P2→P1 force transfer imbalance')
    # Independent exact pressure correction, consistent P1 wall traction.
    pp=FacetBasis(mesh,ElementTetP1(),facets=inner,intorder=4)
    vv=FacetBasis(mesh,ElementTetP2(),facets=inner,intorder=4)
    if not np.array_equal(pp.X,vv.X) or not np.allclose(pp.dx,vv.dx,rtol=1e-14,atol=0):
        raise ValueError('facet quadrature does not align')
    coords=pp.global_coordinates();normal=pp.normals
    full_p=pp.interpolate(p).value-coords[0]-pbar
    correction=-(coords[0]+pbar)[None,:,:]*normal
    @LinearForm
    def component(v,w):return v*w.tr
    off_rows=np.setdiff1d(np.arange(len(x)),prows)
    off_norms=[];off_rel=[]
    hydro=np.zeros_like(f)
    for j in range(3):
        corr=asm(component,pp,tr=correction[j])
        leak=float(np.linalg.norm(corr[off_rows]));scale=max(float(np.linalg.norm(corr[prows])),1e-30)
        off_norms.append(leak);off_rel.append(leak/scale)
        # P1 facet basis vanishes off the face analytically. Floating point
        # projection leaves roundoff proportional to pressure scale, not a
        # fixed nondimensional absolute bound. Independent force/virtual
        # work ledgers below still enforce the original tolerances.
        if leak/scale>1e-12:raise ValueError(f'correction outside wall: {leak=}, {scale=}')
        f[solid_rows,j]+=corr[prows]
        # A constant physical pressure has dimensionful area traction. Keep
        # the hydrostatic part independent of the normalized driven flow.
        gauge=asm(component,pp,tr=normal[j])
        scale_g=max(float(np.linalg.norm(gauge[prows])),1e-30)
        if float(np.linalg.norm(gauge[off_rows]))/scale_g>1e-12:
            raise ValueError('hydrostatic pressure correction outside wall')
        hydro[solid_rows,j]=gauge[prows]
    # Compare with direct symmetric physical Cauchy traction. No-slip
    # weak reaction and direct facet stress are distinct discrete estimators.
    grad=np.stack([vv.interpolate(vel[:,i]).grad for i in range(3)],axis=0)
    symmetric=grad+grad.transpose(1,0,2,3)
    direct=-np.einsum('ijab,jab->iab',symmetric,normal)+full_p[None,:,:]*normal
    direct_sum=np.einsum('iab,ab->i',direct,pp.dx)
    weak_total=f.sum(axis=0)
    # Global body force balances all no-slip weak pseudo tractions. The
    # periodic cap pair cancels exactly in the unreduced global sum.
    all_pseudo=-raw[alld].sum(axis=0)
    total_expected=np.array([volume,0.,0.])
    global_rel=np.linalg.norm(all_pseudo-total_expected)/volume
    if global_rel>1e-8:raise ValueError(f'global body force ledger {global_rel}')
    # Quadrature/nodal consistency and independent closed-solid volume identity.
    corrected=weak_total-weak_sum
    correction_closed=np.einsum('iab,ab->i',correction,pp.dx)
    if np.linalg.norm(corrected-correction_closed)>1e-10*max(np.linalg.norm(corrected),1e-30):raise ValueError('pressure correction ledger')
    solid_volume=float(np.prod(np.ptp(x,axis=0))-volume)
    if solid_volume<=0 or np.linalg.norm(corrected-np.array([solid_volume,0.,0.]))>1e-9*solid_volume:
        raise ValueError('closed solid pressure correction volume ledger')
    # Verify virtual work exactly for deterministic P1 displacement fields.
    rng=np.random.default_rng(933);probe=rng.normal(size=f.shape);nodal=np.zeros((len(x),3));nodal[prows]=probe[solid_rows]
    interp=np.zeros((sv.N,3));interp[vertex_dofs]=nodal;interp[edge_dofs]=.5*(nodal[mesh.edges[0]]+nodal[mesh.edges[1]])
    w1=-float(np.sum(interp[innerd]*raw[innerd]))
    w2=sum(float(np.sum(pp.interpolate(nodal[:,j]).value*correction[j]*pp.dx)) for j in range(3))
    wcalc=float(np.sum(f*probe))
    if abs(wcalc-w1-w2)>1e-10*max(abs(wcalc),abs(w1),abs(w2),1e-30):raise ValueError('virtual work transfer')
    # Check closed-surface constant pressure separately before adding its
    # potentially much larger nodal loads to the signed flow component.
    hs=np.einsum('iab,ab->i',normal,pp.dx)
    area=float(pp.dx.sum())
    if np.linalg.norm(hs)>1e-10*area or np.linalg.norm(hydro.sum(0)-hs)>1e-10*area:
        raise ValueError('hydrostatic closed-surface force ledger')
    hg=sum(float(np.sum(pp.interpolate(nodal[:,j]).value*normal[j]*pp.dx)) for j in range(3))
    hn=float(np.sum(hydro*probe))
    if abs(hn-hg)>1e-10*max(abs(hn),abs(hg),1e-30):
        raise ValueError('hydrostatic virtual work transfer')
    fact=driver*width**3
    pressure_scale=mean_pressure_Pa*width**2
    tiny=np.finfo(np.float64).tiny
    if (not np.isfinite(fact) or abs(fact)<tiny or
        (mean_pressure_Pa!=0. and
         (not np.isfinite(pressure_scale) or abs(pressure_scale)<tiny))):
        raise ValueError('physical flow or pressure traction scale outside normal binary64 range')
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        driven=f*fact
        datum=hydro*pressure_scale
        physical=driven+datum
    if not np.isfinite(physical).all():
        raise ValueError('physical wall load exceeds finite arithmetic')
    if (np.any((f!=0.) & (np.abs(driven)<tiny)) or
        (mean_pressure_Pa!=0. and
         np.any((hydro!=0.) & (np.abs(datum)<tiny)))):
        raise ValueError('nonzero traction component outside normal binary64 range')
    total=np.array([fsum(physical[:,j]) for j in range(3)])
    expected=weak_total*fact
    if np.linalg.norm(total-expected)>1e-6*max(np.linalg.norm(expected),1e-30):
        raise ValueError('combined pressure and flow forces lose physical net-force resolution')
    wp=fsum((float(np.sum(physical*probe)), -wcalc*fact, -hn*pressure_scale))
    wrel=abs(wp)/max(abs(wcalc*fact),abs(hn*pressure_scale),1e-30)
    if wrel>1e-10:raise ValueError('combined wall virtual work')
    return PoreWallLoadResult(result,_freeze(wall._solid_ids.astype(np.uint64)),_freeze(physical),mean_pressure_Pa,
        _freeze(total),_freeze(direct_sum*fact+hs*pressure_scale),global_rel,
        max(abs(wcalc-w1-w2)/max(abs(wcalc),abs(w1),abs(w2),1e-30),wrel),
        float(np.linalg.norm(weak_total-direct_sum)/max(np.linalg.norm(weak_total),1e-30)),
        float(max(off_rel)),volume*width**3,solid_volume*width**3,
        _freeze(driven),_freeze(datum))

