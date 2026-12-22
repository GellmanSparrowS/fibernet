# SPDX-License-Identifier: MIT
"""Compare Neo-Hookean and Gent in a fused solid junction under displacement.

This is a square-arm synthetic union, not a thin-beam or experimental model.
The homogeneous prism reference matches axial span and cross-section, not
volume; neither the mixed loading comparison nor the refinement establishes
local stress convergence.
Set --refine for an additional spatial and load-step comparison. Requires
optional NGSolve/Netgen; no mesh files or new dependencies are added.
"""
from itertools import permutations, product
import argparse
import json
import numpy as np
from scipy.optimize import brentq
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4

E, NU, MID = 1.2e6, 1/3, 2**63+17
L=.001  # 1 mm cube and each terminal arm length
mu=E/(2*(1+NU)); bulk=E/(3*(1-2*NU))
def fixture(n, cross=True):
    groups=[]; points={}; tet=[]
    offsets=np.eye(3,dtype=int)
    for i,j,k in product(range(3*n),repeat=3):
        inside=(n<=i<2*n,n<=j<2*n,n<=k<2*n)
        if not (inside[1] and inside[2] or cross and inside[0] and inside[2]):
            continue
        p=np.array([i,j,k])
        for a,b,c in permutations(range(3)):
            row=[]
            for q in [p,p+offsets[a],p+offsets[a]+offsets[b],p+1]:
                key=tuple(q)
                row.append(points.setdefault(key,len(points)))
            tet.append(row)
            groups.append(all(inside))
    x=np.array(list(points),float)/n*L
    t=np.array(tet)
    ni=np.arange(len(x),dtype=np.uint64)+np.uint64(2**63+1)
    ci=np.arange(len(t),dtype=np.uint64)+np.uint64(2**63+10001)
    mt=np.full(len(t),MID,np.uint64)
    return Tet4Bundle(x,t,ni,ci,mt,{MID:dict(young_modulus_pa=E,poisson_ratio=NU)},'m'), np.array(groups)
def W(F,jm):
    J=np.linalg.det(F)
    q=np.sum(F*F,axis=(-1,-2))*J**(-2/3)-3
    return (.5*mu*q if jm is None else -.5*mu*jm*np.log1p(-q/jm))+.5*bulk*(J-1)**2
def run(n, steps, jm, amp=.16, cross=True, shear=.055):
    b,central=fixture(n,cross)
    x,t,ids=b.points,b.tetrahedra,b.node_ids
    # Bottom x plane restrained axially. Two separate pin constraints
    # remove all remaining rigid modes without suppressing lateral contraction.
    lo=np.flatnonzero(x[:,0]==0); hi=np.flatnonzero(x[:,0]==3*L)
    pin=lo[np.lexsort((x[lo,2],x[lo,1]))]
    fixed={int(ids[i]):('x',) for i in lo}
    fixed[int(ids[pin[0]])]=tuple('xyz')
    # Another low-end node at distinct z stops rotation about x.
    fixed[int(ids[pin[n]])]=tuple('xy')
    vx=amp*3*L; vy=shear*3*L
    bc={int(ids[i]):{'x':vx, **({'y':vy} if shear else {})} for i in hi}
    r=solve_hyperelastic_tet4(b,forces_by_id={},fixed_dofs_by_id=fixed,
          prescribed_displacements_m_by_id=bc,gent_jm_by_material_id=None if jm is None else {MID:jm},load_steps=steps)
    B=(x[t[:,1:]]-x[t[:,0,None]]).transpose(0,2,1)
    Bi=np.linalg.inv(B); V=np.abs(np.linalg.det(B))/6
    X=x+r.displacement_m
    F=(X[t[:,1:]]-X[t[:,0,None]]).transpose(0,2,1)@Bi
    energy=W(F,jm); U=V@energy
    P=np.zeros_like(F)
    for a,c in np.ndindex(3,3):
        df=np.zeros((3,3),complex); df[a,c]=1e-24j
        P[:,a,c]=W(F+df,jm).imag/1e-24
    g=np.concatenate((-Bi.sum(axis=1)[:,None,:],Bi),axis=1)
    f=np.zeros_like(X)
    np.add.at(f,t,np.einsum('eij,eaj,e->eai',P,g,V))
    np.testing.assert_allclose(U,r.strain_energy_J,rtol=3e-9)
    np.testing.assert_allclose(P,r.first_piola_Pa_by_cell,rtol=3e-8,atol=3e-8)
    constrained=np.zeros_like(X,dtype=bool)
    node_map={int(k):i for i,k in enumerate(ids)}
    for key,dofs in list(fixed.items())+list(bc.items()):
        for a in dofs: constrained[node_map[key],'xyz'.index(a)]=True
    np.testing.assert_allclose(r.reaction_N[constrained],f[constrained],atol=1e-10)
    v0=(5 if cross else 3)*L**3
    np.testing.assert_allclose(V.sum(),v0,rtol=3e-13)
    jump=float(np.sum(r.reaction_N[hi,0]))
    transverse=float(np.sum(r.reaction_N[hi,1]))
    work=r.external_work_trapezoid_J
    return dict(n=n,nodes=len(x),tets=len(t),steps=steps,accepted=r.accepted_steps,rejected=r.rejected_steps,jm=jm,
         amp=amp,cross=cross,shear=shear,volume=float(V.sum()),volume_deformed=float(V@np.linalg.det(F)),Jmin=float(np.linalg.det(F).min()),
         lock_margin=None if jm is None else float(np.min(1-(np.sum(F*F,axis=(1,2))*np.linalg.det(F)**(-2/3)-3)/jm)),
         U=float(U),Rx=jump,Ry=transverse,
         center_energy_fraction=float(V[central]@energy[central]/U),work_trap_rel=float(work/U-1),
         max_free_N=float(np.abs(f[~constrained]).max()),force_N=float(np.linalg.norm(f.sum(0))),
         moment_Nm=float(np.linalg.norm(np.cross(X-X[0],f).sum(0))),
         native_residual=r.max_relative_free_residual)

def prism_oracle(jm, stretch=1.16):
    """Independent homogeneous lateral stress root (this tensile case only)."""
    def lateral(ratio):
        F = np.diag([stretch, ratio+1e-24j, ratio+1e-24j])
        return W(F, jm).imag/1e-24
    ratio = brentq(lateral, np.sqrt(1/stretch), stretch)
    F = np.diag([stretch, ratio, ratio])
    derivative = W(F + np.diag([1e-24j,0,0]), jm).imag/1e-24
    return float(3*L**3*W(F,jm)), float(L**2*derivative)


def virtual_work(jm, n=2, steps=8):
    """Finite difference of minimized U vs both prescribed end reactions."""
    amp, slope, h = .16, .055/.16, 2e-5
    low, base, high = [
        run(n, steps, jm, x, True, slope*x) for x in (amp-h, amp, amp+h)
    ]
    reaction = 3*L*(base["Rx"] + slope*base["Ry"])
    derivative = (high["U"]-low["U"])/(2*h)
    return base, float(derivative/reaction-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true",
                        help="also run 810 and 1920 tetrahedra")
    options = parser.parse_args()
    for jm in (None,.65):
        prism = run(2,8,jm,cross=False,shear=0.)
        expected_u, expected_f = prism_oracle(jm)
        mixed, work_error = virtual_work(jm)
        print(json.dumps(dict(model="Neo-Hookean" if jm is None else "Gent",
              prism_energy_relative_error=prism["U"]/expected_u-1,
              prism_force_relative_error=prism["Rx"]/expected_f-1,
              mixed_work_relative_error=work_error,junction=mixed),allow_nan=False))
        if options.refine:
            for n,steps in ((3,8),(3,16),(4,8)):
                print(json.dumps(run(n,steps,jm),allow_nan=False))


if __name__ == "__main__":
    main()
