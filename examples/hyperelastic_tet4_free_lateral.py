# SPDX-License-Identifier: MIT
"""Compare a free-lateral polymer prism with FiberNet's optional Tet4 solver."""
import json
from itertools import permutations, product

import numpy as np
from scipy.optimize import brentq

from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_hyperelastic import solve_hyperelastic_tet4


def free_lateral(lam, E, nu, jm=None, margin=1e-8):
    """Resolve a bounded homogeneous local lateral minimum; return SI P/W and tangent."""
    if not all(np.isfinite([lam,E,nu,margin])) or not .7<=lam<=1.6 or not 1e-20<=E<=1e20 or not -.5<nu<.4999 or not 0<margin<.01:
        raise ValueError('bounded material or stretch domain')
    if jm is not None and (not np.isfinite(jm) or not .02 <= jm <= 1000.):
        raise ValueError('Gent Jm must be finite and in [.02, 1000]')
    mu=E/(2*(1+nu)); K=E/(3*(1-2*nu)); inv=0. if jm is None else 1/jm
    def parts(y):
        J=np.exp(y); a=lam*lam*np.exp(-2*y/3);c=np.exp(y/3)/lam
        # q is nonnegative by AM–GM; stable near the isotropic state via q=(r−1)²(r+2)/r with r=lam/J^(1/3)
        r=lam*np.exp(-y/3);q=(r-1)**2*(r+2)/r
        return J,a,c,q,1-inv*q
    def grad(y):
        J,a,c,q,z=parts(y)
        if z <= 0:
            raise ValueError('Gent domain')
        return K*J*(J-1)-mu*(a-c)/(3*z)
    if lam == 1:
        y=0.
    else:
        yiso=3*np.log(lam)
        yfree=0.
        if parts(yfree)[-1]<=margin:
            # Find interior constitutive-domain boundary starting from isotropy. Do not alter original guard.
            yfree=brentq(lambda y:parts(y)[-1]-margin,min(yiso,0),max(yiso,0),xtol=1e-14)
        lo,hi=sorted((yiso,yfree))
        if np.sign(grad(lo))*np.sign(grad(hi)) > 0:
            raise ValueError('unresolved free-lateral equilibrium within locking margin')
        y=brentq(grad,lo,hi,xtol=1e-14)
    J,a,c,q,z=parts(y)
    if z < margin:
        raise ValueError('unresolved locking margin')
    D=a-c; A=2*a+c
    W=(.5*mu*q if not inv else -.5*mu*jm*np.log1p(-q/jm))+.5*K*(J-1)**2
    P=mu*D/(lam*z)
    G_y=K*J*(2*J-1)+mu*A/(9*z)+2*mu*D*D*inv/(9*z*z)
    G_l=-mu/(3*lam)*(A/z+2*D*D*inv/(z*z))
    P_l=mu/(lam*lam)*((a+2*c)/z+2*D*D*inv/(z*z))
    if not np.isfinite([W,P,G_y,G_l,P_l]).all() or G_y <= 0:
        raise ValueError('unresolved lateral local minimum')
    tangent=P_l-G_l*G_l/G_y
    if not np.isfinite(tangent) or tangent <= 0:
        raise ValueError('nonpositive relaxed axial tangent')
    stress=lam*P/J
    return dict(W=W,P=P,Kax=tangent,J=J,b=np.sqrt(J/lam),z=z,lateral_gradient=grad(y),cauchy=stress,elastic_mu=mu,bulk_K=K)


def mesh(n, aspect=3.):
    xyz=np.array(list(product(range(n+1),repeat=3)),float)/n*np.array([aspect,1.,1.])
    ix=lambda k: np.ravel_multi_index(tuple(k),(n+1,)*3)
    tet=[]
    for k in product(range(n),repeat=3):
        for axes in permutations(range(3)):
            w=np.array(k); q=[ix(w)]
            for j in axes:
                w=w.copy();w[j]+=1;q.append(ix(w))
            tet.append(q)
    return xyz,np.array(tet)

def tet4_prism(n, lam, E, nu, jm=None, *, load_steps=12):
    """1 mm square, length 3 mm, axial end constraints and free lateral response."""
    aspect=3.
    p,t=mesh(n,aspect)
    f=np.zeros_like(p,dtype=bool)
    f[:,0]=p[:,0]==0
    f[:,1]=p[:,1]==0
    f[:,2]=p[:,2]==0
    ids=np.arange(2**63+73,2**63+73+len(p),dtype=np.uint64)
    cell_ids=np.arange(2**63+1000,2**63+1000+len(t),dtype=np.uint64)
    matid=89
    bundle=Tet4Bundle(p,t,ids,cell_ids,np.full(len(t),matid),
                      {matid:dict(young_modulus_pa=E,poisson_ratio=nu)},"mm")
    fixed={int(ids[i]):[axis for axis,flag in zip("xyz",row) if flag]
           for i,row in enumerate(f) if row.any()}
    prescribed={int(ids[i]):{"x":(lam-1)*aspect*1e-3}
                for i in np.flatnonzero(p[:,0]==aspect)}
    result=solve_hyperelastic_tet4(
        bundle, forces_by_id={}, fixed_dofs_by_id=fixed,
        prescribed_displacements_m_by_id=prescribed,
        gent_jm_by_material_id=None if jm is None else {matid:jm},load_steps=load_steps)
    np.testing.assert_array_equal(result.node_ids,ids)
    np.testing.assert_array_equal(result.cell_ids,cell_ids)
    return p*1e-3, result


def compare(n, lam, E, nu, jm=None, *, load_steps=12):
    ref=free_lateral(lam,E,nu,jm)
    X,R=tet4_prism(n,lam,E,nu,jm,load_steps=load_steps)
    loaded=X[:,0]==X[:,0].max()
    expected_u=X*np.array([lam-1,ref["b"]-1,ref["b"]-1])
    return dict(elements=len(R.cell_ids), stretch=lam, lateral_stretch=ref["b"],
                solved_lateral_stretch=float(1+R.displacement_m[X[:,1].argmax(),1]/X[:,1].max()),
                analytic_Pa=ref["P"], reaction_Pa=float(R.reaction_N[loaded,0].sum()/1e-6),
                analytic_energy_J_per_m3=ref["W"], energy_J_per_m3=R.strain_energy_J/3e-9,
                max_displacement_error_m=float(np.max(np.abs(R.displacement_m-expected_u))),
                max_lateral_traction_Pa=float(np.max(np.abs(R.first_piola_Pa_by_cell[:,:,1:]))))


CASES=((.72,1.2e6,.05,None),(1.45,1.2e6,.30,None),
       (.80,3e6,.445,.6),(1.31,3e6,.445,.6))


def main():
    out={"tet4":[compare(n,*case) for case in CASES for n in (1,2)],
         "scalar_only_limit":[]}
    lam=1.25
    for jm in (None,.6):
        for ratio in (10.,1000.):
            nu=(3*ratio-2)/(2*(3*ratio+1))
            ref=free_lateral(lam,3e6,nu,jm)
            q_inf=lam**2+2/lam-3
            P_inf=ref["elastic_mu"]*(lam-lam**-2)/(1 if jm is None else 1-q_inf/jm)
            out["scalar_only_limit"].append(dict(Gent_Jm=jm,bulk_to_shear_ratio=ratio,
                J=ref["J"],relative_stress_difference_to_incompressible=abs(ref["P"]/P_inf-1)))
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
