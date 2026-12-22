"""Transfer low-stretch material fits to new 3D periodic tensile trusses.

Four synthetic cells are held out from the calibration, including an
identical-topology geometry control and an identical-node topology control.
Compare low and higher mixed tensile paths. The higher range extrapolates;
this is discrete redistribution, not a continuum localization calculation.
Optionally refit one NH modulus to a held-out Pxx as a retrospective
diagnostic. That result must not be counted as a held-out prediction.
"""
from argparse import ArgumentParser
from itertools import combinations, product

import numpy as np
from scipy.optimize import brentq

if __package__:
    from . import periodic_axial_material_selection as selection
    from .periodic_axial_hyperelastic import Material, StructureGraph
else:
    import periodic_axial_material_selection as selection
    from periodic_axial_hyperelastic import Material, StructureGraph


L = .004
MIXED = np.array([[.60, .19, -.28], [.19, .84, .14], [-.28, .14, 1.]])


def heldout_cell(seed, topology, theta):
    E,nu,alpha = np.exp(theta[0]),theta[1],theta[2]
    base = 2**54+151
    template = np.array([[0.,0.,0.],[.5,.5,.5],[0.,.5,.5],[.5,0.,.5]])
    jitter = np.random.default_rng(seed).uniform(-.035,.035,template.shape)
    jitter[0] = 0.
    nodes = [dict(id=base+i,position=(L*x).tolist()) for i,x in enumerate(template+jitter)]
    edges,shifts,jm,unknown = [],{},{},set()
    for p,(i,j) in enumerate(combinations(range(len(nodes)),2)):
        raw = template[j]-template[i]
        images = tuple(product(*[(0,-1) if v==.5 else ((0,1) if v==-.5 else (0,)) for v in raw]))
        omit = set()
        if len(images)>=4 and (p+topology)%3==0:
            k=(p*5+topology)%(len(images)//2)
            omit={k,len(images)-1-k}
        for k,shift in enumerate(images):
            if k in omit:
                continue
            eid=base+300+10*p+k
            changed=(k+p)%3!=0
            if changed:
                unknown.add(eid)
            # Per-ID draw is identical on bars common to multiple controls.
            radius=42e-6*(1+np.random.default_rng(np.random.SeedSequence([4900,p,k])).uniform(-.11,.11))
            material=Material(youngs_modulus=E if changed else 51e6*(1+.07*p),
                              poissons_ratio=nu if changed else .36)
            edges.append(dict(id=eid,node_i=base+i,node_j=base+j,radius=radius,material=material.to_dict()))
            shifts[eid]=shift
            jm[eid]=.55 if changed else 1.15+.11*p
    graph=StructureGraph.from_dict(dict(dimension=3,nodes=nodes,edges=edges))
    return selection._NestedCell(graph,np.full(3,L),shifts,jm,unknown_ids=unknown,alpha=alpha)


def _scalar_lateral_oracle(stretch,E,nu,jm):
    """Independent scalar root and raw invariant; these samples stay inside locking."""
    mu,K=E/(2*(1+nu)),E/(3*(1-2*nu))
    def terms(y):
        J=np.exp(y)
        a,c=stretch**2*np.exp(-2*y/3),np.exp(y/3)/stretch
        q=a+2*c-3.
        z=1. if jm is None else 1-q/jm
        if z<=0.:
            raise ValueError("independent scalar verification left its Gent domain")
        return J,a,c,q,z
    def residual(y):
        J,a,c,_,z=terms(y)
        return K*J*(J-1)-mu*(a-c)/(3*z)
    y=brentq(residual,0.,3*np.log(stretch),xtol=1e-14)
    J,a,c,q,z=terms(y)
    W=.5*mu*q if jm is None else -.5*mu*jm*np.log1p(-q/jm)
    return W+.5*K*(J-1)**2,mu*(a-c)/(stretch*z)


def audit_members(cell,F,u,state):
    """Reconstruct global lift, vector force, original-volume stress and energy."""
    U,P,_,_,_,_,_=state
    row={k:i for i,k in enumerate(sorted(cell.graph.nodes))}
    micro=np.vstack((np.zeros(3),u.reshape(-1,3)))
    sums=np.zeros_like(micro)
    energy=[]; force=[]; lengths=[]
    for eid,unknown in zip(cell.ids,cell._unknown):
        e=cell.graph.edges[eid]
        i,j=row[e.node_i],row[e.node_j]
        a,b=(cell.graph.nodes[k].position for k in (e.node_i,e.node_j))
        d=b-a+cell.box*np.asarray(cell.shift[eid])
        x=F@d+micro[j]-micro[i]
        l0,l=np.linalg.norm(d),np.linalg.norm(x)
        jlim=(None if cell._alpha==0. else 1/cell._alpha) if unknown else cell.jm[eid]
        w,stress=_scalar_lateral_oracle(l/l0,e.material.youngs_modulus,e.material.poissons_ratio,jlim)
        A=np.pi*e.radius**2
        f=A*stress*x/l
        sums[i]-=f
        sums[j]+=f
        energy.append(A*l0*w); force.append(f); lengths.append(d)
    q=np.asarray(force).T@np.asarray(lengths)/cell.v
    error=(abs(np.sum(energy)/U-1.),np.linalg.norm(q-P)/np.linalg.norm(P),np.linalg.norm(sums,np.inf))
    if max(error[:2])>2e-8 or error[2]>1e-10:
        raise RuntimeError(f"unresolved independent energy, Piola or nodal balance: {error}")
    return np.asarray(energy),np.linalg.norm(force,axis=1),error


def response(seed,topology,theta,F):
    cell=heldout_cell(seed,topology,theta)
    u,state,_=cell.equilibrate(F,"finite_gent",nstep=7)
    W,f,error=audit_members(cell,F,u,state)
    relaxation=cell.state(F,np.zeros_like(u),"finite_gent")[0]-state[0]
    if relaxation < -1e-10*state[0]:
        raise RuntimeError("relaxation raised the constrained energy")
    return cell,u,state,W,f,relaxation


def compare(a,b):
    ga,u,qa,W,fa,ra=a
    gb,v,qb,V,fb,rb=b
    if ga.ids!=gb.ids or not np.array_equal(ga.d,gb.d) or not np.array_equal(ga.a,gb.a):
        raise ValueError("expected identical geometry and sections across constitutive alternatives")
    return (np.linalg.norm(qb[1]-qa[1])/np.linalg.norm(qa[1]),
            max(abs(fb-fa))/max(fa),1e6*np.linalg.norm(v-u)/np.sqrt(len(u)),
            .5*np.sum(abs(V/V.sum()-W/W.sum())),1e6*ra,1e6*rb)


def check_macro_work(seed,topology,theta,F,answer):
    D=np.array([[.54,.19,-.09],[.14,-.2,.02],[-.1,.04,.36]])
    h=2e-6
    minus,plus=(response(seed,topology,theta,F+a*h*D)[2][0] for a in (-1.,1.))
    numerical=(plus-minus)/(2*h*answer[0].v)
    exact=np.sum(answer[2][1]*D)
    error=abs(numerical/exact-1.)
    if error>2e-6:
        raise RuntimeError(f"unresolved relaxed-cell virtual work: {error}")
    return error


def main(retrospective):
    observe=selection.observation_model()
    rows=selection.measured_path(.12)
    sig=selection.design.noise_sigma(rows)
    y=observe(selection.TRUTH,rows,6)
    gent,cg=selection.fit(observe,rows,y,sig)
    nh,cn=selection.fit(observe,rows,y,sig,alpha=0.)
    print(f"Clean low-range calibration excess weighted squared residual (NH − Gent): {cn-cg:.4g}")
    print("Only numbers headed 'held out' are predictions; high amplitude 0.32 extrapolates.")
    for seed,topology in ((91,0),(91,1),(127,0),(188,1)):
        for amplitude in (.085,.32):
            F=np.eye(3)+amplitude*MIXED
            a,b=(response(seed,topology,t,F) for t in (gent,nh))
            p,f,d,tv,ra,rb=compare(a,b)
            print(f"held out cell {seed}/{topology} amplitude {amplitude:.3f}: "
                  f"Piola error {p:.2%}, maximum member-force discrepancy / Gent peak {f:.2%}, "
                  f"nonaffine displacement-component RMS difference {d:.2f} um, normalized member-energy TV {tv:.2%}, "
                  f"affine energy relief Gent/NH {ra:.2f}/{rb:.2f} uJ")
            if (seed,topology,amplitude)==(91,0,.32):
                print("  independent macro work errors:",
                      check_macro_work(seed,topology,gent,F,a),check_macro_work(seed,topology,nh,F,b))
                if retrospective:
                    target=a[2][1][0,0]
                    def pxx(logE):
                        c=heldout_cell(seed,topology,(logE,nh[1],0.))
                        return c.equilibrate(F,"finite_gent",nstep=7)[1][1][0,0]
                    logE=brentq(lambda e:pxx(e)-target,np.log(38e6),np.log(95e6),xtol=1e-10)
                    other=response(seed,topology,(logE,nh[1],0.),F)
                    err=abs(other[2][1][0,0]/target-1.)
                    if err>1e-9:
                        raise RuntimeError("same-Pxx diagnostic not resolved")
                    p,f,d,tv,ra,rb=compare(a,other)
                    print(f"  retrospective, NOT held out: Pxx error {err:.2g}, remaining full Piola error {p:.2%}, "
                          f"member-force discrepancy {f:.2%}, nonaffine displacement-component RMS difference {d:.2f} um, energy TV {tv:.2%}")


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--retrospective",action="store_true",help="diagnostic single-state NH retuning to the held-out Pxx")
    main(cli.parse_args().retrospective)
