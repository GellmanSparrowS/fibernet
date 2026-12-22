"""Fixed prescribed charge, bare grounded plane and a linear reference beam.

Only the electric geometry is updated. This follows a local equilibrium
branch, not a full geometrically exact beam, contact, voltage or deposition model.
Charge outputs are absolute primary-fiber charges; a sign flip changes net charge."""
import json
import numpy as np
from scipy.constants import epsilon_0
from scipy.linalg import cholesky,cho_factor,cho_solve
from scipy.optimize import root,brentq, minimize_scalar
from fibernet import StructureGraph
from fibernet.utils.geometry import segment_distance
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim import prepare_nodal_controls
from fibernet.sim.electrostatics import GroundedPlanarCollector,evaluate_electrostatic_loads

Q=1e-13
ELL=440e-6
H=24e-6
R=2e-6


def oracle():
    # One horizontal rigid charge mode translating on a positive spring; the
    # finite line/image force is exact for a uniform reference charge.
    spring=.01
    def load(h):
        return 2*Q**2/(4*np.pi*epsilon_0*(2*h)*(np.hypot(ELL,2*h)+2*h))
    def scaling(w): return spring*w/load(H-w)
    lim=minimize_scalar(lambda w:-scaling(w*1e-6),bounds=(0,1e6*(H-R)),
                        method='bounded',options={'xatol':1e-8})
    w=lim.x*1e-6
    s=.9*scaling(w)
    roots=[brentq(lambda d:scaling(d)-s,a,b,xtol=1e-14)
           for a,b in ((0.,w),(w,H-R))]
    tangents=[spring+s*(load(H-d+1e-10)-load(H-d-1e-10))/(2e-10) for d in roots]
    # Existing electrostatics independently computes the same load at the two heights.
    for d in (w,*roots):
        g=StructureGraph(dimension=3); a=g.add_node([0,0,H-d]); b=g.add_node([ELL,0,H-d])
        e=g.add_edge(a,b,radius=R)
        z=evaluate_electrostatic_loads(g,{e:Q},{e:0},length_unit='m',
            collector=GroundedPlanarCollector()).forces_N[:,2].sum()
        np.testing.assert_allclose(z,-load(H-d),rtol=2e-7,atol=1e-20)
    if not tangents[0]>0>tangents[1]:
        raise RuntimeError('oracle did not show opposite branch stability')
    return dict(fold_um=w*1e6,fold_q_pC=np.sqrt(scaling(w))*Q*1e12,
                roots_um=(np.array(roots)*1e6).tolist(),tangents_N_m=tangents,
                frozen_at_90pct_um=s*load(H)/spring*1e6)


class Trial:
    def __init__(self,n,q_ratio=None,tie=True):
        if type(n) is not int or n not in (6,12):
            raise ValueError("use six or twelve elements per fiber")
        if q_ratio not in (None,.3,-.3):
            raise ValueError("unsupported charge distribution")
        self.n=n
        paired=q_ratio is not None
        self.X=np.c_[np.linspace(0,ELL,n+1),np.zeros(n+1),np.full(n+1,H)]
        self.ends=list(zip(range(n),range(1,n+1)))
        weights=[Q/n]*n
        parents=[0]*n
        self.fixed=[0]
        if paired:
            self.X=np.r_[self.X,self.X+[0.,22e-6,12e-6]]
            h=n+1
            self.fixed.append(h)
            self.ends.extend((j+h,j+h+1) for j in range(n))
            weights.extend([q_ratio*Q/n]*n)
            parents.extend([1]*n)
        self.radii=[R]*len(self.ends)
        if paired and tie:
            self.ends.append((n//2,n+1+n//2))
            weights.append(0.)
            parents.append(2)
            self.radii.append(1.15e-6)
        self.nodes=[2**54+1+i for i in range(len(self.X))]
        self.ids=[2**55+1+i for i in range(len(self.ends))]
        self.charge=dict(zip(self.ids,weights))
        self.parents=dict(zip(self.ids,parents))
        self.moving=np.array([j for j in range(len(self.X)) if j not in self.fixed])
        self.tip=3*(n-1)+2
        graph=self.graph(self.X)
        beam=BeamFrameFEM(220e6,.3)
        data=beam.graph_to_fem_input(graph,dim=3)
        np.testing.assert_array_equal(data['node_pos'],self.X)
        controls=prepare_nodal_controls(graph,fixed_node_ids=[self.nodes[j] for j in self.fixed])
        K=beam.solve_3d(data['edge_index'],data['node_pos'],data['radii'],
                        **controls.fem_kwargs(graph),damping=0.)['K']
        # Balanced rotations condensed exactly at each translational state.
        free=(6*self.moving[:,None]+np.arange(6)).ravel()
        K=K[free,:][:,free].toarray()
        take=(6*np.arange(len(self.moving))[:,None]+np.arange(3)).ravel()
        rot=take+3
        self.K=K[np.ix_(take,take)]-K[np.ix_(take,rot)]@cho_solve(
            cho_factor(K[np.ix_(rot,rot)]),K[np.ix_(rot,take)])
        self.C=cho_solve(cho_factor(self.K),np.eye(len(take)))
        self.L=cholesky(self.K,lower=True)
        self.f0,_=self.load(np.zeros(3*len(self.moving)))

    def graph(self,xyz):
        return StructureGraph.from_dict(dict(dimension=3,
          nodes=[dict(id=k,position=p.tolist()) for k,p in zip(self.nodes,xyz)],
          edges=[dict(id=k,node_i=self.nodes[a],node_j=self.nodes[b],radius=r)
                 for k,(a,b),r in zip(self.ids,self.ends,self.radii)]))

    def load(self,u):
        if not np.isfinite(u).all() or np.max(abs(u))>100:
            raise ValueError("unresolved trial displacement")
        coords=self.X.copy()
        coords[self.moving]+=u.reshape(-1,3)*1e-6
        if coords[:,2].min()-R<2e-6:
            raise ValueError('below guarded surface gap; no continuation through contact')
        if len(self.fixed)==2:
            first,second=self.ends[:self.n],self.ends[self.n:2*self.n]
            gap=min(segment_distance(*coords[[a,b,c,d]])[0]-2*R
                    for a,b in first for c,d in second)
            if not np.isfinite(gap) or gap<=2e-6:
                raise ValueError("below guarded inter-fiber capsule clearance")
        q=evaluate_electrostatic_loads(self.graph(coords),self.charge,self.parents,
                    length_unit='m',collector=GroundedPlanarCollector())
        row={k:i for i,k in enumerate(q.node_ids)}
        f=q.forces_N[[row[k] for k in self.nodes]]
        np.testing.assert_allclose(f.sum(axis=0)+q.collector_reaction_N,0.,atol=3e-17)
        if not np.isfinite(f).all() or not np.isfinite(q.potential_J):
            raise ValueError("nonfinite electrostatic output")
        return f[self.moving].ravel(),q.potential_J

    def solve_at(self,w):
        # Displacement continuation avoids the singular load-control Jacobian.
        if not np.isfinite(w) or not 0<w<20:
            raise ValueError("unsupported primary tip displacement")
        w0=-1e6*(self.C@self.f0)[self.tip]
        x0=np.r_[self.C@self.f0*(1e6*w/w0),w/w0]
        def residual(x):
            if not np.isfinite(x).all() or abs(x[-1])>10:
                raise ValueError("unresolved squared charge multiplier")
            f,_=self.load(x[:-1])
            return np.r_[x[:-1]-1e6*x[-1]*(self.C@f),x[self.tip]+w]
        out=root(residual,x0,tol=1e-8)
        if not np.isfinite(out.x).all() or not 0<out.x[-1]<=10 or not np.linalg.norm(residual(out.x),np.inf)<=1e-8:
            raise ValueError('failed displacement branch solve')
        u,k=out.x[:-1],out.x[-1]
        return u,k

    def verify(self,w,jac_step_um=.001):
        u,k=self.solve_at(w)
        f,energy=self.load(u)
        steps=np.eye(len(u))*jac_step_um
        jac=np.stack([(self.load(u+d)[0]-self.load(u-d)[0])/(2e-6*jac_step_um) for d in steps],axis=1)
        if np.linalg.norm(jac-jac.T)>1e-6*np.linalg.norm(jac):
            raise ValueError('non-reciprocal electrostatic derivative')
        # Whiten in the elastic energy metric to avoid axial stiffness dominating
        # the relative mode and to make zero crossing directly interpretable.
        Li=np.linalg.inv(self.L)
        T=np.eye(len(u))-k*Li@((jac+jac.T)/2)@Li.T
        eig=np.linalg.eigvalsh(T)[0]
        D=np.linspace(.1,1.,len(u)); D/=np.linalg.norm(D)
        ep=self.load(u+.001*D)[1]; em=self.load(u-.001*D)[1]
        work=abs((ep-em)/2e-9+f@D)/max(1e-20,abs(f@D))
        r=np.linalg.norm(self.K@(u*1e-6)-k*f)/np.linalg.norm(k*f)
        if not np.isfinite([work,r,eig]).all() or max(work,r)>1e-5:
            raise ValueError('unresolved energy gradient or force residual')
        return dict(w_um=w,primary_absolute_charge_pC=np.sqrt(k)*Q*1e12,
                    min_gap_um=min(1e6*(H-R),min(1e6*(self.X[self.moving,2]-R)+u[2::3])),
                    max_displacement_over_span=float(np.max(np.linalg.norm(u.reshape(-1,3),axis=1))/(1e6*ELL)),
                    frozen_w_um=-1e6*k*(self.C@self.f0)[self.tip],
                    min_elastic_scaled_tangent=eig,electro_energy_error=work,
                    force_relative_residual=r)


if __name__=='__main__':
    import sys
    print('rigid-line oracle',json.dumps(oracle()),flush=True)
    for n in list(map(int,sys.argv[1:])) or [6]:
        a=Trial(n)
        coarse=[a.verify(w) for w in (7.,12.,17.)]
        if coarse[0]['min_elastic_scaled_tangent']<=0 or coarse[-1]['min_elastic_scaled_tangent']>=0:
            raise ValueError('fold not bracketed')
        turn=minimize_scalar(lambda w:-a.solve_at(w)[1],bounds=(7.,17.),
                             method='bounded',options={'xatol':.0003})
        record=a.verify(turn.x)
        if abs(record["min_elastic_scaled_tangent"])>2e-4:
            raise ValueError("stationary load and near-null tangent disagree")
        if n==6:
            half=a.verify(turn.x,jac_step_um=.0005)
            if abs(half["min_elastic_scaled_tangent"]-record["min_elastic_scaled_tangent"])>2e-6:
                raise ValueError("fold tangent did not settle under step refinement")
            peak=a.solve_at(turn.x)[1]
            target=.975*peak
            pair=[a.verify(brentq(lambda w:a.solve_at(w)[1]-target,left,right,xtol=2e-5))
                  for left,right in ((7.,turn.x),(turn.x,19.))]
            if not pair[0]["min_elastic_scaled_tangent"]>0>pair[1]["min_elastic_scaled_tangent"]:
                raise ValueError("same charge pair did not resolve distinct stability")
        else:
            half,pair=None,None
        print(json.dumps(dict(n=n,coarse=coarse,fold=record,half_tangent_step=half,
                              equal_charge_pair=pair)),flush=True)
