"""Synthetic steady thermoelastic/resistor feedback, SI, no fit.

One-way: cold electrical conductance, but temperature and mechanical
deformation are still computed. Next enable the temperature law, then
the deformed electrical length. Electrical area and reference thermal
conduction stay fixed. Mechanical forces come from constrained thermal
expansion, with no applied external mechanical force. Thermal decay is local only, not
a claim about basins of attraction or uniqueness.
"""
import json
from numbers import Real
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import root
from fibernet import StructureGraph
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.linear_transport import solve_linear_transport

X=1e-3*np.array([[0,0,0],[1,0,0],[.46,.35,.20],[.56,-.31,.11],[.47,.02,-.32]])
ends=np.array([(0,2),(2,1),(0,3),(3,1),(0,4),(4,1),(2,3),(3,4),(4,2)])
a,b=ends.T
ids=[2**54+i for i in range(len(X))]
es=[2**55+i for i in range(len(a))]
d0=X[b]-X[a]
L=np.linalg.norm(d0,axis=1)
R=np.array([21,18,14,20,18,22,10,10,12])*1e-6
E=240e6
area=np.pi*R**2
alpha=np.array([2,1,3,1,2,2,1,2,1])*1.2e-4
rho=np.array([6,8,11,5,8,7,35,36,36])*1e-6
beta=.005
B=np.eye(len(X))[b]-np.eye(len(X))[a]
N=abs(B)/2
thermal_conductivity_W_mK=120.
capacity_J_per_K=1e-4
H=B.T@((thermal_conductivity_W_mK*area/L)[:,None]*B)
# Explicit ambient links (electrodes also held at ambient).
ambient_sink_W_per_K=np.array([0,0,1.6e-5,2e-5,2.6e-5])
H+=np.diag(ambient_sink_W_per_K)
beam=BeamFrameFEM(E,.3)
K=beam.solve_3d(ends.T,X,R,fixed_nodes=np.array([0,1]),damping=0.)['K'][12:,12:].toarray()
fact=cho_factor(K)
def graph(P):
    return StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=p.tolist()) for i,p in zip(ids,P)],
           edges=[dict(id=e,node_i=ids[i],node_j=ids[j],radius=float(r)) for e,(i,j),r in zip(es,ends,R)]))

def mechanics(T):
    f=B.T@((E*area*alpha*(N@T))[:,None]*d0/L[:,None])
    f6=np.pad(f,((0,0),(0,3))).ravel()[12:]
    u=cho_solve(fact,f6)
    np.testing.assert_allclose(K@u,f6,atol=1e-13)
    return np.r_[np.zeros((2,3)),u.reshape(-1,6)[:,:3]]

def _checked_conductance(g):
    if np.ma.isMaskedArray(g) or (isinstance(g,(tuple,list)) and any(np.ma.isMaskedArray(x) for x in g)):
        raise ValueError("unmasked conductances required")
    raw=np.asarray(g,dtype=object)
    if raw.ndim>1 or not raw.size or any(not isinstance(x,Real) or isinstance(x,(bool,np.bool_)) for x in raw.flat):
        raise ValueError("conductances must be positive finite numbers")
    g=np.asarray(raw,float)
    if not np.isfinite(g).all() or np.any(g<=0):
        raise ValueError("conductances must be positive finite numbers")
    return g

def run(mode,feedback,temperature_feedback=True):
    if not isinstance(mode,str) or mode not in ("voltage","current"):
        raise ValueError("mode must be 'voltage' or 'current'")
    if type(feedback) is not bool or type(temperature_feedback) is not bool:
        raise ValueError("feedback flags must be bool")
    def state(free):
        T=np.r_[0.,0.,free]
        if not np.isfinite(T).all() or np.max(abs(T))>140:
            raise ValueError("out of bounded proof domain")
        u=mechanics(T)
        P=X+u if feedback else X
        length=np.linalg.norm(P[b]-P[a],axis=1)
        g=_checked_conductance(area/(rho*(1+beta*temperature_feedback*(N@T))*length))
        G=graph(P)
        def solve(V):
            return solve_linear_transport(G,dict(zip(es,g)),{ids[0]:0.,ids[1]:V},length_unit='m')
        r=solve(1.)
        effective=float(_checked_conductance(r.dissipated_power_W))
        V=.85 if mode=='voltage' else .85*r0/effective
        r=solve(V)
        injections=dict(zip(r.node_ids,r.node_injection_A))
        target=.85*r0 if mode=="current" else V*effective
        np.testing.assert_allclose([injections[ids[1]],-injections[ids[0]]],target,rtol=1e-11)
        np.testing.assert_allclose([injections[k] for k in ids[2:]],0,atol=1e-12)
        # Direct G*dV² is independent of solver power report. Heat is
        # deposited half to each endpoint, including heat at the thermostat.
        volt=dict(zip(r.node_ids,r.voltage_V))
        p=g*(B@np.array([volt[k] for k in ids]))**2
        source=N.T@p
        resid=H@T-source
        rejection=float(ambient_sink_W_per_K@T-resid[:2].sum())
        np.testing.assert_allclose([p.sum(),rejection-resid[2:].sum(),r.boundary_power_W],r.dissipated_power_W,rtol=1e-7,atol=1e-11)
        return resid[2:],u,p.sum(),V
    G=graph(X)
    r0=solve_linear_transport(G,dict(zip(es,_checked_conductance(area/(rho*L)))),{ids[0]:0.,ids[1]:1.},length_unit='m').dissipated_power_W
    r0=float(_checked_conductance(r0))
    sol=root(lambda t:state(t)[0]*1e5,[10,10,10])
    f,u,p,V=state(sol.x)
    if not sol.success or min(sol.x)<0 or np.linalg.norm(f,np.inf)>1e-10:
        raise ValueError("no qualified steady state")
    h=1e-3
    J=np.array([(state(sol.x+x*h)[0]-state(sol.x-x*h)[0])/(2*h) for x in np.eye(3)]).T
    # Positive-real spectrum of loss Jacobian implies local decay for the
    # explicitly chosen uniform positive nodal capacities.
    h/=2
    J2=np.array([(state(sol.x+x*h)[0]-state(sol.x-x*h)[0])/(2*h) for x in np.eye(3)]).T
    np.testing.assert_allclose(J,J2,rtol=2e-7,atol=1e-11)
    eigen=np.linalg.eigvals(J2)/capacity_J_per_K
    return dict(mode=mode,geometry_feedback=feedback,temperature_feedback=temperature_feedback,delta_K=sol.x.tolist(),power_W=p,V=V,I=p/V,
                peak_u_um=np.linalg.norm(u,axis=1).max()*1e6,heat_residual_W=np.linalg.norm(f,np.inf),
                minimum_decay_rate_per_s=min(eigen.real))

if __name__=="__main__":
    for mode in ("voltage","current"):
        print(json.dumps(run(mode,False,False)))
        for feedback in (False,True):
            print(json.dumps(run(mode,feedback)))
