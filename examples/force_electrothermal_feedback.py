"""Synthetic steady thermoelastic/resistor feedback, SI, no fit.

One-way: cold electrical conductance, but temperature and mechanical
deformation are still computed. Next enable the temperature law, then
the deformed electrical length. Electrical area and reference thermal
conduction stay fixed. Baseline mechanical forces come from constrained
thermal expansion, without an applied external force. Thermal decay is
local only, not a claim about basins of attraction or uniqueness. The optional strain
study uses fixed reference mechanical sections, and compares constant
transport area with a synthetic per-edge volume-preserving area law.
Only the optional updated thermal model uses the changed thermal length
and area; sinks stay fixed.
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
Kfull=beam.solve_3d(ends.T,X,R,fixed_nodes=np.array([0,1]),damping=0.)['K']
K=Kfull[12:,12:].toarray()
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

def _imposed_mechanics(T, displacement):
    force=B.T@((E*area*alpha*(N@T))[:,None]*d0/L[:,None])
    rhs=np.pad(force,((0,0),(0,3))).ravel()
    u=np.zeros(rhs.size)
    u[6]=displacement
    u[12:]=cho_solve(fact,rhs[12:]-Kfull[12:,:12]@u[:12])
    reaction=Kfull@u-rhs
    np.testing.assert_allclose(reaction[12:],0,atol=1e-12)
    np.testing.assert_allclose(reaction.reshape(-1,6)[:,:3].sum(0),0,atol=1e-12)
    # Differentiate the reduced mechanical potential with temperature held.
    du=np.zeros_like(u)
    du[6]=1.
    du[12:]=cho_solve(fact,-Kfull[12:,6].toarray().ravel())
    def energy(q):
        return .5*q@(Kfull@q)-q@rhs
    h=1e-8
    np.testing.assert_allclose((energy(u+h*du)-energy(u-h*du))/(2*h),
                               reaction[6],atol=1e-10)
    return u.reshape(-1,6)[:,:3], float(reaction[6])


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

def run(mode,feedback,temperature_feedback=True,*, displacement_m=None,
        preserve_volume=False, update_thermal=False):
    if not isinstance(mode,str) or mode not in ("voltage","current"):
        raise ValueError("mode must be 'voltage' or 'current'")
    if type(feedback) is not bool or type(temperature_feedback) is not bool:
        raise ValueError("feedback flags must be bool")
    strain_study=displacement_m is not None
    if type(preserve_volume) is not bool or type(update_thermal) is not bool:
        raise ValueError("transport geometry flags must be bool")
    if strain_study:
        if (not isinstance(displacement_m,Real) or isinstance(displacement_m,(bool,np.bool_))
                or not 0 <= displacement_m <= .02*X[1,0] or not feedback):
            raise ValueError("bounded tensile displacement requires geometry feedback")
    elif preserve_volume or update_thermal:
        raise ValueError("transport geometry law options require explicit displacement")
    def state(free):
        T=np.r_[0.,0.,free]
        if not np.isfinite(T).all() or np.max(abs(T))>140:
            raise ValueError("out of bounded proof domain")
        u,reaction=(_imposed_mechanics(T,displacement_m) if strain_study else (mechanics(T),None))
        P=X+u if feedback else X
        length=np.linalg.norm(P[b]-P[a],axis=1)
        local_area=area*L/length if preserve_volume else area
        g=_checked_conductance(local_area/(rho*(1+beta*temperature_feedback*(N@T))*length))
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
        node_voltage=np.array([volt[k] for k in ids])
        if strain_study:
            Y=B.T@(g[:,None]*B)
            dense=np.r_[0.,V,np.linalg.solve(Y[2:,2:],-Y[2:,1]*V)]
            np.testing.assert_allclose(node_voltage,dense,atol=2e-15)
        p=g*(B@node_voltage)**2
        source=N.T@p
        heat=(B.T@((thermal_conductivity_W_mK*local_area/length)[:,None]*B)
              +np.diag(ambient_sink_W_per_K)) if update_thermal else H
        resid=heat@T-source
        rejection=float(ambient_sink_W_per_K@T-resid[:2].sum())
        np.testing.assert_allclose([p.sum(),rejection-resid[2:].sum(),r.boundary_power_W],r.dissipated_power_W,rtol=1e-7,atol=1e-11)
        return resid[2:],u,p.sum(),V,reaction
    G=graph(X)
    r0=solve_linear_transport(G,dict(zip(es,_checked_conductance(area/(rho*L)))),{ids[0]:0.,ids[1]:1.},length_unit='m').dissipated_power_W
    r0=float(_checked_conductance(r0))
    sol=root(lambda t:state(t)[0]*1e5,[10,10,10])
    f,u,p,V,reaction=state(sol.x)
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
    result=dict(mode=mode,geometry_feedback=feedback,temperature_feedback=temperature_feedback,delta_K=sol.x.tolist(),power_W=p,V=V,I=p/V,
                peak_u_um=np.linalg.norm(u,axis=1).max()*1e6,heat_residual_W=np.linalg.norm(f,np.inf),
                minimum_decay_rate_per_s=min(eigen.real))

    if strain_study:
        result.update(displacement_m=displacement_m, preserve_volume=preserve_volume,
                      update_thermal=update_thermal, clamp_reaction_N=reaction,
                      cold_loaded_power_W=state(np.zeros(3))[2])
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strain-study",action="store_true",help="run the optional grip displacement comparison")
    if parser.parse_args().strain_study:
        for mode in ("voltage","current"):
            for displacement in (0.,12e-6):
                for volume,thermal in ((False,False),(True,False),(True,True)):
                    print(json.dumps(run(mode,True,displacement_m=displacement,
                                         preserve_volume=volume,update_thermal=thermal)))
    else:
        for mode in ("voltage","current"):
            print(json.dumps(run(mode,False,False)))
            for feedback in (False,True):
                print(json.dumps(run(mode,feedback)))
