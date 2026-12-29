"""Independent prescribed-pose two-layer fiber friction benchmark."""
import numpy as np, json, resource,time,sys
from fibernet import StructureGraph
from fibernet.sim.interlayer_fiber_contact import prepare_interlayer_friction
def run(n,steps,mu,h=.4e-6):
    t=time.perf_counter();rng=np.random.default_rng(398)
    rows=np.arange(n*n).reshape(n,n);x,y=np.indices((n,n))*4e-6
    p=np.column_stack((x.ravel(),y.ravel(),np.zeros(n*n)))
    p[:,:2]+=rng.uniform(-.12e-6,.12e-6,(n*n,2))
    q=np.column_stack((x.ravel(),y.ravel(),np.full(n*n,2.05e-6)))
    q[:,:2]+=rng.uniform(-.12e-6,.12e-6,(n*n,2))
    a=np.column_stack((rows[:,:-1].ravel(),rows[:,1:].ravel()))
    b=np.column_stack((rows[:-1,:].ravel(),rows[1:,:].ravel()))+n*n
    edges=np.r_[a,b];points=np.r_[p,q];radii=rng.uniform(.70e-6,.80e-6,len(edges))
    ni=[2**130+3*int(k) for k in rng.permutation(len(points))]
    ei=[2**140+5*int(k) for k in rng.permutation(len(edges))]
    g=StructureGraph.from_numpy(points,edges,radii,dimension=3,node_ids=ni,edge_ids=ei,tolerance=1e-12)
    owner=prepare_interlayer_friction(g,group_a_edge_ids=ei[:len(a)],group_b_edge_ids=ei[len(a):],length_unit='m',sample_spacing_m=h,motion_limit_m=1.5e-6,normal_density_N_per_m3=8e11,tangent_density_N_per_m3=8e11,friction_coefficient=mu)
    upper=set(ni[n*n:]);up=np.asarray([k in upper for k in owner.node_ids]);U=np.zeros((len(up),3));spin=np.zeros_like(U);state=owner.initial_state()
    path=np.r_[np.column_stack((np.zeros(steps),np.linspace(0,-.70e-6,steps+1)[1:])),np.column_stack((np.linspace(0,.60e-6,steps+1)[1:],np.full(steps,-.70e-6))),np.column_stack((np.full(steps,.60e-6),np.linspace(-.70e-6,.15e-6,steps+1)[1:]))]
    print(json.dumps(dict(stage='start',n=n,edges=len(edges),candidate_pairs=owner.candidate_count,h_m=h,mu=mu,steps=len(path),elapsed=time.perf_counter()-t)),flush=True)
    cmd=np.zeros(2);prev=np.zeros(2);D=W=peak=worst=0.;active=0;force_err=moment_err=0.
    for i,c in enumerate(path):
        U[up,0]=c[0];U[up,2]=c[1];z=owner.trial(state,node_ids=owner.node_ids,displacement_m=U,spin_increment_rad=spin)
        f=-z.forces_N[up].sum(0)[[0,2]];W+=.5*(f+prev)@(c-cmd);D+=z.dissipation_J;E=z.normal_energy_J+z.spring_energy_J
        state=z.state;cmd=c;prev=f;peak=max(peak,abs(W),E+D);worst=max(worst,abs(W-E-D));active=max(active,z.active_samples)
        force_err=max(force_err,z.force_balance_relative);moment_err=max(moment_err,z.moment_balance_relative)
        if i%max(1,steps//2)==0 or i==len(path)-1:print(json.dumps(dict(stage='accepted',i=i+1,D_J=D,W_J=W,E_J=E,active=z.active_samples,elapsed=time.perf_counter()-t)),flush=True)
    assert z.active_samples==0 and z.spring_energy_J==0 and z.normal_energy_J==0
    if mu==0:assert D==0.
    if worst/max(peak,1e-30)>.05:raise ValueError('underresolved load-path work')
    print(json.dumps(dict(stage='final',edges=len(edges),nodes=len(points),h_m=h,mu=mu,steps=len(path),D_J=D,W_J=W,work_defect=worst/peak,peak_active=active,force_relative=force_err,moment_relative=moment_err,elapsed=time.perf_counter()-t,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)),flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--side',type=int,default=8)
    parser.add_argument('--steps-per-leg',type=int,default=16)
    parser.add_argument('--friction',type=float,default=.35)
    parser.add_argument('--spacing-m',type=float,default=.4e-6)
    args=parser.parse_args()
    if not 2<=args.side<=128 or not 8<=args.steps_per_leg<=64:
        parser.error('side in [2,128] and steps-per-leg in [8,64]')
    run(args.side,args.steps_per_leg,args.friction,args.spacing_m)
