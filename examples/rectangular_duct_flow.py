"""Rectangular duct: distinguish wall representation from the flow solve.

Only for this x-invariant, fully developed duct do open gradient-weak
pressure caps and periodic pressure-gradient driving share the same
continuum conductance. The open solver does not support periodic pores.
Run with --conforming to add the optional NGSolve comparison.
"""
import itertools,json,time
import numpy as np
from fibernet.sim.voxel_pore import solve_periodic_voxel_permeability
box=np.array([2.2,1.1,1.1])
width,height=.683,.293
origin=np.array([0.,.137,.202])
extent=np.array([box[0],width,height])
eta=.001
dp=1.

def exact(w,h):
    n=np.arange(1,1000,2)
    w,h=sorted((w*1e-3,h*1e-3),reverse=True)
    rect=1-192*h/(np.pi**5*w)*sum(np.tanh(n*np.pi*w/(2*h))/n**5)
    return w*h**3*rect/12

truth=exact(width,height)
def conforming(shape):
    from fibernet.io.tet4_meshio import Tet4Bundle
    from fibernet.sim.tet4_open_stokes import solve_open_pressure_stokes
    axes=[np.linspace(x,x+span,count+1) for x,span,count in zip(origin,extent,shape)]
    idx=list(itertools.product(*(range(n+1) for n in shape)))
    row={q:i for i,q in enumerate(idx)}
    pts=np.array([[axes[k][q[k]] for k in range(3)] for q in idx])
    tets=[]
    for q in itertools.product(*(range(n) for n in shape)):
        for p in itertools.permutations(range(3)):
            v=list(q); tet=[row[q]]
            for k in p:
                v[k]+=1;tet.append(row[tuple(v)])
            tets.append(tet)
    bundle=Tet4Bundle(pts,np.array(tets),np.arange(len(pts)),np.arange(len(tets)),
         np.ones(len(tets),dtype=int),{1:dict(young_modulus_pa=1e6,poisson_ratio=.3)},'mm')
    tic=time.perf_counter()
    r=solve_open_pressure_stokes(bundle,viscosity_Pa_s=eta,pressure_drop_Pa=dp,solver='direct')
    q=r.axial_flow_m3_s
    return dict(shape=shape,tets=len(tets),seconds=time.perf_counter()-tic,
        physical_error_pct=100*(q*eta*box[0]*1e-3/dp/truth-1),q_m3_s=q,
        mass_error=r.cap_mass_relative_error,
        power_relative=abs(r.dissipated_power_W/(dp*q)-1))


def voxel(n,offset):
    y=(np.arange(n)+offset)*box[1]/n
    z=(np.arange(n)+offset)*box[2]/n
    a=(y>=origin[1])&(y<origin[1]+width)
    b=(z>=origin[2])&(z<origin[2]+height)
    fluid=np.broadcast_to(a[:,None]&b,(n,n,n)).copy()
    tic=time.perf_counter()
    r=solve_periodic_voxel_permeability(fluid,box,length_unit='mm')
    value=r.permeability_m2[0,0]*np.prod(box[1:])*1e-6
    represented=exact(a.sum()*box[1]/n,b.sum()*box[2]/n)
    return dict(n=n,offset=offset,seconds=time.perf_counter()-tic,
                 physical_error_pct=100*(value/truth-1),
                 sampled_width_error_pct=100*(value/represented-1),
                 energy_error=r.max_energy_relative_error)

def slit_control(n,offset):
    """Independent discrete oracle for a slit with no lateral sidewalls."""
    dz=box[2]/n
    z=(np.arange(n)+offset)*dz
    layers=(z>=origin[2])&(z<origin[2]+height)
    mask=np.broadcast_to(layers,(n,n,n)).copy()
    r=solve_periodic_voxel_permeability(mask,box,length_unit='mm')
    m=int(layers.sum())
    dz*=1e-3
    period=box[2]*1e-3
    return r.permeability_m2[0,0], ((m*dz)**3/12+m*dz**3/6)/period


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conforming",action="store_true")
    args=parser.parse_args()
    for n in (24,48):
        for offset in (.5,.81):
            print(json.dumps(voxel(n,offset)))
    if args.conforming:
        try:
            import ngsolve
            if ngsolve.__version__!="6.2.2608":
                raise ImportError("requires NGSolve 6.2.2608")
        except (ImportError,OSError) as exc:
            print(json.dumps(dict(conforming_skipped=str(exc))))
        else:
            for shape in ((6,3,2),(10,5,3),(14,7,4)):
                print(json.dumps(conforming(shape)))


if __name__=="__main__":
    main()
