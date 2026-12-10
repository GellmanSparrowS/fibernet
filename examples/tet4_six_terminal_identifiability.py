# SPDX-License-Identifier: MIT
"""Distinguish axial strain and two conductivity changes with fixed pads.

Run from the checkout: python -m examples.tet4_six_terminal_identifiability
Use --max-refinement 3 with fibernet[solid-iterative] for cross-grid comparisons.

All six pads remain equipotential; inactive pads float. Each result is a
synthetic local inverse test, not a sensor calibration or a coupled solver.
"""
from dataclasses import replace
import argparse
import json
import numpy as np
from fibernet.examples.tet4_mechanoelectric_looped_network import _lattice,_bundle,_fixture
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_terminal_dc_tet4_cases,solve_dc_tet4


PARAMETERS = ("axial_strain", "log_conductivity_contrast", "common_log_conductivity")
PARAMETER_SCALES = (.005, .01, .05)
DRIVES = ("axial", "transverse_near", "transverse_far")


def run(ref):
    pts,tet=_lattice(refinement=ref); b=_bundle(pts,tet,'stiff_half')
    _,right,fixed,_,length=_fixture(b)
    q=solve_static_tet4(b,forces_by_id={},fixed_dofs_by_id=fixed,
       prescribed_displacements_m_by_id={i:{'x':.01*length} for i in right},solver='banded' if ref == 1 else 'amg-cg')
    assert np.array_equal(q.node_ids,b.node_ids)
    motion=q.displacement_m/.01
    x,y=pts[:,0],pts[:,1]
    # Use the two transverse crosslinks on opposite sides of the material split.
    n=(x>=.5-1e-12)&(x<=1.+1e-12)
    f=(x>=2.-1e-12)&(x<=2.5+1e-12)
    masks=np.stack([x==x.max(),x==x.min(),n&(y==y.max()),n&(y==y.min()),
                    f&(y==y.max()),f&(y==y.min())])
    assert np.max(masks.sum(axis=0))==1 and np.min(masks.sum(axis=1))>=6
    ids=[tuple(map(int,b.node_ids[m])) for m in masks]
    Is=1.e-5*np.array([[1,-1,0,0,0,0],[0,0,1,-1,0,0],[0,0,0,0,1,-1]],float)
    drive=tuple(tuple(row) for row in Is)
    def logR(e,m,g,replay=False):
        mesh=replace(b,points=pts+1e3*e*motion)
        xs=mesh.points[tet]; xf=pts[tet]
        assert np.all(np.linalg.det(xs[:,1:]-xs[:,:1])*np.linalg.det(xf[:,1:]-xf[:,:1])>0)
        sigma={7:np.exp(g+m),19:.8*np.exp(g-m)}
        results=solve_terminal_dc_tet4_cases(mesh,conductivity_S_per_m_by_material=sigma,
                                  electrode_node_ids=ids,current_cases_A=drive)
        out=[]
        for i,r in enumerate(results):
            u=r.terminal_voltage_V.astype(float)
            out.append(np.log((u[2*i]-u[2*i+1])/1e-5))
            if replay:
                dc=solve_dc_tet4(mesh,conductivity_S_per_m_by_material=sigma,solver='cg',
                         electrode_voltage_V_by_id={i0:float(v) for pad,v in zip(ids,u) for i0 in pad})
                np.testing.assert_allclose(masks@dc.electrode_current_into_solid_A,Is[i],rtol=0,atol=5e-13)
                np.testing.assert_allclose(dc.total_joule_power_W,r.total_joule_power_W,rtol=1e-8)
        return np.array(out)
    def jac(h):
        E=h*np.eye(3)
        return np.column_stack([(logR(*v)-logR(*(-v)))/(2*h) for v in E])
    a,b1=jac(1e-4),jac(5e-5)
    np.testing.assert_allclose(a,b1,atol=7e-7,rtol=7e-7)
    np.testing.assert_allclose(a[:,2],-1,atol=1e-7)
    baseline=logR(0.,0.,0.,replay=True)
    held=[]
    for s in ((.003,.008,.04),(-.004,.007,-.02),(.001,-.006,.038)):
        y1=logR(*s,replay=True)-baseline
        # The known states below are not used to construct the local Jacobian.
        recovered=np.linalg.solve(b1,y1)
        held.append(dict(target=s,log_resistance_change=y1.tolist(),abs_error=np.abs(recovered-s).tolist()))
    return dict(tets=len(tet),pad_node_counts=masks.sum(axis=1).tolist(),
        unloaded_log_resistance=baseline.tolist(),
        log_resistance_jacobian=b1.tolist(),det=float(np.linalg.det(b1)),
        scaled_condition=float(np.linalg.cond(b1 * PARAMETER_SCALES)),heldout=held)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-refinement", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    results = [run(ref) for ref in range(1, args.max_refinement + 1)]
    print(json.dumps({"parameters": PARAMETERS, "parameter_scales": PARAMETER_SCALES,
                      "drive_pairs": DRIVES, "meshes": results,
                      "adjacent_grid_transfer": compare_grids(results)},
                     indent=2, allow_nan=False))


def compare_grids(results):
    targets = []
    for low,high in zip(results[:-1],results[1:]):
        A=np.array(low['log_resistance_jacobian'])
        delta=np.array(high['unloaded_log_resistance']) - low['unloaded_log_resistance']
        errs=[]
        for h in high['heldout']:
            est=np.linalg.solve(A,h['log_resistance_change'])
            without=np.linalg.solve(A,delta+h['log_resistance_change'])
            errs.append([np.abs(est-h['target']).tolist(),np.abs(without-h['target']).tolist()])
        errors = np.max(errs, axis=0)
        targets.append(dict(calibration_tets=low['tets'], measurement_tets=high['tets'],
                            max_error_rebased=errors[0].tolist(),
                            max_error_borrowed_baseline=errors[1].tolist()))
    return targets


if __name__ == "__main__":
    main()
