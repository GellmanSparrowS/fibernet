"""Compare pressure-driven pore flow at matched solid DC resistance.

Run from the source checkout with FiberNet's round-pore and solid-iterative
providers installed. Geometry is synthetic; the handoff is one-way.
"""

import argparse
import json
from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
from fibernet.examples.tet4_round_pore import _make_domains, _scaffold_graph
from fibernet.sim.tet4 import solve_static_tet4
from fibernet.sim.tet4_dc import solve_dc_tet4
from fibernet.sim.tet4_open_stokes import solve_matched_open_pressure_stokes_cases, solve_open_pressure_stokes
from fibernet.sim.tet4_pore_interface import prepare_conforming_pore_wall

def _run(curvature):
    shear = 2.0  # micrometres, kept within the pore deformation checks
    solid,fluid,volume,interfaces=_make_domains(curvature,graph=_scaffold_graph("reference"))
    pts=solid.points
    x=pts[:,0]
    left,right=(x==x.min()),(x==x.max())
    clamped=dict.fromkeys(map(int,solid.node_ids[left]),("x","y","z"))
    ids=tuple(map(int,solid.node_ids[right]))
    modes=[]
    for axis in ("x","y"):
        imposed={i:{k:1e-6 if k==axis else 0. for k in "xyz"} for i in ids}
        motion=solve_static_tet4(solid,forces_by_id={},fixed_dofs_by_id=clamped,
                prescribed_displacements_m_by_id=imposed,solver="amg-cg")
        np.testing.assert_array_equal(motion.node_ids,solid.node_ids)
        np.testing.assert_allclose(motion.reaction_N.sum(axis=0),0.,atol=3e-9)
        modes.append(motion)
    wall=prepare_conforming_pore_wall(solid,fluid,solver="cg")
    endpoints={**dict.fromkeys(map(int,solid.node_ids[left]),0.),
               **dict.fromkeys(ids,.001)}
    def resistance(dx,dy):
        displacement=dx*modes[0].displacement_m+dy*modes[1].displacement_m
        e=solve_dc_tet4(replace(solid,points=pts+1e3*displacement),solver="cg",
            conductivity_S_per_m_by_material={1:1000.},electrode_voltage_V_by_id=endpoints)
        if not np.array_equal(e.node_ids, solid.node_ids):
            raise RuntimeError("solid and DC node IDs differ")
        terminal_currents = e.electrode_current_into_solid_A
        current = float(np.sum(terminal_currents[right]))
        if not np.isfinite(current) or current <= 0:
            raise RuntimeError("the high-voltage grip must supply positive current")
        np.testing.assert_allclose(np.sum(terminal_currents[left]), -current, rtol=1e-8, atol=0)
        np.testing.assert_allclose(.001 * current, e.total_joule_power_W, rtol=1e-8, atol=0)
        return .001 / current, displacement
    refR,_=resistance(0.,0.)
    targetR,_=resistance(2.,0.)
    trials=[]
    for dy in (0.,-shear,shear):
        dx=2. if dy==0. else brentq(lambda dx:resistance(dx,dy)[0]/targetR-1.,
                                     -8.,12.,xtol=2e-6)
        R,u=resistance(dx,dy)
        if abs(R / targetR - 1) >= 5e-9:
            raise RuntimeError("the adjusted stroke did not match the target resistance")
        loaded=wall.deform(u,node_ids=solid.node_ids)
        reaction=(dx*modes[0].reaction_N+dy*modes[1].reaction_N)[right].sum(axis=0)
        trials.append(dict(axial_shift_um=dx,lateral_shift_um=dy,
                           resistance_ohm=R,reaction_N=reaction.tolist(),fluid=loaded))
    baseline,sol=solve_matched_open_pressure_stokes_cases(fluid,[t["fluid"] for t in trials],
            pressure_drop_Pa=.0035,viscosity_Pa_s=.001)
    if len(sol) != len(trials):
        raise RuntimeError("a loaded pore result is missing")
    q_target=sol[0].axial_flow_m3_s
    dp_reference=.0035
    if not np.isfinite(q_target) or q_target <= 0:
        raise RuntimeError("the reference flow must be positive")
    for index,(t,y) in enumerate(zip(trials,sol)):
        domain=t.pop("fluid")
        q=y.axial_flow_m3_s
        t.update(flow_m3_s=q,cap_outward_m3_s=list(y.outward_cap_flow_m3_s),
                  cap_balance_relative=y.cap_mass_relative_error,dissipation_relative=y.dissipation_relative_error,
                  Q_change_ppm=(q/baseline.axial_flow_m3_s-1.)*1e6)
        if not np.isfinite(q) or q <= 0:
            raise RuntimeError("the loaded pore flow must be positive")
        dp_matched = dp_reference * q_target / q
        check=y if index==0 else solve_open_pressure_stokes(domain, viscosity_Pa_s=.001,
                                                            pressure_drop_Pa=dp_matched)
        q_measured=check.axial_flow_m3_s
        np.testing.assert_allclose(q_measured/q_target,1.,rtol=3.e-7,atol=0.)
        np.testing.assert_allclose(check.outward_cap_flow_m3_s,(-q_measured,q_measured),
                                   rtol=3.e-7,atol=0.)
        if not check.dissipation_relative_error < 3e-7:
            raise RuntimeError("pressure work and viscous dissipation disagree")
        t.update(matched_pressure_drop_Pa=dp_matched,matched_flow_m3_s=q_measured,
                 matched_flow_error_relative=abs(q_measured/q_target-1.),
                 pump_power_W=dp_matched*q_measured,
                 matched_dissipation_relative=check.dissipation_relative_error)
    for t in trials:t["Q_vs_equal_R_axial_ppm"]=(t["flow_m3_s"]/trials[0]["flow_m3_s"]-1.)*1e6
    return dict(tets_solid=len(solid.cell_ids),tets_fluid=len(fluid.cell_ids),curvature=curvature,solid_volume_mm3=volume,interface_faces=interfaces,
                baseline_flow_m3_s=baseline.axial_flow_m3_s,baseline_R_ohm=refR,target_R_ohm=targetR,
                target_R_change_ppm=(targetR/refR-1.)*1e6,trials=trials)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true",
                        help="use the finer independent CAD discretization")
    with np.errstate(divide="raise", invalid="raise"):
        print(json.dumps(_run(11 if parser.parse_args().refined else 8), allow_nan=False))
