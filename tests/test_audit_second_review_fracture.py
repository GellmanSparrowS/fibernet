"""Point-junction event classification must be checked separately from energy."""
import numpy as np
import pytest
from fibernet import StructureGraph
from fibernet.sim.fiber_adhesion import BilinearPointJunction, simulate_fiber_sphere_adhesion

def trial(dt_us, ratio, verify, duration_us=4500):
    m,W=1e-7,2.5e-10
    g=StructureGraph(dimension=3,tolerance=1e-12)
    for x in (0.,.001,0.,.001):g.add_node([x,0.,0.],merge=False)
    for i in (0,2):g.add_edge(i,i+1,radius=1e-5)
    v=(ratio*W/m)**.5
    return simulate_fiber_sphere_adhesion(g,nodal_masses_kg=dict.fromkeys(g.nodes,m),
        fixed_node_ids=(),axial_EA_N=1e-4,sphere_center_m=(0.,0.,.03),
        sphere_velocity_m_per_s=(0.,0.,0.),sphere_mass_kg=1e-6,sphere_radius_m=.001,
        contact_kappa_N_per_m2=137.,work_per_length_J_per_m=0.,
        interaction_range_m=.0004,time_step_s=dt_us*1e-6,steps=round(duration_us/dt_us),
        save_every=10,nodal_velocities_m_per_s={i:(0.,0.,v if i<2 else -v) for i in g.nodes},
        junction_pairs=((0,2),(1,3)),junction_material=BilinearPointJunction(1.,1e-5,W),
        verify_junction_fracture=verify)

def test_coarse_spurious_break_is_unresolved_not_label():
    raw=trial(10.,.9999,False)
    assert np.all(raw.junction_failure_steps>=0)
    assert raw.junction_fracture_status=="unverified"
    with pytest.raises(ValueError,match="not verified"):
        _=raw.verified_junction_failure_mask
    checked=trial(10.,.9999,True)
    assert checked.junction_fracture_status=="unresolved"
    assert "disagree" in checked.junction_fracture_detail
    with pytest.raises(ValueError,match="not verified"):
        _=checked.verified_junction_failure_mask

def test_finer_subcritical_and_supercritical_agree():
    fine=trial(5.,.9999,True)
    assert fine.junction_fracture_status=="two_grid_agreement"
    assert not np.any(fine.verified_junction_failure_mask)
    broken=trial(.625,1.01,True,duration_us=2500)
    assert broken.junction_fracture_status=="two_grid_agreement"
    assert np.all(broken.verified_junction_failure_mask)
