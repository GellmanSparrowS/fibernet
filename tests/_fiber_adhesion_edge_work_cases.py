import pytest
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.fiber_adhesion import simulate_fiber_sphere_adhesion as sim

def fixture():
    g=StructureGraph(dimension=3,tolerance=1e-12)
    A,B=(g.add_node((s,0.,0.)) for s in (-.00075,.00075))
    e=tuple(g.add_edge(A,B,radius=5e-5,allow_parallel=True) for _ in range(2))
    d=dict(nodal_masses_kg={A:1e-7,B:1e-7},fixed_node_ids=(A,B), axial_EA_N=.001,
        sphere_center_m=(8e-5,0.,.00107),sphere_velocity_m_per_s=(0.,0.,-.025),
        sphere_mass_kg=1e-6,sphere_radius_m=.001,contact_kappa_N_per_m2=137.,
        work_per_length_J_per_m=1e-7,interaction_range_m=.0004,
        time_step_s=2e-6,steps=32,save_every=8)
    return g,e,d

def equal(a,b):
    for p in ('sphere_centers_m','sphere_velocities_m_per_s','sphere_contact_force_N','energy_J','fiber_dissipation_J'):
        np.testing.assert_array_equal(getattr(a,p),getattr(b,p))

@pytest.mark.parametrize('mode',('reference','checked_gauss'))
@pytest.mark.parametrize('w',(0.,1e-7))
def test_uniform_legacy_bit_exact(w,mode):
    g,e,d=fixture()
    mapped=sim(g,edge_work_overrides_J_per_m=dict.fromkeys(e,w),contact_integration=mode,**d)
    d['work_per_length_J_per_m']=w
    old=sim(g,contact_integration=mode,**d)
    equal(old,mapped)
    assert old.contact_evaluation_counts==mapped.contact_evaluation_counts

def test_affine_families_and_governed_fallback():
    g,e,d=fixture()
    mixed=sim(g,edge_work_overrides_J_per_m={e[0]:0.},**d)
    guarded=sim(g,edge_work_overrides_J_per_m={e[0]:0.},contact_integration='checked_gauss',**d)
    assert guarded.contact_evaluation_counts==(('native:edge-material',33),)
    equal(mixed,guarded)
    d['work_per_length_J_per_m']=.5e-7
    half=sim(g,**d)
    for p in ('sphere_centers_m','sphere_velocities_m_per_s','sphere_contact_force_N','energy_J'):
        np.testing.assert_allclose(getattr(mixed,p),getattr(half,p),atol=1e-17,rtol=1e-12)
    assert abs(mixed.energy_J[-1,3]-mixed.energy_J[0,3])<1e-15

@pytest.mark.parametrize('mapping,cls',(({999:0.},ValueError),({True:0.},ValueError),({0:float('nan')},ValueError),({0:-1.},ValueError),('bad',TypeError)))
def test_reject_bad_fields(mapping,cls):
    g,_,d=fixture()
    with pytest.raises(cls):sim(g,edge_work_overrides_J_per_m=mapping,**d)


def test_coated_geometric_gap_tracks_only_positive_effective_work():
    g, edges, d = fixture()
    d.update(sphere_center_m=(0.,0.,.00104), sphere_velocity_m_per_s=(0.,0.,0.),
             steps=8, save_every=8)
    ends = [g.add_node((x,0.,-.00032)) for x in (-.00075,.00075)]
    offset = g.add_edge(*ends, radius=5e-5)
    d['nodal_masses_kg'].update(dict.fromkeys(ends,1e-7))
    d['fixed_node_ids'] = (*d['fixed_node_ids'], *ends)
    r = sim(g, **d, edge_work_overrides_J_per_m=dict.fromkeys(edges,0.))
    z = r.sphere_centers_m[:,2]
    np.testing.assert_allclose(r.minimum_surface_gap_m, z-.00105, rtol=0., atol=1e-18)
    np.testing.assert_allclose(r.minimum_coated_surface_gap_m, z-.00073, rtol=0., atol=1e-18)
    assert r.minimum_surface_gap_m[0] < 0. < r.minimum_coated_surface_gap_m[0] < .0004
    assert r.minimum_coated_surface_gap_m.shape == (9,)
    with pytest.raises(ValueError):
        r.minimum_coated_surface_gap_m.setflags(write=True)
    dry = sim(g, **d, edge_work_overrides_J_per_m=dict.fromkeys((*edges,offset),0.))
    assert dry.minimum_coated_surface_gap_m is None


@pytest.mark.parametrize('mode',('reference','checked_gauss'))
def test_uniform_coated_gap_matches_full_network_gap(mode):
    g, _, d = fixture()
    r = sim(g, **d, contact_integration=mode)
    np.testing.assert_array_equal(r.minimum_coated_surface_gap_m, r.minimum_surface_gap_m)
