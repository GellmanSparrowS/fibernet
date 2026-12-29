import math,numpy as np,pytest
from fibernet.gen import specialized as owner

@pytest.mark.parametrize("length",[1e-12,1e-15,1e-18])
def test_paper_unresolved_local_length_rejected(length):
    with pytest.raises(ValueError,match="centerline length"):
        owner.paper_network(num_fibers=1,fiber_length=length,seed=33)

@pytest.mark.parametrize("scale",[1e-6,1.,10.])
@pytest.mark.parametrize("curl",[0.,.7])
def test_paper_scale_consistent_length_and_section(scale,curl):
    target=1.*scale
    f=owner.paper_network(num_fibers=1,fiber_length=target,box_size=(50*scale,50*scale),
                          fiber_width=.1*scale,fiber_thickness=.04*scale,curliness=curl,seed=33).fibers[0]
    lengths=np.linalg.norm(np.diff(f.centerline,axis=0),axis=1)
    assert np.all(lengths>0) and math.fsum(lengths)==pytest.approx(target,rel=1e-10)
    assert f.cross_section_area==pytest.approx(.004*scale**2,rel=1e-13,abs=0.)
    assert f.second_moment_area==pytest.approx((.1*.04**3/12*scale**4,.04*.1**3/12*scale**4),rel=1e-13,abs=0.)

@pytest.mark.parametrize("length",[1e-15,1e-18])
def test_composite_unresolved_primary_length_rejected(length):
    with pytest.raises(ValueError,match="centerline length"):
        owner.fiber_reinforced_composite(matrix_size=(1000.,1.,1.),fiber_volume_fraction=4e-5*length,
                                        fiber_diameter=.2,fiber_length=length,seed=42)

def test_composite_default_preflight_before_generation(monkeypatch):
    def forbidden(*a,**k):raise AssertionError("allocated network before contact preflight")
    monkeypatch.setattr(owner,"FiberNetwork",forbidden)
    with pytest.raises(MemoryError,match="3,819,718 primary composite fibers"):
        owner.fiber_reinforced_composite()

def test_composite_budget_bound_and_valid_inventory():
    owner._require_composite_contact_budget(707)
    with pytest.raises(MemoryError,match="endpoint pairs"):owner._require_composite_contact_budget(708)
    for length in (.17,.5,1.,2.):
        n=owner.fiber_reinforced_composite(matrix_size=(2.,.2,.2),fiber_volume_fraction=.2,
                                           fiber_diameter=.1,fiber_length=length,seed=37)
        assert all(f.length==pytest.approx(length,rel=1e-12) for f in n.fibers)
        actual=math.fsum(f.cross_section_area*f.length for f in n.fibers)
        assert 0<=.2*.08-actual < math.pi*.05**2*length
