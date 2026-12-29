"""Existing direct owner versus the private full-winding GMRES route."""
import numpy as np
import pytest
from fibernet.core.material import Material
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim import _periodic_frame as owner, _periodic_harmonic_iterative as iterative
from fibernet.sim.homogenization import homogenize_periodic_viscoelastic_frame
from test_compatible_periodic_geometrically_exact import _fixture

@pytest.mark.parametrize("omega",[0.,2.,12.5])
def test_iterative_direct_physical_tensor(omega):
    pytest.importorskip("pyamg")
    g,cell,sh,_=_fixture(shape=(4,4,4),irregular=True)
    fast=LinearViscoelasticMaterial(1.5e6,((2.5e6,.08),))
    slow=LinearViscoelasticMaterial(1.5e6,((2.5e6,.5),))
    laws={k:(slow if j%2 else fast) for j,k in enumerate(sorted(g.edges))}
    reference=homogenize_periodic_viscoelastic_frame(g,cell,sh,length_unit="mm",viscoelastic_material=laws,angular_frequency_rad_per_s=omega,beam_model="timoshenko")
    weights={k:law.complex_modulus(omega)/owner._HARMONIC_E_REF for k,law in laws.items()}
    r=owner._homogenize_periodic_frame_impl(g,cell,sh,length_unit="mm",material_override=Material(youngs_modulus=owner._HARMONIC_E_REF,poissons_ratio=.3),
        beam_model="timoshenko",thermal_expansion_per_K_by_edge_id=None,harmonic=(omega,weights),solver="amg-cg")
    np.testing.assert_allclose(r.complex_stiffness_Pa,reference.complex_stiffness_Pa,
        rtol=1e-8,atol=1e-9*np.linalg.norm(reference.complex_stiffness_Pa))
    assert r.kinematic_stiffness_rank==6
    assert max(r.equilibrium_force_relative,r.equilibrium_moment_relative,r.reciprocity_relative,r.energy_consistency_relative)<1e-8
    assert np.linalg.eigvalsh(r.storage_stiffness_Pa)[0]>0
    assert not r.loss_stiffness_Pa.flags.writeable
    if omega==0:np.testing.assert_array_equal(r.loss_stiffness_Pa,np.zeros((6,6)))
    else:assert np.linalg.eigvalsh(r.loss_stiffness_Pa)[0]>0

def test_harmonic_own_budget(monkeypatch):
    g,cell,sh,_=_fixture(irregular=True)
    monkeypatch.setattr(iterative,"_MAX_HARMONIC_EDGES",len(g.edges)-1)
    with pytest.raises(ValueError,match="harmonic frame size"):
        homogenize_periodic_viscoelastic_frame(g,cell,sh,length_unit="mm",viscoelastic_material=LinearViscoelasticMaterial(1e6),angular_frequency_rad_per_s=1.)
