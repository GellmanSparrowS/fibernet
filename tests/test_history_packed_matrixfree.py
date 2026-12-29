"""Same physical API, packed/unpacked compatibility and matrix-free endpoint parity."""
import numpy as np
import pytest
from fibernet.core.viscoelastic import LinearViscoelasticMaterial
from fibernet.sim import _linear_periodic_history as owner, _periodic_frame as frame
from fibernet.sim.homogenization import homogenize_periodic_frame_history
from test_compatible_periodic_geometrically_exact import _fixture

def test_packed_operator_keeps_stable_ids_and_physical_ledger(monkeypatch):
    pytest.importorskip("pyamg")
    g,cell,sh,_=_fixture(shape=(12,12,12),irregular=True)
    assert len(g.edges)>frame._PACKED_LINEAR_MIN_EDGES
    laws={k:LinearViscoelasticMaterial(0.4e6, ((0.35e6,.05),(0.25e6,.8))) if i%3 else
            LinearViscoelasticMaterial(1e6) for i,k in enumerate(sorted(g.edges))}
    kw=dict(length_unit="mm",times_s=[0.,.05,.10,.2,.3],
        macro_strain_history=[[0]*6,[.003,0,0,0,0,0],[.003,0,0,0,.004,0],[0]*6,[0]*6],
        viscoelastic_material=laws,beam_model="timoshenko")
    with monkeypatch.context() as m:
        m.setattr(frame,"_PACKED_LINEAR_MIN_EDGES",len(g.edges)+1)
        m.setattr(owner,"_BLOCK_MIN_EDGES",len(g.edges)+1)
        a=homogenize_periodic_frame_history(g,cell,sh,**kw)
    with monkeypatch.context() as m:
        m.setattr(owner,"_BLOCK_MIN_EDGES",1)
        b=homogenize_periodic_frame_history(g,cell,sh,**kw)
    assert a.fluctuation_node_ids==b.fluctuation_node_ids==tuple(sorted(g.nodes))
    assert a.active_branch_states==b.active_branch_states==12*sum(bool(x.branches) for x in laws.values())
    for name in ("macro_stress_Pa","stored_energy_J","physical_dissipation_J",
                 "material_work_J","external_work_J","final_translation_fluctuation_m",
                 "final_rotation_fluctuation_rad"):
        x,y=getattr(a,name),getattr(b,name)
        # A different SPD preconditioner can change the last digits of the
        # iterative micro solution. Check field-scale and vector-norm
        # differences, including near-zero coordinates, not relative noise
        # divided by a locally near-zero displacement.
        scale=max(float(np.max(abs(x))),1e-30)
        assert np.max(abs(x-y))/scale<1e-9
        assert np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-30)<1e-9
        if not name.startswith("final_"):
            np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-10*scale)
    assert max(b.equilibrium_relative)<1e-8 and max(b.local_identity_relative)<1e-9
    assert max(b.equilibrium_force_relative)<1e-8 and max(b.equilibrium_moment_relative)<1e-8
    assert np.all(np.diff(b.physical_dissipation_J)>=0)
