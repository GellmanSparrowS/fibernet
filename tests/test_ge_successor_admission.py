"""New helper validates audit-era inputs before optional physics assembly."""
import numpy as np
import pytest
from collections.abc import Mapping
from test_compatible_periodic_geometrically_exact import _fixture
from fibernet.sim.geometrically_exact import solve_periodic_geometrically_exact_frame_3d
from fibernet.sim.sections import RectangularBeamSection,_resolve_rectangular_sections

def test_masked_cell_and_shift_rejection(monkeypatch):
    from fibernet.sim import geometrically_exact as owner
    def provider_never():
        pytest.fail("invalid masked geometry reached optional provider")
    monkeypatch.setattr(owner,"_require_compatible_provider",provider_never)
    g,c,s,_=_fixture()
    kw=dict(length_unit='m',macro_strain=[0.,0.,0.,0.,0.,0.],backend='compatible',subdivisions=1,load_steps=4)
    cell=np.ma.array(c,mask=np.eye(3,dtype=bool))
    with pytest.raises(ValueError,match='unmasked'):
        solve_periodic_geometrically_exact_frame_3d(g,cell,s,**kw)
    key=next(iter(s));bad=dict(s);bad[key]=np.ma.array(s[key],mask=[True,False,False])
    with pytest.raises(ValueError,match='unmasked image shift'):
        solve_periodic_geometrically_exact_frame_3d(g,c,bad,**kw)

class RepeatedMap(Mapping):
    def __init__(self,k,v):self.k=k;self.v=v
    def __len__(self):return 1
    def __iter__(self):yield self.k
    def __getitem__(self,k):return self.v
    def items(self):return [(self.k,self.v),(self.k,self.v)]

def test_duplicate_rectangles_and_material_overrides_rejected():
    from fibernet.core.material import Material
    from fibernet.sim._periodic_frame import _prepare_periodic_frame_cell,_prepare_periodic_frame_members
    g,c,s,_=_fixture();key=next(iter(g.edges))
    with pytest.raises(ValueError,match='section overrides'):
        _resolve_rectangular_sections(g,RepeatedMap(key,RectangularBeamSection(.02,.03,(0,1,0))))
    ce,C,v,h,fac=_prepare_periodic_frame_cell(g,c,'m')
    with pytest.raises(ValueError,match='unique known'):
        _prepare_periodic_frame_members(g,s,RepeatedMap(key,Material(youngs_modulus=1e6)),ce,fac,h)
