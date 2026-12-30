"""The default manufacturing boundary twins do not erase bounded pore area."""
import numpy as np
import pytest
from fibernet.gen.manufacturing import PlanarManufacturingConfig, compile_planar
from fibernet.analysis import SnapshotFeatureExtractor

@pytest.mark.parametrize('grid',[1,2,3])
@pytest.mark.parametrize('scale',[1e-6,1.,1e3])
def test_default_square_frame_boundary_twins_preserve_closed_area(grid,scale):
    cfg=PlanarManufacturingConfig(unit='square',grid_x=grid,grid_y=grid)
    network=compile_planar(cfg,boundary_twins=True)
    p=network.positions[:,:2]*scale;e=network.edges.copy()
    before=p.copy()
    f=SnapshotFeatureExtractor().extract(p,e)
    extent=np.ptp(p,axis=0)
    assert f['pore_count'] >= 1
    assert sum(f['pore_areas'])==pytest.approx(np.prod(extent),rel=1e-10)
    assert f['porosity']==pytest.approx(1.,rel=1e-10)
    np.testing.assert_array_equal(p,before)
    np.testing.assert_array_equal(e,network.edges)
