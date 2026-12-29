import numpy as np
import pytest
from fibernet.utils.geometry import point_to_segment_distance

@pytest.mark.parametrize('point', [np.array([.5+2j,.1]), [.5+2j,.1], ['.5','.1'],
                          [True,.1], [np.nan,.1], np.ma.array([.5,.1],mask=[True,False]),
                          [2**53+1,0]])
def test_segment_invalid_coordinates_rejected(point):
    with pytest.raises(ValueError):point_to_segment_distance(point,[0,0],[1,0])

def test_segment_distance_overflow_rejected_but_large_representable_retained():
    with pytest.raises(ValueError,match='distance'):
        point_to_segment_distance([1.4e308,1.4e308],[0,0],[0,0])
    assert point_to_segment_distance([1e308,1e308],[0,0],[0,0])==pytest.approx(np.hypot(1e308,1e308))
    assert point_to_segment_distance(np.array([.5,.1],dtype=np.float32),[0,0],[1,0])==pytest.approx(.1)


def test_segment_large_distance_with_native_flush_to_zero(tmp_path):
    import os,subprocess,sys
    pytest.importorskip('torch')
    code = r"""
import math,struct,torch
from fibernet.utils.geometry import point_to_segment_distance as f
assert torch.set_flush_denormal(True)
try:
    assert math.isclose(f([1e308,1e308],[0,0],[0,0]), 1.4142135623730951e308, rel_tol=2e-15)
    assert math.isclose(f([1e308,1e308],[0,0],[1,0]), 1.4142135623730951e308, rel_tol=2e-15)
    assert math.isclose(f([1e308,1e308],[0,0],[1e308,0]), 1e308, rel_tol=2e-15)
    assert math.isclose(f([1.,2.],[0.,0.],[2.,0.]), 2., rel_tol=2e-15)
    subnormal=struct.unpack('>d',bytes.fromhex('0000000000000001'))[0]
    try:
        f([subnormal,0],[0,0],[0,0])
    except ValueError as exc:
        assert 'subnormal' in str(exc)
    else:
        raise AssertionError("stored subnormal geometry silently lost")
    min_normal=struct.unpack('>d',bytes.fromhex('0010000000000000'))[0]
    next_normal=struct.unpack('>d',bytes.fromhex('0010000000000001'))[0]
    try:
        f([next_normal,0],[min_normal,0],[min_normal,0])
    except ValueError as exc:
        assert 'subnormal' in str(exc)
    else:
        raise AssertionError("subnormal difference of normal inputs silently lost")
finally:
    torch.set_flush_denormal(False)
assert f([subnormal,0],[0,0],[0,0])==subnormal
"""
    result=subprocess.run([sys.executable,'-B','-c',code],env=os.environ.copy(),cwd=tmp_path,
                          capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
