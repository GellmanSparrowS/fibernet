import numpy as np
import pytest
from dataclasses import replace
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_pore import _matched_volume_range
def test_mixed_signed_unsigned_large_stable_ids():
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,1]],float)
    c=np.array([[0,1,2,3],[1,2,3,4]])
    ids=np.uint64(2**56)+np.arange(5,dtype=np.uint64)*3;ci=np.uint64(2**57)+np.arange(2,dtype=np.uint64)*3;mi=np.uint64(2**56)+np.array([2,3],np.uint64)
    mat={int(k):{'young_modulus_pa':1e6,'poisson_ratio':.3} for k in mi}
    a=Tet4Bundle(p,c,ids,ci,mi,mat,'mm')
    order=np.array([4,2,3,0,1]);inv=np.argsort(order)
    b=replace(a,points=p[order]*1.001,tetrahedra=inv[c[::-1]],node_ids=ids[order].astype(np.int64),cell_ids=ci[::-1].astype(np.int64),material_ids=mi[::-1].astype(np.int64))
    np.testing.assert_allclose(_matched_volume_range(a,b),(1.001**3,)*2,rtol=1e-12)
    # Adjacent exact IDs and changed labels cannot alias at binary64 scale.
    wrong=b.node_ids.copy();wrong[0]+=1
    with pytest.raises(ValueError,match='stable'):
        _matched_volume_range(a,replace(b,node_ids=wrong))
    wrong=b.material_ids.copy();wrong[0]+=1
    with pytest.raises(ValueError,match='labels'):
        _matched_volume_range(a,replace(b,material_ids=wrong))
