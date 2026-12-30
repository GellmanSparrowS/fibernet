"""Independent feature-column schema checks with actual generated networks."""
import numpy as np
import pytest

from fibernet import StructureGraph
from fibernet.ml.multiscale import MultiScaleFeatureExtractor


def _graph(points, edges):
    return StructureGraph.from_numpy(np.asarray(points,dtype=float),edges,.1,dimension=2)


def test_batch_matches_named_features_in_nonlexical_scale_order():
    # Deliberate scale order and unequal geometry/features prevent accidental
    # sorted-column equivalence.
    ex=MultiScaleFeatureExtractor(scales=[2.,1.,4.])
    graphs=[_graph([[0.,0,0],[2.,0,0],[2.,3,0]],[[0,1],[1,2]]),
            _graph([[0.,0,0],[4.,0,0],[4.,1,0],[0.,1,0]],[[0,1],[1,2],[2,3],[3,0]])]
    expected=[ex.extract(g) for g in graphs]
    rows=ex.extract_batch(graphs)
    names=ex.get_feature_names()
    assert len(names)==len(set(names))
    assert rows.shape==(2,len(names))
    np.testing.assert_array_equal(rows,np.asarray([[f[n] for n in names] for f in expected],np.float32))
    # Independent named quantities: rectangle size, counts and global degree.
    assert rows[0,names.index("global__n_nodes")] == 3
    assert rows[0,names.index("global__n_edges")] == 2
    assert rows[1,names.index("scale_1.0__rve_area")] == 4
    assert rows[1,names.index("global__mean_degree")] == 2
    assert ex.extract_batch([]).shape==(0,len(names))


@pytest.mark.parametrize("scales",[[1.,1.04],[1.,1.],[],[0.],[float("nan")]])
def test_ambiguous_or_invalid_scale_schema_refuses(scales):
    with pytest.raises(ValueError,match="scales"):
        MultiScaleFeatureExtractor(scales)
