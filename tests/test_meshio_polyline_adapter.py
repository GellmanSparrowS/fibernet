import json
from hashlib import sha256
import pytest
import numpy as np
from fibernet import StructureGraph, Material
from fibernet.io import meshio_adapter as adapter

meshio = pytest.importorskip('meshio')

def sample():
    g = StructureGraph(dimension=3)
    a,b,c,d = (g.add_node(p,merge=False) for p in [(0,0,0),(1,0,0),(2,0,0),(4,0,0)])
    m = Material(youngs_modulus=2.0e9)
    first = g.add_edge(a,b,internal_points=[[.3,.4,0]],material=m, radius=.07,
                       dissipated_energy=12.)
    g.add_edge(b,c,segments=3, marker='straight')
    g.add_edge(a,b,internal_points=[[.3,.4,0]],allow_parallel=True, radius=.024)
    return g, first, d

def test_native_order_lineage_and_publish(tmp_path):
    g, first, isolated = sample()
    before = g.to_dict()
    target = adapter.write_polyline_vtu_bundle(tmp_path / 'bundle', g, length_unit='mm')
    file = target / 'network.vtu'
    manifest = json.loads((target / 'manifest.json').read_text())
    assert manifest['mesh_sha256'] == sha256(file.read_bytes()).hexdigest()
    m = meshio.read(file)
    E = m.cells_dict['line']; fields = m.cell_data_dict
    assert fields['parent_edge_id']['line'].tolist() == [first,first,1,2,2]
    assert fields['subsegment_index']['line'].tolist() == [0,1,0,0,1]
    assert fields['edge_id']['line'].tolist() == [3,4,1,5,6]
    assert fields['radius']['line'].tolist() == [.07,.07,.1,.024,.024]
    assert fields['material_index']['line'].tolist() == [0,0,1,1,1]
    assert manifest['length_unit'] == 'mm'
    assert manifest['edge_metadata'] == [{},{},{'marker':'straight'},{},{}]
    assert manifest['edge_segments'] == [1,1,3,1,1]
    assert E[0,1] != E[3,1]
    np.testing.assert_array_equal(m.points[E[0,1]], m.points[E[3,1]])
    assert isolated in m.point_data['node_id']
    assert before == g.to_dict()
    with pytest.raises(FileExistsError):
        adapter.write_polyline_vtu_bundle(target, g, length_unit='mm')

@pytest.mark.parametrize('bad, msg', [
    ([[0.,0.,0.]],'positive length'),
    ([[np.nan,0.,0.]],'finite float64'),
    (np.ma.array([[1,2,3]],mask=False),'masked'),
    (np.array(0.),'shape'),
    (np.ones((1,3),complex),'finite real'),
])
def test_reject_no_partial_bundle(tmp_path, bad, msg):
    g, first, _ = sample()
    g.edges[first].internal_points = bad
    with pytest.raises(ValueError, match=msg):
        adapter.write_polyline_vtu_bundle(tmp_path / 'bad', g, length_unit='mm')
    assert not list(tmp_path.iterdir())

def test_budget(monkeypatch):
    g, _, _ = sample()
    monkeypatch.setattr(adapter, '_POLYLINE_SEGMENT_LIMIT', 3)
    with pytest.raises(ValueError, match='limit'):
        adapter.to_polyline_meshio(g, length_unit='mm')

def test_sparse_ids_are_exact_and_output_order_stable(tmp_path):
    g,_,_ = sample()
    record = g.to_dict()
    nodes = record['nodes']
    edges = record['edges']
    nid_base, eid_base = (1<<54) + 3, (1<<56) + 5
    for n in nodes:
        n['id'] += nid_base
    for e in edges:
        e['id'] += eid_base
        e['node_i'] += nid_base
        e['node_j'] += nid_base
    record.update(edges=edges[::-1],next_node_id=nid_base+9,next_edge_id=eid_base+9)
    loaded = StructureGraph.from_dict(record)
    target = adapter.write_polyline_vtu_bundle(tmp_path/'sparse',loaded,length_unit='mm')
    mesh = meshio.read(target/'network.vtu')
    np.testing.assert_array_equal(mesh.point_data['node_id'], np.arange(nid_base,nid_base+6,dtype=np.int64))
    assert mesh.cell_data_dict['parent_edge_id']['line'].tolist() == [
        eid_base+2,eid_base+2,eid_base+1,eid_base,eid_base]
    assert mesh.cell_data_dict['edge_id']['line'].tolist() == [
        eid_base+3,eid_base+4,eid_base+1,eid_base+5,eid_base+6]

def test_result_field_transfer_is_not_inferred():
    g,_,_ = sample()
    with pytest.raises(TypeError, match='unexpected keyword'):
        adapter.to_polyline_meshio(g,length_unit='mm', cell_data_by_id={'force':{0:1}})

def test_straight_mode_matches_existing_reader_and_schema(tmp_path):
    g = StructureGraph(dimension=3)
    a = g.add_node([1,2,3],merge=False)
    b = g.add_node([2,3,4],merge=False)
    eid = g.add_edge(a,b,metadata_flag=3)
    baseline, base_manifest = adapter.to_meshio(g, length_unit='mm')
    candidate, updated = adapter.to_polyline_meshio(g, length_unit='mm')
    np.testing.assert_array_equal(candidate.points, baseline.points)
    np.testing.assert_array_equal(candidate.cells_dict['line'], baseline.cells_dict['line'])
    for key in ('node_ids','edge_ids','materials','edge_metadata','edge_segments','schema'):
        assert base_manifest[key] == updated[key]
    assert candidate.cell_data_dict['parent_edge_id']['line'].tolist() == [eid]
    assert candidate.cell_data_dict['subsegment_index']['line'].tolist() == [0]

def test_failed_native_write_cleans_staging(tmp_path, monkeypatch):
    g,_,_ = sample()
    def fail(mesh, filename, **kwargs):
        filename.write_bytes(b'incomplete')
        raise OSError('native writer interrupted')
    monkeypatch.setattr(meshio.Mesh,'write',fail)
    with pytest.raises(OSError, match='native writer interrupted'):
        adapter.write_polyline_vtu_bundle(tmp_path/'f',g,length_unit='mm')
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize('points', [
    np.asarray([[2**53+1,1,1]], dtype=np.int64),
    [[2**53+1,1.0,1.0]],
])
def test_reject_silent_coordinate_rounding(points):
    g, first, _ = sample()
    g.edges[first].internal_points = points
    with pytest.raises(ValueError, match='exactly as float64'):
        adapter.to_polyline_meshio(g, length_unit='mm')

def test_long_double_if_wider_is_not_silently_rounded():
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        pytest.skip('longdouble has no extra mantissa bits on this platform')
    g, first, _ = sample()
    g.edges[first].internal_points = np.array([[np.longdouble(1) + np.finfo(np.longdouble).eps, 1, 1]],
                                              dtype=np.longdouble)
    with pytest.raises(ValueError, match='exactly as float64'):
        adapter.to_polyline_meshio(g, length_unit='mm')

def test_budget_denial_precedes_source_walk_and_curve_precision(monkeypatch):
    g, first, _ = sample()
    g.edges[first].internal_points = [[object(),0,0]]*10
    monkeypatch.setattr(adapter, '_POLYLINE_SEGMENT_LIMIT', 3)
    monkeypatch.setattr(adapter, '_source_inputs', lambda *a,**k: pytest.fail('walk before budget guard'))
    monkeypatch.setattr(adapter, '_exact_coordinate_row', lambda *a: pytest.fail('conversion before budget guard'))
    with pytest.raises(ValueError, match='expanded segment limit'):
        adapter.to_polyline_meshio(g, length_unit='mm')
