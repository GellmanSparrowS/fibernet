"""FN-AUD-031: native solid provider compatibility and independent readback."""
import csv
import hashlib
import json
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from fibernet import StructureGraph, manufacturing_from_graph, export_mapped_route
from fibernet.gen.solid_export import PrintSettings, build_solid, export_solid


def _volume_and_bounds(triangles):
    t=np.asarray(triangles,dtype=np.float64)
    center=t.reshape(-1,3).mean(0)
    v=t-center
    volume=abs(float(np.einsum('ij,ij->i',v[:,0],np.cross(v[:,1],v[:,2])).sum()/6))
    return volume,np.ptp(t.reshape(-1,3),axis=0)


def _read_stl(path):
    raw=path.read_bytes()
    count=struct.unpack_from('<I',raw,80)[0]
    assert len(raw)==84+50*count
    face=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])
    return _volume_and_bounds(np.frombuffer(raw,dtype=face,offset=84)['vertices'])


def _read_3mf(path):
    with zipfile.ZipFile(path) as z:
        root=ET.fromstring(z.read('3D/3dmodel.model'))
    assert root.attrib['unit']=='millimeter'
    vertices=np.array([[float(x.attrib[k]) for k in ('x','y','z')] for x in root.findall('.//{*}vertex')])
    faces=np.array([[int(x.attrib[k]) for k in ('v1','v2','v3')] for x in root.findall('.//{*}triangle')])
    return _volume_and_bounds(vertices[faces])


def test_manifold_031_readback_keeps_route_inventory_separate_from_union(tmp_path):
    pytest.importorskip('manifold3d')
    points=np.array([[0,0,0],[.02,0,0],[.02,.01,0],[0,.01,0]])
    node_ids=[41,89,312,15]
    base_edges=[[0,1],[1,2],[2,3],[3,0]]
    base_ids=[1001,232,15,52]
    volumes=[]
    for duplicate in (False,True):
        edges=base_edges+([[0,1],[1,0]] if duplicate else [])
        ids=base_ids+([66,77] if duplicate else [])
        graph=StructureGraph.from_numpy(points,edges,radii=.0005,dimension=3,node_ids=node_ids,edge_ids=ids)
        network,snapshot=manufacturing_from_graph(graph,graph_id='synthetic-rectangle',length_unit='m',coordinate_frame='lab')
        s=build_solid(network,PrintSettings(width=21,depth=11,height=1,diameter=1))
        stl=tmp_path/f'{duplicate}.stl';mf=tmp_path/f'{duplicate}.3mf'
        export_solid(stl,s);export_solid(mf,s)
        v1,b1=_read_stl(stl);v2,b2=_read_3mf(mf)
        np.testing.assert_allclose(b1,[21,11,1],atol=1e-4)
        np.testing.assert_allclose(b2,b1,atol=1e-4)
        np.testing.assert_allclose(v1,v2,rtol=1e-5)
        assert 44.<v2<47.
        volumes.append(v2)
        path=tmp_path/f'{duplicate}.csv';sidecar=tmp_path/f'{duplicate}.json'
        export_mapped_route(path,network,snapshot,sidecar_path=sidecar)
        with path.open(newline='') as f:rows=list(csv.DictReader(f))
        record=json.loads(sidecar.read_text())
        assert record['route_csv_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        assert rows[0]['node_id']==rows[-1]['node_id']
        assert sorted(q['incoming_edge_id'] for q in record['route'][1:])==sorted(ids)
        assert set(q['node_id'] for q in record['route'])==set(node_ids)
        coordinates=np.array([[float(q[k]) for k in ('x_mm','y_mm','z_mm')] for q in rows])
        length=float(np.linalg.norm(np.diff(coordinates,axis=0),axis=1).sum())
        np.testing.assert_allclose(length,100. if duplicate else 60.,rtol=1e-12)
        # Deposition inventory counts every physical path; union volume does not.
        nominal=length*np.pi*.5**2
        np.testing.assert_allclose(nominal,78.5398163397 if duplicate else 47.1238898038,rtol=1e-10)
    np.testing.assert_allclose(volumes[0],volumes[1],rtol=1e-7)
