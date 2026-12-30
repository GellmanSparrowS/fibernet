"""Original coordinate-type and missing-coordinate audit controls."""
import csv
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
import pytest
from fibernet.gen.solid_export import FiberSolid, PrintSettings, export_solid, export_route
from fibernet.gen.manufacturing import ManufacturingNetwork

FACES=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]])
P=np.array([[0,0,0],[50,0,0],[0,50,0],[0,0,50]])

@pytest.mark.parametrize("dtype,offset",[(np.int16,0),(np.float16,0),(np.float64,1e10),(np.int64,10**11)])
@pytest.mark.parametrize("reverse",[False,True])
def test_186_50mm_tetrahedron_independent_3mf_orientation(tmp_path,dtype,offset,reverse):
    vertices=(P+offset).astype(dtype)
    faces=FACES[:,::-1].copy() if reverse else FACES.copy()
    solid=FiberSolid(vertices,faces,vertices,.1,PrintSettings())
    assert solid.validate()==pytest.approx(50**3/6,rel=1e-12)
    path=tmp_path/'tetra.3mf'
    export_solid(path,solid)
    with zipfile.ZipFile(path) as z:
        tree=ET.fromstring(z.read('3D/3dmodel.model'))
    ns='{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}'
    q=np.array([[float(v.get(k)) for k in ('x','y','z')] for v in tree.findall('.//'+ns+'vertex')])
    f=np.array([[int(v.get(k)) for k in ('v1','v2','v3')] for v in tree.findall('.//'+ns+'triangle')])
    q-=q[0].copy()
    triple=np.einsum('ij,ij->i',q[f[:,0]],np.cross(q[f[:,1]],q[f[:,2]]))
    assert triple.sum()/6==pytest.approx(50**3/6,rel=1e-12)
    assert np.array_equal(f,FACES) or all(t in {tuple(np.roll(face,i)) for face in FACES for i in range(3)} for t in map(tuple,f))

@pytest.mark.parametrize("hidden",[999.,-999.])
def test_188_hidden_coordinates_refused_before_route_write(tmp_path,hidden):
    p=np.array([[0.,0,0],[10.,0,0],[10.,10,0],[0.,10,0]])
    edges=np.array([[0,1],[1,2],[2,3],[3,0]])
    mask=np.zeros_like(p,dtype=bool);mask[1,0]=True
    masked=np.ma.array(p.copy(),mask=mask)
    masked.data[1,0]=hidden
    with pytest.raises(ValueError,match='masked'):
        ManufacturingNetwork(p,masked,edges)
    good=ManufacturingNetwork(p,p,edges)
    path=tmp_path/'route.csv';path.write_text('prior')
    with pytest.raises(ValueError,match='masked'):
        export_route(path,good,masked)
    assert path.read_text()=='prior'
    export_route(path,good,p)
    rows=list(csv.DictReader(path.open()))
    assert sorted(int(row['incoming_edge_id']) for row in rows[1:])==list(range(4))
    for row in rows:
        i=int(row['node_id'])
        np.testing.assert_array_equal([float(row[k]) for k in ('x_mm','y_mm','z_mm')],p[i])
