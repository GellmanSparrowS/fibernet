import json
import warnings
import numpy as np
import pytest
from fibernet import Fiber,FiberNetwork,Crosslink
from fibernet.integrations.lammps_integration import LAMMPSBridge
from fibernet.integrations.ovito_integration import OVITOBridge
from fibernet.integrations.mdanalysis_integration import MDAnalysisBridge
from fibernet.io.vtk import to_vtk
from fibernet.io.pdb import to_pdb,from_pdb

def net(*lines):
    return FiberNetwork([Fiber(np.array(line,dtype=float),radius=.1) for line in lines])

def test_196_welded_and_unknown_lammps_refused_before_write(tmp_path):
    n=net([[0,0,0],[2,0,0]],[[1,-1,0],[1,1,0]])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bridge=LAMMPSBridge(n)
    p=tmp_path/'x.data'
    bridge.write_data_file(p,segments_per_fiber=3)
    before=p.read_bytes()
    atoms=p.read_text().split('Atoms # bond\n\n')[1].split('\n\nBonds')[0].splitlines()
    assert [list(map(int,line.split()[:3])) for line in atoms]==[[1,1,1],[2,1,1],[3,1,1],[4,2,1],[5,2,1],[6,2,1]]
    bonds=p.read_text().split('Bonds\n\n')[1].splitlines()
    assert [list(map(int,b.split()[2:])) for b in bonds]==[[1,2],[2,3],[4,5],[5,6]]
    for style in ['harmonic','fene','morse']:
        script=tmp_path/'in';bridge.write_input_script(script,p,force_field=style)
        assert f'bond_style      {style}' in script.read_text()
    script_before=script.read_bytes()
    with pytest.raises(ValueError,match='force_field'):bridge.write_input_script(script,p,force_field='unknown')
    assert script.read_bytes()==script_before
    with pytest.raises(ValueError,match='atom_style'):bridge.write_data_file(p,atom_style='full')
    n.crosslinks.append(Crosslink(0,1,.5,.5,np.array([1.,0.,0.])))
    with pytest.raises(ValueError,match='crosslinks'):bridge.write_data_file(p,segments_per_fiber=3)
    with pytest.raises(ValueError,match='crosslinks'):bridge.write_input_script(script,p)
    assert p.read_bytes()==before and script.read_bytes()==script_before

def test_199_vtk_typed_and_precision(tmp_path):
    n=net([[0,0,0],[1,0,0],[2,0,0],[3,0,0]])
    p=tmp_path/'out.vtk';ids=np.arange(10_000_000,10_000_004,dtype=np.int32)
    vals=np.array([1.,1.0000001,1.2345678,np.finfo(np.float32).max],dtype=np.float32)
    to_vtk(n,p,point_data={'ids':ids,'values':vals},cell_data={'id':np.arange(4_000_000_000,4_000_000_003,dtype=np.uint32)})
    text=p.read_text()
    assert 'SCALARS ids int 1' in text and 'SCALARS id unsigned_int 1' in text
    assert np.array_equal([int(x) for x in text.split('SCALARS ids int 1\nLOOKUP_TABLE default\n')[1].splitlines()[:4]],ids)
    out=np.array([float(x) for x in text.split('SCALARS values float 1\nLOOKUP_TABLE default\n')[1].splitlines()[:4]],dtype=np.float32)
    np.testing.assert_array_equal(out,vals)
    before=p.read_bytes()
    for data in ([2**54+1]*4, np.array([1e-100]*4)):
        with pytest.raises(ValueError,match='to_vtk_xml'):to_vtk(n,p,point_data={'invalid':data})
        assert p.read_bytes()==before

def test_199_native_vtk_reader(tmp_path):
    vtk=pytest.importorskip('vtk')
    from vtk.util.numpy_support import vtk_to_numpy
    n=net([[0,0,0],[1,0,0],[2,0,0],[3,0,0]])
    p=tmp_path/'out.vtk';ids=np.arange(10_000_000,10_000_004,dtype=np.int32)
    vals=np.array([1.,1.0000001,1.2345678,np.finfo(np.float32).max],dtype=np.float32)
    cells=np.arange(4_000_000_000,4_000_000_003,dtype=np.uint32)
    to_vtk(n,p,point_data={'ids':ids,'values':vals},cell_data={'id':cells})
    reader=vtk.vtkPolyDataReader();reader.SetFileName(str(p));reader.ReadAllScalarsOn();reader.Update()
    out=reader.GetOutput()
    np.testing.assert_array_equal(vtk_to_numpy(out.GetPointData().GetArray('ids')),ids)
    np.testing.assert_array_equal(vtk_to_numpy(out.GetPointData().GetArray('values')),vals)
    np.testing.assert_array_equal(vtk_to_numpy(out.GetCellData().GetArray('id')),cells)

def test_200_pdb_order_and_topology(tmp_path):
    n=net([[0,0,0],[1,0,0],[2,0,0]])
    p=tmp_path/'a.pdb';to_pdb(n,p,bead_spacing=1.)
    lines=p.read_text().splitlines()
    atoms=[x for x in lines if x.startswith('ATOM')]
    p.write_text('\n'.join([atoms[1],atoms[2],atoms[0],'CONECT    2    1    3','CONECT    1    2','END'])+'\n')
    restored=from_pdb(p)
    np.testing.assert_array_equal(restored.fibers[0].centerline,n.fibers[0].centerline)
    before=p.read_bytes()
    for bad in [net([[1000,0,0],[1001,0,0]]),net([[0,0,0],[1e-7,0,0]])]:
        with pytest.raises(ValueError,match='PDB'):to_pdb(bad,p,bead_spacing=1.)
        assert p.read_bytes()==before
    for records,msg in [(['CONECT    1    2    3','CONECT    2    3'],'closed'),
                         (['CONECT    1    2    3    4'],'missing')]:
        p.write_text('\n'.join(atoms+records)+'\n')
        with pytest.raises(ValueError,match=msg):from_pdb(p)
    q=tmp_path/'four.pdb';to_pdb(net([[0,0,0],[1,0,0],[2,0,0],[3,0,0]]),q,bead_spacing=1.)
    atoms4=[x for x in q.read_text().splitlines() if x.startswith('ATOM')]
    q.write_text('\n'.join(atoms4+['CONECT    1    2    3    4'])+'\n')
    with pytest.raises(ValueError,match='branched'):from_pdb(q)

def test_247_ovito_lossless_coordinate_precision(tmp_path):
    for units in (1.,1e6):
        points=np.array([[1e-5,2e-5,0],[1.04e-5,2e-5,0]])*units
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');bridge=OVITOBridge(net(points))
        xyz=tmp_path/'a.xyz';vtk=tmp_path/'a.vtk';bridge.write_xyz(xyz);bridge.write_vtk(vtk)
        data=np.array([[float(c) for c in line.split()[1:]] for line in xyz.read_text().splitlines()[2:]])
        np.testing.assert_array_equal(data,points)
        text=vtk.read_text();assert 'POINTS 2 double' in text
        data=np.array([[float(c) for c in line.split()] for line in text.split('POINTS 2 double\n')[1].splitlines()[:2]])
        np.testing.assert_array_equal(data,points)
        assert np.linalg.norm(data[1]-data[0])/units==pytest.approx(4e-7)

def test_269_real_mdanalysis_centerline_contacts():
    pytest.importorskip('MDAnalysis')
    # Long horizontal and off-center crossing vertical, plus isolated rod.
    n=net([[0,0,0],[.1,0,0],[10,0,0]],[[1,-1,0],[1,1,0]],[[1,-1,1],[1,1,1]])
    bridge=MDAnalysisBridge(n);u=bridge.to_universe()
    expected=[[0,1,0],[1,0,0],[0,0,0]]
    np.testing.assert_array_equal(bridge.compute_contacts(cutoff=.1),expected)
    np.testing.assert_array_equal(bridge.compute_contacts(u,cutoff=.1),expected)
    # Shift crossing out of plane in the provider frame, proving actual
    # supplied frame is used rather than original network coordinates.
    u.residues[1].atoms.positions+=np.array([0,0,2])
    assert not bridge.compute_contacts(u,cutoff=.1).any()
    np.testing.assert_array_equal(bridge.compute_contacts(cutoff=.1),expected)
