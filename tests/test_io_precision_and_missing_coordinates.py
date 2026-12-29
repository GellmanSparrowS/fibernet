import warnings
import numpy as np
import pytest
from fibernet import Fiber,FiberNetwork
from fibernet.io.vtk import to_vtk,to_vtk_xml
from fibernet.io.pdb import to_pdb
from fibernet.integrations.lammps_integration import LAMMPSBridge
from fibernet.integrations.ovito_integration import OVITOBridge
from fibernet.integrations.mdanalysis_integration import MDAnalysisBridge

@pytest.mark.parametrize('scale,cutoff',[(1.,1e-17),(1e9,1e-8)])
def test_unresolved_centerline_distance_refused(scale,cutoff):
    pytest.importorskip('MDAnalysis')
    n=FiberNetwork([Fiber(np.array([[-3,0,0],[7,0,0]],float)*scale),
                    Fiber(np.array([[0,-2,0],[0,5,0]],float)*scale)])
    bridge=MDAnalysisBridge(n)
    with pytest.raises(ValueError,match='numerically resolved'):
        bridge.compute_contacts(cutoff=cutoff)
    assert bridge.compute_contacts(cutoff=.1*scale)[0,1]==1.
    assert bridge.compute_contacts(cutoff=0)[0,1]==0.

def test_centerline_span_overflow_refused_without_warning():
    pytest.importorskip('MDAnalysis')
    n=FiberNetwork([Fiber([[-1e308,0,0],[1e308,0,0]]),Fiber([[0,-1,0],[0,1,0]])])
    with warnings.catch_warnings():
        warnings.simplefilter('error',RuntimeWarning)
        with pytest.raises(ValueError,match='float64'):
            MDAnalysisBridge(n).compute_contacts(cutoff=.1)

@pytest.mark.parametrize('bad',[
    np.ma.array([[0.,0.,0.],[1.,0.,0.]],mask=[[0,0,0],[1,0,0]]),
    np.array([[0.,0.,0.],[np.inf,0.,0.]]),
    np.array([[0,0,0],[2**54+1,0,0]],dtype=np.uint64),
    np.array([[0.,0.],[1.,0.]]),
])
def test_mutable_bad_geometry_cannot_overwrite_exports(tmp_path,bad):
    f=Fiber([[0,0,0],[1,0,0]])
    f.centerline=bad
    n=FiberNetwork([f])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        legacy=LAMMPSBridge(n);ovito=OVITOBridge(n)
    file=tmp_path/'result'
    for call in (
        lambda:to_vtk(n,file),lambda:to_vtk_xml(n,file),
        lambda:ovito.write_xyz(file),lambda:ovito.write_vtk(file),
        lambda:to_pdb(n,file,bead_spacing=2.),
        lambda:legacy.write_data_file(file,segments_per_fiber=2),
    ):
        file.write_bytes(b'KEEP')
        with pytest.raises(ValueError):call()
        assert file.read_bytes()==b'KEEP'
        file.unlink()
        with pytest.raises(ValueError):call()
        assert not file.exists()

def test_fully_observed_centerline_still_exports(tmp_path):
    f=Fiber([[0,0,0],[1,0,0]])
    f.centerline=np.ma.array(f.centerline,mask=False)
    n=FiberNetwork([f])
    to_vtk(n,tmp_path/'a.vtk')
    to_vtk_xml(n,tmp_path/'a.vtp')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        OVITOBridge(n).write_xyz(tmp_path/'a.xyz')
        LAMMPSBridge(n).write_data_file(tmp_path/'a.data',segments_per_fiber=2)
    to_pdb(n,tmp_path/'a.pdb',bead_spacing=2.)
    assert len(list(tmp_path.iterdir()))==5
