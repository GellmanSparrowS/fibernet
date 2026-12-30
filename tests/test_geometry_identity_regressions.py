import math,json,numpy as np,pytest
from fibernet import Fiber,FiberNetwork,Crosslink,Material
from fibernet.core.fiber import CrossSection
from fibernet.core.pbc import PeriodicBox
from fibernet.analysis.snapshot_features import compute_features

@pytest.mark.parametrize("scale",[1e-3,1.,1e3])
def test_067_nested_faces_exact_area(scale):
 p=np.array([[0,0],[10,0],[10,10],[0,10],[3,3],[7,3],[7,7],[3,7]],float)*scale
 e=np.array([[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4]])
 result=compute_features(p,e)
 np.testing.assert_allclose(np.sort(result['pore_areas'])/scale**2,[16,84],rtol=2e-12)
 assert result['pore_count']==2
 assert result['pore_perim_mean']/scale==pytest.approx(36)
 assert result['porosity']==pytest.approx(1)

def test_073_bridge_true_sample_coordinates():
 a=Fiber(np.array([[0.,0.,0.],[1.,0.,0.],[5.,0.,0.]]))
 b=Fiber(np.array([[1.,1.,0.],[1.,2.,0.],[1.,8.,0.]]))
 n=FiberNetwork(fibers=[a,b]);assert n.connect_components(max_gap=1.001)==1
 assert len(n.fibers)==3 and len(n.crosslinks)==2
 for cl in n.crosslinks:
  for fidx,u in [(cl.fiber_i,cl.param_i),(cl.fiber_j,cl.param_j)]:
   f=n.fibers[fidx];s=u*(len(f.centerline)-1);assert abs(s-round(s))<1e-14
   np.testing.assert_array_equal(f.centerline[int(round(s))],cl.position)
 assert any(cl.fiber_i==0 and cl.param_i==.5 for cl in n.crosslinks)

def fixture_saved():
 a=Fiber(np.array([[0.,0.,0.],[1.,0.,0.],[3.,0.,0.]]),radius=.25,fiber_id=2**54+3,material=Material(youngs_modulus=3e6,poissons_ratio=.31,extra={'units':'SI','v':[1,2]}),cross_section=CrossSection.RECTANGULAR,cross_section_params={'width':.6,'height':.4},segments=2)
 b=Fiber(np.array([[1.,-1.,0.],[1.,0.,0.],[1.,2.,0.]]),radius=.15,fiber_id=2**54+3,segments=2)
 return FiberNetwork(fibers=[a,b],crosslinks=[Crosslink(0,1,.5,.5,np.array([1.,0.,0.]),strength=5.2,stiffness=7.4)],metadata={'source':'synthetic','labels':[2**55+5]})

def test_079_080_json_preserves_physical_indices_labels_parameters(tmp_path):
 n=fixture_saved();p=tmp_path/'exact.json';n.save_json(p);r=FiberNetwork.load_json(p)
 assert r.to_dict()==n.to_dict()
 assert [f.fiber_id for f in r.fibers]==[2**54+3]*2
 assert r.crosslinks[0].fiber_i==0 and r.crosslinks[0].fiber_j==1
 # graph and legacy FiberNetwork readers must not exchange incompatible kinds
 with pytest.raises(ValueError):FiberNetwork.from_dict({'nodes':[],'edges':[]})
 before=p.read_bytes();n.metadata={1:'a','1':'b'}
 with pytest.raises(ValueError):n.save_json(p)
 assert p.read_bytes()==before

def test_080_hdf5_extended_roundtrip(tmp_path):
 h5py=pytest.importorskip('h5py');n=fixture_saved();p=tmp_path/'exact.h5'
 n.save_hdf5(p,format_version='0.2.0')
 # Export is public, no native HDF5 loader is advertised. Independently
 # read actual HDF5 datasets/attributes rather than inventing an API.
 with h5py.File(p,'r') as hf:
  assert hf.attrs['version']=='0.2.0' and json.loads(hf.attrs['metadata'])==n.metadata
  for i,f in enumerate(n.fibers):
   x=hf['fibers'][f'fiber_{i}'];np.testing.assert_array_equal(np.asarray(x['centerline']),f.centerline)
   assert int(x.attrs['fiber_id'])==f.fiber_id and float(x.attrs['radius'])==f.radius
   assert json.loads(x.attrs['cross_section_params'])==f.cross_section_params
   assert json.loads(x.attrs['material'])==f.material.to_dict()
  link=hf['crosslinks']['cl_0'];cl=n.crosslinks[0]
  for k in ('fiber_i','fiber_j','param_i','param_j','crosslink_type','stiffness','strength'):assert link.attrs[k]==getattr(cl,k)
  np.testing.assert_array_equal(np.asarray(link['position']),cl.position)
 from fibernet.api import load
 with pytest.raises(ValueError):load(str(p))

def test_083_unequal_section_axes_and_thin_wall():
 p=np.array([[0.,0.,0.],[1.,0.,0.]])
 f=Fiber(p,radius=4.,cross_section=CrossSection.RECTANGULAR,cross_section_params={'width':6.,'height':2.})
 np.testing.assert_allclose(f.second_moment_area,[4.,36.],rtol=1e-14)
 f=Fiber(p,radius=4.,cross_section=CrossSection.ELLIPTICAL,cross_section_params={'semi_minor':2.})
 np.testing.assert_allclose(f.second_moment_area,[8*math.pi,32*math.pi],rtol=1e-14)
 r=1.;ri=np.nextafter(r,0.);f=Fiber(p,radius=r,cross_section=CrossSection.HOLLOW_CIRCULAR,cross_section_params={'inner_radius':ri})
 from decimal import Decimal,localcontext
 with localcontext() as d:
  d.prec=80;exact=float((Decimal.from_float(r)**4-Decimal.from_float(ri)**4)*Decimal.from_float(math.pi)/4)
 np.testing.assert_allclose(f.second_moment_area,[exact,exact],rtol=2e-15)

@pytest.mark.parametrize("scale",[1e-9,1.,1e6])
def test_085_nonuniform_circle_and_degenerate(scale):
 theta=np.array([0.,.001,.04,.35,1.,1.2]);R=3*scale
 p=np.c_[R*np.cos(theta),R*np.sin(theta),np.zeros(len(theta))]
 np.testing.assert_allclose(Fiber(p).curvature(),np.full(len(theta),1/R),rtol=3e-10)
 with pytest.raises(ValueError):Fiber(np.array([[0.,0.,0.],[1.,0.,0.],[0.,0.,0.]])).curvature()

def test_256_legacy_multicell_replication_fail_closed():
 n=fixture_saved();box=PeriodicBox([10.,10.,10.])
 with pytest.raises(NotImplementedError):box.replicate(n,(2,1,1))
 with pytest.raises(NotImplementedError):box.replicate(n,(1,1,1))
 r=PeriodicBox([10.,10.,10.],origin=[-5.,-5.,-5.]).replicate(n,(1,1,1))
 assert len(r.fibers)==2 and len(r.crosslinks)==1
 assert [f.fiber_id for f in r.fibers]==[f.fiber_id for f in n.fibers]

def test_198_parallel_graph_projection_and_lossless_native_exchange():
 from fibernet import StructureGraph
 g=StructureGraph.from_numpy([[0.,0.,0.],[1.,0.,0.]],[[0,1],[1,0]],[.02,.035],dimension=3,node_ids=[2**54+3,2**54+5],edge_ids=[2**55+7,2**55+9])
 x=g.to_networkx();assert x.is_multigraph() and x.number_of_edges()==2
 y=StructureGraph.from_networkx(x,dimension=3);assert y.num_edges==2
 np.testing.assert_array_equal(sorted(e.radius for e in y.edges.values()),[.02,.035])
 native=g.to_networkx_lossless();r=StructureGraph.from_networkx_lossless(native);assert r.to_dict()==g.to_dict()
 assert len(r.edges)==2 and set(r.edges)=={2**55+7,2**55+9}
