import os,sys,subprocess,hashlib,importlib,runpy
from pathlib import Path
from unittest.mock import patch
import numpy as np,pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fibernet.core.fiber import Fiber
from fibernet.core.network import FiberNetwork,Crosslink
from fibernet.viz import renderer,render3d,advanced,graph_plot,visualization
from fibernet import api
def net(points):
    n=FiberNetwork(dimension=3)
    for p in points:n.add_fiber(Fiber(centerline=np.array(p,float),radius=.1))
    return n

@pytest.mark.parametrize("dims",[2,3])
def test_physical_render_visibility_and_svg(dims,tmp_path):
    n=net([[[20,20,0],[21,21,1]],[[21,20,0],[22,21,1]]])
    fun=renderer.render_network_2d if dims==2 else renderer.render_network_3d
    kwargs=dict(normalize=False)
    path=tmp_path/'fiber.svg'
    fig=fun(n,save_path=path,**kwargs)
    assert 'path' in path.read_text()
    fig.canvas.draw()
    a=np.asarray(fig.canvas.buffer_rgba())
    # Cyan/green fiber pixels must actually be visible, not just coordinates.
    assert np.sum((a[:,:,1]>30)&(a[:,:,1]>a[:,:,0]+20.))>20
    assert fig.axes[0].get_xlim()[0]<20<22<fig.axes[0].get_xlim()[1]
    plt.close(fig)

def test_grid_parameter_generation_and_first_failure(tmp_path,monkeypatch):
    n=net([[[0,0,0],[1,1,0]]])
    for ncols in (1,2,3):
        fig=renderer.render_comparison_grid([n,n],['a','b'],ncols=ncols,save_path=tmp_path/f'{ncols}.svg')
        assert len(fig.axes)>=2
        plt.close(fig)
    with pytest.raises(ValueError,match="one title"):
        renderer.render_comparison_grid([n],[],save_path=tmp_path/'bad')
    name='audit_grid_test'
    calls=[]
    @api.register_generator(name)
    def custom(number):
        calls.append(number)
        if number==3:raise RuntimeError("synthetic generation failure")
        return n
    try:
        fig=renderer.render_parametric_study(name,'number',[1,2],{},ncols=1,save_path=tmp_path/'ok.svg')
        assert calls==[1,2] and len(fig.axes)==2
        plt.close(fig)
        with pytest.raises(ValueError,match="synthetic generation failure"):
            renderer.render_parametric_study(name,'number',[1,3,4],{},save_path=tmp_path/'bad.svg')
        assert calls==[1,2,1,3] and not (tmp_path/'bad.svg').exists()
    finally:api._registry.generators.pop(name)

def test_spatial_length_and_isolated_population():
    nx=pytest.importorskip('networkx')
    G=nx.Graph();G.add_node(0,pos=[0,0,0]);G.add_node(1,pos=[0,0,10]);G.add_edge(0,1)
    fig,axes=graph_plot.plot_structure_stats(G)
    assert '10.0000' in axes[2].get_title()
    plt.close(fig)
    q=net([[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]],[[0,2,0],[1,2,0]]])
    q.add_crosslink(Crosslink(0,1,.5,.5,np.array([.5,.5,0.])))
    fig=visualization.plot_statistics(q)
    heights=[p.get_height() for p in fig.axes[0].patches]
    assert heights==[1,2]
    plt.close(fig)

@pytest.mark.parametrize("n",[2,3,5,11])
@pytest.mark.parametrize("reverse",[False,True])
def test_cross_section_one_normal_crossing(n,reverse):
    pts=np.column_stack([np.zeros(n)+2,np.zeros(n)+4,np.linspace(-2,2,n)])
    if reverse:pts=pts[::-1]
    fig,ax=advanced.plot_cross_section(net([pts]),position=0,thickness=3)
    assert len(ax.patches)==1
    assert ax.patches[0].center==(2.,4.)
    assert ax.patches[0].radius==.1
    plt.close(fig)

def test_cross_section_oblique_and_parallel():
    fig,ax=advanced.plot_cross_section(net([[[0,0,-1],[2,0,1]],[[0,1,0],[2,1,0]]]),position=0)
    assert len(ax.patches)==1 and ax.patches[0].center==(1.,0.)
    assert len(ax.lines)==1 and 'radius glyphs' in ax.get_title()
    plt.close(fig)

def test_renderer_deformation_adapter_complete_ordered(monkeypatch):
    record=[];created=[]
    class Plotter:
        def __init__(self,**kw):created.append(1)
        def add_mesh(self,*a,**k):pass
        def add_axes(self):pass
    class Spline:
        def __init__(self,pts,**kw):record.append(np.array(pts))
        def tube(self,**kw):return self
    class Provider:pass
    Provider.Plotter=Plotter;Provider.Spline=Spline
    monkeypatch.setattr(render3d,'_require_pyvista',lambda:Provider)
    points=[[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]]]
    n=net(points)
    for v in (np.empty(0),np.ones(12),np.ones((4,3)),np.ma.array(np.ones(24),mask=np.arange(24)==0),np.r_[np.nan,np.ones(23)]):
        with pytest.raises(ValueError):render3d.render_deformation(n,v)
    assert not created
    for flip in (False,True):
        record.clear()
        pts=points[::-1] if flip else points
        n=net(pts)
        u=np.zeros((4,6));u[:,:3]=[2.,3.,4.]
        render3d.render_deformation(n,u)
        for i,original in enumerate(pts):
            np.testing.assert_array_equal(record[2*i],np.array(original)+[2,3,4])
            np.testing.assert_array_equal(record[2*i+1],original)

def test_backend_registry_is_not_dispatch():
    name='audit_private_test'
    @api.register_backend(name)
    def call():return 12
    try:
        assert name in api.list_backends() and call()==12
        with pytest.raises(ValueError,match="no public dispatcher"):
            api.simulate_dynamics(None,backend=name)
        with pytest.raises(ValueError,match="distinct registration"):
            api.register_backend(name)(lambda:0)
    finally:api._registry.backends.pop(name)

def test_script_import_and_checkpoint_directory_isolation(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys,"dont_write_bytecode",True)
    for mod in ('fibernet.scripts.validate_3d_units','fibernet.scripts.validate_3d_v2'):
        sys.modules.pop(mod,None)
        before=list(sys.path);attempts=[]
        with patch('os.makedirs',lambda p,*a,**k:attempts.append(p)):
            importlib.import_module(mod)
        assert sys.path==before and not attempts and not list(tmp_path.iterdir())
    from fibernet.scripts import validate_3d_units as a,validate_3d_v2 as b
    b.save_checkpoint({"completed":["a"],"results":[]},tmp_path/'one')
    b.save_checkpoint({"completed":["b"],"results":[]},tmp_path/'two')
    assert b.load_checkpoint(tmp_path/'one')['completed']==['a']
    assert b.load_checkpoint(tmp_path/'two')['completed']==['b']
    assert not (tmp_path/'output_data').exists()
    # Explicit main directory, no scientific-validation claim: only output plumbing.
    monkeypatch.setattr(a.fn,'list_units_3d',lambda:[])
    assert a.main(tmp_path/'main')
    assert (tmp_path/'main'/'validation_results.json').exists()
    assert not (tmp_path/'output_data').exists()

@pytest.mark.parametrize("name",["01_mechanical_analysis","02_structure_comparison","04_buckling_analysis","05_chiral_braided_structures","06_uncertainty_quantification","07_electromagnetic_analysis","16_fiber_bundles"])
def test_historical_example_is_inert_and_explicit(name):
    root=Path(__file__).resolve().parents[1]
    # Installed tests may omit checkout examples; source integration has them.
    if not (root/'examples'/f'{name}.py').exists():
        root=Path(os.environ.get("AUDIT_VIS_EXAMPLES_ROOT",root))
    script=root/'examples'/f'{name}.py'
    if not script.exists():pytest.skip("source checkout examples not installed")
    module=runpy.run_path(str(script))
    assert callable(module["main"])
    p=subprocess.run([sys.executable,'-B',str(script)],capture_output=True,text=True)
    assert p.returncode==2 and 'unsupported' in p.stdout and not p.stderr
    assert (script.parent/'_archived'/script.name).exists()
