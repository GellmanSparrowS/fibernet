import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
import fibernet as fn
from fibernet.viz.render import render_trajectory
from fibernet.viz.visualization import visualize_damage_evolution

def test_180_real_pixels():
    g=fn.StructureGraph(dimension=2)
    for p in [(0,0,0),(2,1,0),(3,-1,0)]: g.add_node(p)
    g.add_edge(0,1);g.add_edge(1,2)
    f=render_trajectory(g,[g.node_positions()],np.array([1.0,1.5]),n_frames=1)
    f.canvas.draw(); c=f.axes[0].collections[0]
    a=np.asarray(f.canvas.buffer_rgba()).copy(); c.set_visible(False)
    f.canvas.draw(); b=np.asarray(f.canvas.buffer_rgba()).copy()
    changed=np.count_nonzero(np.any(a!=b,axis=-1))
    print("changed pixels",changed,"color count",len(c.get_colors()))
    plt.close(f)
    assert changed>100 and len(c.get_colors())==2

def test_201_signed_interval():
    f=visualize_damage_evolution(dict(strain=[0,.1,.2,.2,.1],stress=[0,10,6,7,9],damage=[0]*5,broken_elements=[0]*5))
    values=f.axes[3].lines[0].get_ydata()
    print("slopes",values)
    np.testing.assert_allclose(values,[100,-40,np.nan,-20],equal_nan=True)
    plt.close(f)

def test_267_dir_without_heavy_import():
    import sys
    import fibernet.ml as ml
    import fibernet.rl as rl
    before=set(sys.modules)
    assert set(ml.__all__)<=set(dir(ml))
    assert set(rl.__all__)<=set(dir(rl))
    assert "FiberGNN" in dir(ml) and "FiberDesignEnv" in dir(rl)
    assert set(sys.modules)==before

def field_fixture():
    return fn.FiberNetwork(fibers=[fn.Fiber(np.array([[0.,0,0],[1,0,0],[2,0,0]]),radius=.05),
                                   fn.Fiber(np.array([[0.,1,0],[1,1,0]]),radius=.05)])

def test_254_fields():
    from fibernet.viz.advanced import plot_temperature_field, plot_stress_field, plot_displacement_field
    n=field_fixture()
    f,a=plot_temperature_field(n,np.array([100,120,140,300,300]))
    actual=a.collections[0].get_array()
    print("temperature segments",actual)
    np.testing.assert_array_equal(actual,[110,130,300])
    f,a=plot_stress_field(n,np.array([1,2,3]),vmax=7)
    np.testing.assert_array_equal(a.collections[0].get_array(),[1,2,3])
    assert a.collections[0].get_clim()==(1.,7.)
    f,a=plot_stress_field(n,np.array([1,2]))
    np.testing.assert_array_equal(a.collections[0].get_array(),[1,1,2])
    f,a=plot_displacement_field(n,np.array([[1.,0,0]]*3+[[8.,0,0]]*2))
    assert a.collections[0].get_clim()==a.collections[1].get_clim()==(1.,8.)
    for draw, val in [(plot_temperature_field,[1,2,3]),(plot_stress_field,[1]),(plot_displacement_field,np.zeros((4,3)))]:
        with pytest.raises(ValueError): draw(n,val)
    with pytest.raises(ValueError): plot_temperature_field(n,np.ma.array([1,2,3,4,5],mask=[0,0,0,1,0]))
    plt.close("all")

def test_271_full_ledger():
    from types import SimpleNamespace
    from fibernet.examples.fiber_adhesion_web import summarize
    r=SimpleNamespace(minimum_surface_gap_m=np.array([1.,-1.,0.]),energy_J=np.array([[0,0,0,4.],[0,0,0,3.],[0,0,0,2.]]),energy_ledger_J=np.array([4.,4.,4.]),sphere_velocities_m_per_s=np.zeros((3,3)))
    actual=summarize(r,.1)
    print("energy residual",actual["peak_absolute_energy_residual_J"])
    assert actual["peak_absolute_energy_residual_J"]==0

def test_203_batch_preserves_colors():
    from fibernet.viz.render import render_stress_3d
    from fibernet.sim.accelerated import SimResult
    g=fn.StructureGraph(dimension=3)
    for i in range(33): g.add_node([i, i%2, i%3])
    for i in range(32): g.add_edge(i,i+1)
    vals=np.linspace(2,10,32)
    r=SimResult(edge_forces=vals,deformed_positions=g.node_positions())
    f=render_stress_3d(g,r)
    col=f.axes[0].collections
    print("3d line artists",len(col))
    assert len(col)==1
    np.testing.assert_allclose(col[0].get_colors(),plt.get_cmap("RdYlBu_r")(plt.Normalize(2,10)(vals)))
    assert len(col[0]._segments3d)==32
    plt.close(f)

def triangle_graph():
    g=fn.StructureGraph(dimension=3)
    for p in [(0,0,0),(2,0,0),(0,1,1)]: g.add_node(p)
    g.add_edge(0,1);g.add_edge(1,2)
    return g

def test_181_shared_geometric_scale():
    from fibernet.viz.render import render_deformation_3d, render_gallery_3d, render_trajectory_3d, render_multi_angle_3d
    from fibernet.sim.accelerated import SimResult
    g=triangle_graph(); p=g.node_positions(); new=p.copy(); new[:,0]*=2
    r=SimResult(displacements=new-p,deformed_positions=new,edge_forces=np.ones(2))
    d=g.copy()
    for i,n in enumerate(sorted(d.nodes)): d.nodes[n].position=new[i]
    def check(f):
        a,b=[x for x in f.axes if x.name=="3d" and x.get_visible()][:2]
        print("x limits",a.get_xlim(),b.get_xlim())
        assert a.get_xlim()==b.get_xlim() and a.get_ylim()==b.get_ylim() and a.get_zlim()==b.get_zlim()
        span=np.array([np.diff(a.get_xlim())[0],np.diff(a.get_ylim())[0],np.diff(a.get_zlim())[0]])
        np.testing.assert_allclose(a.get_box_aspect()/a.get_box_aspect().max(),span/span.max())
    check(render_deformation_3d(g,r))
    check(render_gallery_3d([g,d]))
    check(render_trajectory_3d(g,[p,new]))
    f=render_multi_angle_3d(g)
    assert [a.get_title() for a in f.axes if a.name=="3d"][1:4]==["Front (YZ)","Side (XZ)","Top (XY)"]
    plt.close("all")

def test_182_no_fake_zero_fields():
    from fibernet.viz.render import render_deformation_3d,render_stress_3d,render_comparison_3d
    from fibernet.sim.accelerated import SimResult
    g=triangle_graph(); r=SimResult()
    for draw in (render_deformation_3d,render_stress_3d,render_comparison_3d):
        with pytest.raises(ValueError,match="unavailable"): draw(g,r)
    r=SimResult(displacements=np.zeros((3,3)),deformed_positions=g.node_positions(),edge_forces=np.array([2.,3.]))
    f=render_deformation_3d(g,r)
    assert f.axes[-1].get_ylim()[0] == 0
    f=render_comparison_3d(g,r)
    assert "Axial Force" in [a.get_title() for a in f.axes if a.name=="3d"][-1]
    plt.close("all")

def test_253_stress_without_values_rejected():
    from fibernet.visualization import NetworkVisualizer
    vv=NetworkVisualizer(field_fixture())
    count=len(plt.get_fignums())
    with pytest.raises(ValueError,match="plot_stress_field"):
        vv.plot_2d(color_by="stress")
    assert len(plt.get_fignums())==count
    fig=vv.plot_2d(color_by="length")
    assert len(fig.axes)==2
    plt.close("all")

@pytest.mark.parametrize("has_force",[False,True])
def test_181_comparison_actual_projected_scale(has_force):
    from mpl_toolkits.mplot3d import proj3d
    from fibernet.viz.render import render_comparison_3d
    from fibernet.sim.accelerated import SimResult
    g=fn.StructureGraph(dimension=3)
    for p in [(0,0,0),(10,0,0),(10,1,0),(0,1,0)]: g.add_node(p)
    for a,b in [(0,1),(1,2),(2,3),(3,0)]: g.add_edge(a,b)
    old=g.node_positions(); new=old.copy(); new[:,0]*=2
    r=SimResult(displacements=new-old,deformed_positions=new,
                edge_forces=np.arange(1.,5.) if has_force else None)
    f=render_comparison_3d(g,r,elevation=90,azimuth=0)
    f.canvas.draw()
    axes=[a for a in f.axes if a.name=="3d"]
    def pixels(ax,pts):
        x,y,_=proj3d.proj_transform(*pts.T,ax.get_proj())
        p=ax.transData.transform(np.c_[x,y])
        return np.linalg.norm(p[[1,2]]-p[[0,1]],axis=1)
    before=pixels(axes[0],old);after=pixels(axes[1],new)
    print("comparison pixel magnification",after/before)
    np.testing.assert_allclose(after/before,[2.,1.],rtol=1e-10)
    np.testing.assert_allclose([a.bbox.width for a in axes],axes[0].bbox.width,rtol=1e-10)
    plt.close(f)
