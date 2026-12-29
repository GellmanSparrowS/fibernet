from itertools import product, permutations
from dataclasses import replace
from threading import Thread
import numpy as np
import pytest
from fibernet.io.tet4_meshio import Tet4Bundle
from fibernet.sim.tet4_pore_interface import remesh_conforming_pore_wall

def cube_fixture(unit='m',side=3):
    nodes=np.indices((side+1,)*3).reshape(3,-1).T
    idx=np.arange(len(nodes)).reshape((side+1,)*3)
    cells=[];phase=[]
    for q in product(range(side),repeat=3):
        for perm in permutations(range(3)):
            corners=np.r_[np.array(q)[None],np.array(q)[None]+np.cumsum(np.eye(3,dtype=int)[list(perm)],axis=0)]
            cells.append(idx[tuple(corners.T)]);phase.append(all(side//3<=v<2*side//3 for v in q))
    cells=np.asarray(cells);phase=np.asarray(phase)
    def take(mask,offset):
        original=cells[mask];rows=np.unique(original);c=np.searchsorted(rows,original)
        scale=1e-3/side if unit=='m' else 1./side
        return Tet4Bundle(nodes[rows]*scale,c,np.uint64(2**60+offset)+np.arange(len(rows),dtype=np.uint64),
                         np.uint64(2**61+offset)+np.arange(len(c),dtype=np.uint64),
                         np.full(len(c),42,np.int64),{42:{'young_modulus_pa':2e6,'poisson_ratio':.28}},unit)
    return take(phase,100),take(~phase,1000)

def move(s):
    scale=1 if s.length_unit=='m' else .001
    x=s.points*scale
    return .025*(x-x.mean(0))+np.array([.7e-6,-.3e-6,.2e-6])

def test_exact_boundaries_stable_ids_and_unit_transfer():
    pytest.importorskip('gmsh')
    s,p=cube_fixture();sm,pm=cube_fixture('mm');rng=np.random.default_rng(11);order=rng.permutation(len(s.points))
    q=remesh_conforming_pore_wall(s,p,move(s)[order],node_ids=s.node_ids[order])
    qm=remesh_conforming_pore_wall(sm,pm,move(sm)[order],node_ids=sm.node_ids[order])
    assert q.wall_triangles==qm.wall_triangles==12
    assert np.array_equal(q.wall_node_ids,qm.wall_node_ids)
    assert np.array_equal(q.original_boundary_node_ids,qm.original_boundary_node_ids)
    assert not q.wall_node_ids.flags.writeable
    assert not np.intersect1d(q.pore.cell_ids,p.cell_ids).size
    np.testing.assert_allclose(q.volume_m3,qm.volume_m3,rtol=1e-13)
    def coordinates(z):
        order=np.argsort(z.pore.node_ids);return z.pore.points[order[np.searchsorted(z.pore.node_ids[order],z.wall_node_ids)]]
    np.testing.assert_allclose(coordinates(q),coordinates(qm)*.001,rtol=0,atol=1e-18)
    assert q.relative_volume_error<1e-10 and qm.maximum_cell_condition<1e6

def test_input_guards_and_optional_import(monkeypatch):
    import sys
    s,p=cube_fixture();u=move(s)
    for bad,badids in [(np.ma.array(u,mask=False),s.node_ids),(np.r_[u,[[0.,0.,0.]]],s.node_ids),(u,s.node_ids.astype(float))]:
        with pytest.raises((ValueError,TypeError)):remesh_conforming_pore_wall(s,p,bad,node_ids=badids)
    with pytest.raises(ValueError):remesh_conforming_pore_wall(replace(s,points=s.points*1e106),replace(p,points=p.points*1e106),u*0,node_ids=s.node_ids)
    dup=replace(s,tetrahedra=np.r_[s.tetrahedra,s.tetrahedra[:1]],cell_ids=np.r_[s.cell_ids,np.uint64(5)],material_ids=np.r_[s.material_ids,42])
    with pytest.raises(ValueError):remesh_conforming_pore_wall(dup,p,u,node_ids=s.node_ids)
    monkeypatch.setitem(sys.modules,'gmsh',None)
    with pytest.raises(ImportError,match='gmsh'):remesh_conforming_pore_wall(s,p,u,node_ids=s.node_ids)

def test_global_gmsh_state_not_taken_over():
    gmsh=pytest.importorskip('gmsh');s,p=cube_fixture();u=move(s)
    assert not gmsh.isInitialized()
    errs=[]
    def worker():
        try:remesh_conforming_pore_wall(s,p,u,node_ids=s.node_ids)
        except Exception as e:errs.append(type(e))
    th=Thread(target=worker);th.start();th.join()
    assert errs==[RuntimeError] and not gmsh.isInitialized()
    gmsh.initialize(interruptible=False)
    try:
        gmsh.model.add('external')
        with pytest.raises(RuntimeError,match='standalone'):remesh_conforming_pore_wall(s,p,u,node_ids=s.node_ids)
        assert gmsh.isInitialized() and gmsh.model.getCurrent()=='external'
    finally:gmsh.finalize()
    assert remesh_conforming_pore_wall(s,p,u,node_ids=s.node_ids).wall_triangles==12
    assert not gmsh.isInitialized()

def test_reject_hidden_tetrahedral_ghost_and_cap_triangulation_mismatch():
    from itertools import combinations
    s,p=cube_fixture();u=move(s)
    # Closed combinatorial 4-simplex embedded in one existing pore cell.
    # Every ghost triangular face has count two, so a boundary-only check
    # would miss this invalid overlapping island.
    q=p.points[p.tetrahedra[0]];center=q.mean(0)
    ghost=np.r_[center+(q-center)*.25,center[None]]
    cells=np.array(list(combinations(range(len(p.points),len(p.points)+5),4)))
    invalid=replace(p,points=np.r_[p.points,ghost],tetrahedra=np.r_[p.tetrahedra,cells],
        node_ids=np.r_[p.node_ids,np.arange(10,15,dtype=np.uint64)],cell_ids=np.r_[p.cell_ids,np.arange(20,25,dtype=np.uint64)],
        material_ids=np.r_[p.material_ids,np.full(5,42,dtype=np.int64)])
    with pytest.raises(ValueError,match='same-side|connected|volume'):remesh_conforming_pore_wall(s,invalid,u,node_ids=s.node_ids)
    # Flip a diagonal in two boundary triangles of a single planar cap
    # with a common interior apex. Vertices, area, volume remain unchanged,
    # but x-periodic P2/P1 face trace pairing becomes incompatible.
    face=[]
    xmax=p.points[:,0].max()
    for i,c in enumerate(p.tetrahedra):
        for j in range(4):
            f=np.delete(c,j)
            if np.all(p.points[f,0]==xmax):face.append((i,set(map(int,f)),int(c[j])))
    pair=None
    for a,b in combinations(face,2):
        if a[2]==b[2] and len(a[1]&b[1])==2 and len(a[1]|b[1])==4:
            pair=(a,b);break
    assert pair is not None
    a,b=pair;shared=sorted(a[1]&b[1]);exclusive=sorted(a[1]^b[1])
    c=p.tetrahedra.copy()
    for row,v in zip((a[0],b[0]),shared):c[row]=[a[2],*exclusive,v]
    with pytest.raises(ValueError,match='periodic cap triangulations'):
        remesh_conforming_pore_wall(s,replace(p,tetrahedra=c),u,node_ids=s.node_ids)

def test_remeshed_bundle_periodic_stokes_and_explicit_id_exhaustion():
    pytest.importorskip('gmsh');pytest.importorskip('skfem');pytest.importorskip('pyamg')
    from fibernet.sim.tet4_pore import solve_x_periodic_stokes
    s,p=cube_fixture();u=move(s)
    q=remesh_conforming_pore_wall(s,p,u,node_ids=s.node_ids)
    # The coarse mesh can be geometrically valid but too coarse for the
    # existing strict cap-volume flow diagnostic. Refine the same cube.
    try:
        coarse=solve_x_periodic_stokes(q.pore,viscosity_Pa_s=.001,pressure_gradient_Pa_per_m=500.)
    except ValueError as exc:
        assert 'capdelta' in str(exc)
    else:
        assert coarse.cap_volume_relative_error<=1e-2
    sf,pf=cube_fixture(side=12)
    finer=remesh_conforming_pore_wall(sf,pf,move(sf),node_ids=sf.node_ids)
    flow=solve_x_periodic_stokes(finer.pore,viscosity_Pa_s=.001,pressure_gradient_Pa_per_m=500.,solver='amg-minres',workspace_limit_bytes=1024**3)
    assert flow.axial_flow_m3_s>0 and flow.continuity_relative_error<1e-8
    ci=p.cell_ids.copy();ci[-1]=np.iinfo(np.uint64).max
    with pytest.raises(ValueError,match='uint64 ID range'):remesh_conforming_pore_wall(s,replace(p,cell_ids=ci),u,node_ids=s.node_ids)
