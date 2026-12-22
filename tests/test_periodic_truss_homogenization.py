import numpy as np
import unittest
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.homogenization import homogenize_periodic_truss

def periodic_truss_stiffness(*args,**kwargs):
    y=homogenize_periodic_truss(*args,**kwargs)
    assert not y.stiffness.flags.writeable and not y.affine_stiffness.flags.writeable and not y.stress_stiffness.flags.writeable
    return y.stiffness,y.stress_stiffness,y.compatibility_rank,{"affine_stiffness":y.affine_stiffness,"equilibrium_relative":y.equilibrium_relative,"hill_mandel_relative":y.energy_stress_relative}


def _check_periodic_series_hill_mandel(d,repeat,reverse):
    n=3*repeat; a=2**53+11
    positions=[k+x for k in range(repeat) for x in (0.,.25,.5)]
    ns=[{'id':a+i,'position':[p+0.125]+[0.]*(d-1)} for i,p in enumerate(positions)]
    es=[]; rigidity={}; shift={}
    for i in range(n):
        key=a+n+i; x,y=a+i,a+(i+1)%n
        es.append({'id':key,'node_i':y if reverse else x,'node_j':x if reverse else y,'radius':.01})
        rigidity[key]=(3.,3.,6.)[i%3]
        if i==n-1:shift[key]=[(-1 if reverse else 1)]+[0]*(d-1)
    g=StructureGraph.from_dict({'dimension':d,'nodes':ns[::-1] if reverse else ns,'edges':es[::-1] if reverse else es})
    C,S,rank,diag=periodic_truss_stiffness(g,[repeat]+[1.]*(d-1),rigidity,shift,length_unit='m')
    expected=np.zeros_like(C); expected[0,0]=4.
    np.testing.assert_allclose(C,expected,rtol=0,atol=2e-13)
    np.testing.assert_allclose(S,expected,rtol=0,atol=2e-13)
    assert rank==n-1
    assert diag["equilibrium_relative"]<1e-14 and diag["hill_mandel_relative"]<1e-14
    assert diag["affine_stiffness"][0,0]==4.5 or np.isclose(diag["affine_stiffness"][0,0],4.5)
    bad=rigidity.copy(); bad[next(iter(bad))]=0.
    with unittest.TestCase().assertRaises(ValueError):periodic_truss_stiffness(g,[repeat]+[1.]*(d-1),bad,shift,length_unit='m')


def _check_periodic_engineering_shear_and_axis_loops(d,diagonal):
    a=2**53+1000
    ns=[{'id':a,'position':[0.]*d}]; es=[]; rigidity={}; shift={}
    dirs=[np.r_[1,1,np.zeros(d-2)].astype(int)] if diagonal else list(np.eye(d,dtype=int))
    for v in dirs:
        jj=[]
        for p in (.25,.5):
            nid=a+len(ns); jj.append(nid)
            ns.append({'id':nid,'position':(p*v).tolist()})
        for k,(i,j) in enumerate(zip([a,*jj],[*jj,a])):
            eid=a+100+len(es)
            es.append({'id':eid,'node_i':i,'node_j':j,'radius':.01})
            rigidity[eid]=(3.,3.,6.)[k]
            if k==2: shift[eid]=v.tolist()
    g=StructureGraph.from_dict({'dimension':d,'nodes':ns,'edges':es})
    C,S,rank,diag=periodic_truss_stiffness(g,[1.]*d,rigidity,shift,length_unit='m')
    expected=np.zeros_like(C)
    if diagonal:
        q=np.array([.5,.5,.5] if d==2 else [.5,.5,0.,0.,0.,.5])
        expected=4*np.sqrt(2)*np.outer(q,q)
        assert C[0,-1]>0 and C[-1,-1]>0
    else:
        expected[:d,:d]=4*np.eye(d)
    np.testing.assert_allclose(C,expected,rtol=0,atol=2e-13)
    np.testing.assert_allclose(S,expected,rtol=0,atol=2e-13)
    assert rank==2*len(dirs)

def _complex_fixture():
    directions=np.array([(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1)])
    p=[np.zeros(3)]; edges=[]; shifts={}; q={}
    for j,v in enumerate(directions):
        idx=[]
        for u in (.23,.61):
            idx.append(len(p)); p.append(v*u)
        for k,(a,b) in enumerate(zip([0,*idx],[*idx,0])):
            i=len(edges); edges.append((a,b)); shifts[i]=v if k==2 else [0,0,0]
            q[i]=(1.1+.17*j)*[1.,2.,.6][k]
    # Coupling fibers exchange load between neighbors, not independent loops.
    for a,b in ((1,3),(2,4),(3,5),(4,6),(7,9),(8,10),(9,11),(10,12),(1,11),(2,12),(5,7),(6,8)):
        k=len(edges); edges.append((a,b)); shifts[k]=[0,0,0]; q[k]=.9+k*.015
    p=np.array(p)
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=p_i.tolist()) for i,p_i in enumerate(p)],
       edges=[dict(id=i,node_i=a,node_j=b,radius=.01) for i,(a,b) in enumerate(edges)]))
    return g,p,edges,shifts,q

def _check_complex_cell():
    g,p,edges,shifts,q=_complex_fixture()
    C,S,rank,diag=periodic_truss_stiffness(g,[1,1,1],q,shifts,length_unit='m')
    # Independent scalar constrained energy: explicit compatibility matrix
    # with a full 3-D matrix strain and pin translation only.
    A=np.zeros((len(edges),3*(len(p)-1))); d=[]; weight=[]
    for k,(i,j) in enumerate(edges):
        delta=p[j]-p[i]+shifts[k]; L=np.linalg.norm(delta); t=delta/L
        if i:A[k,3*(i-1):3*i]-=t
        if j:A[k,3*(j-1):3*j]+=t
        d.append(delta)
        weight.append(q[k]/L)
    d=np.array(d);w=np.sqrt(weight)
    rng=np.random.default_rng(191); max_err=0.
    for _ in range(30):
        e=rng.normal(size=6)*.001
        a,b,c,yz,xz,xy=e
        eps=np.array([[a,xy/2,xz/2],[xy/2,b,yz/2],[xz/2,yz/2,c]])
        macro=np.einsum('ij,jk,ik->i',d,eps,d)/np.linalg.norm(d,axis=1)
        # Solve with the independent displacement representation by symmetric
        # pseudoinverse (only this moderate contrast fixture).
        k=A.T@(w[:,None]**2*A)
        rhs=A.T@(w*w*macro)
        u=-np.linalg.pinv(k,rcond=1e-11)@rhs
        energy=.5*np.linalg.norm(w*(A@u+macro))**2
        expected=.5*e@C@e
        max_err=max(max_err,abs(energy/expected-1))
        np.testing.assert_allclose(energy,expected,rtol=1e-8)
    assert rank==24 and min(np.linalg.eigvalsh(C))>0.
    assert diag["hill_mandel_relative"]<1e-12

class TestPeriodicTruss(unittest.TestCase):
    def test_coupled_3d_energy(self):
        _check_complex_cell()
    def test_series(self):
        for d in (2,3):
            for repeat in (1,2,4,8):
                for reverse in (False,True):
                    with self.subTest(d=d,repeat=repeat,reverse=reverse):
                        _check_periodic_series_hill_mandel(d,repeat,reverse)
    def test_shear_loops(self):
        for d in (2,3):
            for diagonal in (False,True):
                with self.subTest(d=d,diagonal=diagonal):
                    _check_periodic_engineering_shear_and_axis_loops(d,diagonal)
    def test_stiff_dangling_unresolved_or_independent(self):
        for connected in (False,True):
            x = [(0.,.5),(.25,.5),(.5,.5)]
            edges=[(0,1),(1,2),(2,0)]
            if connected:
                x.append((-.5,.5)); edges.append((0,3))
            else:
                x.extend([(0.,0.),(.5,0.)]); edges.append((3,4))
            g=StructureGraph.from_dict(dict(dimension=2,nodes=[
                dict(id=i,position=y) for i,y in enumerate(x)],edges=[
                dict(id=i,node_i=a,node_j=b,radius=.01) for i,(a,b) in enumerate(edges)]))
            q={0:1e-20,1:1e-20,2:2e-20,3:1e24}
            if connected:
                with self.assertRaisesRegex(ValueError,"rank"):
                    periodic_truss_stiffness(g,[1,1],q,{2:[1,0]},length_unit="m")
            else:
                C,S,rank,d=periodic_truss_stiffness(g,[1,1],q,{2:[1,0]},length_unit="m")
                np.testing.assert_allclose(C[0,0],4e-20/3,rtol=1e-12)
                np.testing.assert_allclose(S,C,rtol=1e-12,atol=1e-34)
                assert rank==3

    def test_periodic_node_gauge(self):
        points=np.array([(0.,0.),(.25,0.),(.5,0.)])
        edgepairs=[(0,1),(1,2),(2,0)]
        q={0:3.,1:3.,2:6.}
        for gauge in (np.zeros((3,2),int),np.array([[3,-2],[-7,9],[5,4]])):
            g=StructureGraph.from_dict(dict(dimension=2,nodes=[
                dict(id=i,position=y.tolist()) for i,y in enumerate(points+gauge)],edges=[
                dict(id=i,node_i=a,node_j=b,radius=.01) for i,(a,b) in enumerate(edgepairs)]))
            shifts={i:(np.array([int(i==2),0])+gauge[a]-gauge[b]).tolist()
                    for i,(a,b) in enumerate(edgepairs)}
            C,S,rank,_=periodic_truss_stiffness(g,[1,1],q,shifts,length_unit="m")
            np.testing.assert_allclose(C,np.diag([4.,0.,0.]),atol=1e-13)
            np.testing.assert_allclose(S,C,atol=1e-13)

    def test_near_mechanism_rank_not_assumed_from_svd(self):
        for y in (0.,1e-18,1e-16,1e-13,1e-10,1e-6):
            g=StructureGraph.from_dict(dict(dimension=2,nodes=[
                dict(id=i,position=z) for i,z in enumerate([(0.,0.),(.25,y),(.5,0.)])],
                edges=[dict(id=i,node_i=a,node_j=b,radius=.01) for i,(a,b) in enumerate([(0,1),(1,2),(2,0)])]))
            C,S,r,d=periodic_truss_stiffness(g,[1,1],{0:3.,1:3.,2:6.},{2:[1,0]},length_unit="m")
            if y:
                assert r==3
                np.testing.assert_equal(C,0.)
            else:
                assert r==2
                np.testing.assert_allclose(C,np.diag([4.,0.,0.]),atol=1e-13)

    def test_large_integer_gauge_in_mm(self):
        g=StructureGraph.from_dict(dict(dimension=2,nodes=[
            dict(id=i,position=z) for i,z in enumerate([(0.,0.),(.25+2**30,0.),(.5,0.)])],
            edges=[dict(id=i,node_i=a,node_j=b,radius=.01) for i,(a,b) in enumerate([(0,1),(1,2),(2,0)])]))
        C,S,r,_=periodic_truss_stiffness(g,[1,1],{0:3.,1:3.,2:6.},
                       {0:[-2**30,0],1:[2**30,0],2:[1,0]},length_unit="mm")
        np.testing.assert_allclose(C,np.diag([4000.,0.,0.]),rtol=2e-13,atol=2e-10)
    def test_invalid_box(self):
        g,_,_,shifts,q=_complex_fixture()
        for bad in ([True,True,True],["1","1","1"],[1,1],[1,0,1]):
            with self.assertRaises(ValueError):
                homogenize_periodic_truss(g,bad,q,shifts,length_unit="m")
if __name__=='__main__':unittest.main()
