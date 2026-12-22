import unittest,itertools
from fractions import Fraction
import numpy as np
from fibernet.sim.voxel_pore import rasterize_periodic_fiber_pore as raster
from fibernet.core.structure_graph import StructureGraph
from fibernet.sim.voxel_pore import solve_periodic_voxel_permeability
BASE=2**54
def make():
    rng=np.random.default_rng(7)
    L=np.array([1.,1.17,.86])
    p=rng.uniform(.11,.89,(8,3))*L
    conn=[(i,(i+1)%8) for i in range(8)]+[(0,4),(1,6),(5,2)]
    sh={BASE+100+k:tuple(rng.integers(-2,3,3)) for k in range(len(conn))}
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=BASE+i,position=x.tolist()) for i,x in enumerate(p)],edges=[
      dict(id=BASE+100+k,node_i=BASE+i,node_j=BASE+j,radius=float(rng.uniform(.03,.06))) for k,(i,j) in enumerate(conn)]))
    return g,L,sh
def brute(g,L,sh,N,offset):
    x=np.stack(np.meshgrid(*[(np.arange(N)+offset[k])*L[k]/N for k in range(3)],indexing='ij'),axis=-1).reshape(-1,3)
    y=np.ones(len(x),bool)
    for eid,e in g.edges.items():
        a=g.nodes[e.node_i].position;b=g.nodes[e.node_j].position+np.asarray(sh.get(eid,(0,0,0)))*L
        d=b-a
        for img in itertools.product(range(-3,4),repeat=3):
            v=x-a-np.array(img)*L
            t=np.clip(v@d/(d@d),0,1)
            y&=np.sum((v-t[:,None]*d)**2,axis=-1)>e.radius**2
    return y.reshape((N,)*3)
class Test(unittest.TestCase):
    def test_brute_reverse_units_and_permutation(self):
        g,L,sh=make();off=np.array([.1,.7,.3])
        a=raster(g,L,sh,length_unit='mm',resolution=11,sample_offset=off)
        np.testing.assert_array_equal(a,brute(g,L,sh,11,off))
        with self.assertRaises(ValueError):a.setflags(write=True)
        raw=g.to_dict()
        raw['nodes'].reverse();raw['edges'].reverse()
        for e in raw['edges']:e['node_i'],e['node_j']=e['node_j'],e['node_i'];e['radius']*=1000
        for n in raw['nodes']:n['position']=(np.asarray(n['position'])*1000).tolist()
        out=raster(StructureGraph.from_dict(raw),1000*L,{k:tuple(-np.asarray(v)) for k,v in sh.items()},
                   length_unit='um',resolution=11,sample_offset=off)
        np.testing.assert_array_equal(a,out)
        order=[2,0,1]
        raw=g.to_dict()
        for n in raw['nodes']:n['position']=np.asarray(n['position'])[order].tolist()
        perm=raster(StructureGraph.from_dict(raw),L[order],{k:tuple(np.asarray(v)[order]) for k,v in sh.items()},
                    length_unit='mm',resolution=11,sample_offset=off[order])
        np.testing.assert_array_equal(perm,a.transpose(order))
        result=solve_periodic_voxel_permeability(a,L,length_unit='mm')
        result2=solve_periodic_voxel_permeability(perm,L[order],length_unit='mm')
        np.testing.assert_allclose(result2.permeability_m2,result.permeability_m2[np.ix_(order,order)],rtol=1e-7,atol=1e-16)
    def test_near_contact_boundary(self):
        # Independent rational distance oracle at a sample whose nearest
        # periodic capsule is within one binary64 ulp of the surface.
        L=np.array([.9066021828463976,.9314933910827834,.8091353646901975])
        a=[.3438815310849577,.8936429188836125,.7852817267454402]
        b=[.6233206910747402,.7386881454554349,.47398743274045957]
        shift=(-2,-2,-2);radius=.1897121135859985
        Q=lambda x:Fraction(float(x))
        X=tuple(Q(l)*i/4 for l,i in zip(L,(0,1,2)))
        d=tuple(Q(v)-Q(u)+Q(l)*j for u,v,l,j in zip(a,b,L,shift))
        d2=sum(v*v for v in d)
        sq=[]
        for image in itertools.product(range(-3,4),repeat=3):
            v=tuple(x-Q(u)-Q(l)*i for x,u,l,i in zip(X,a,L,image))
            t=min(Fraction(1),max(Fraction(0),sum(x*y for x,y in zip(v,d))/d2))
            sq.append(sum((x-t*y)**2 for x,y in zip(v,d)))
        nearest=min(sq);labels=[]
        for rr in (np.nextafter(radius,0.),radius,np.nextafter(radius,np.inf)):
            g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=BASE,position=a),
                dict(id=BASE+1,position=b)],edges=[dict(id=BASE+100,node_i=BASE,node_j=BASE+1,radius=float(rr))]))
            actual=raster(g,L,{BASE+100:shift},length_unit='mm',resolution=4,sample_offset=(0.,)*3)
            expected=nearest>Q(rr)**2
            self.assertEqual(bool(actual[0,1,2]),expected)
            labels.append(expected)
        self.assertGreater(len(set(labels)),1)
    def test_admission(self):
        g,L,sh=make()
        for shifts,length,res,off in [(sh,L,True,(.5,)*3),({True:(1,0,0)},L,8,(.5,)*3),
                 ({next(iter(sh)):(1.,0,0)},L,8,(.5,)*3),({next(iter(sh)):(np.int64(-2**63),0,0)},L,8,(.5,)*3),(sh,[1,1,1e-9],8,(.5,)*3),
                 (sh,[True,1,1],8,(.5,)*3),(sh,L,8,(1.,.5,.5))]:
            with self.assertRaises((ValueError,TypeError)):
                raster(g,length,shifts,length_unit='mm',resolution=res,sample_offset=off)
if __name__=='__main__': unittest.main()
