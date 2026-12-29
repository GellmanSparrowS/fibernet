import numpy as np
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
BASE=2**54
E=1e6
MAT=Material(youngs_modulus=E,poissons_ratio=.3)


def _fixture(shape=(2,2,2), *, irregular=False, Q=np.eye(3), unit=1., reverse=False, images=None,
             rectangular=False):
    shape=np.array(shape);coords=np.array(list(np.ndindex(*shape)),float)
    rows={tuple(v):i for i,v in enumerate(coords)}
    A=np.array([[1.,.13,.05],[0.,1.,.06],[0.,0.,1.]]) if irregular else np.eye(3)
    cell=A@np.diag(shape)
    xyz=(coords+np.random.default_rng(48).uniform(-.10,.10,coords.shape))@A.T if irregular else coords
    if images is None:images=np.zeros((len(coords),3),int)
    pos=(xyz+images@cell.T)@Q.T
    graph_nodes=[dict(id=BASE+i,position=(x*unit).tolist()) for i,x in enumerate(pos)]
    edges=[];shifts={};sections={}
    for i,x in enumerate(coords.astype(int)):
        for axis,v in enumerate(np.eye(3,dtype=int)):
            target=x+v;j=rows[tuple(target%shape)]
            shift=target//shape
            d=xyz[j]+cell@shift-xyz[i]
            key=BASE+1000+len(edges)
            if rectangular:
                raise ValueError("only circular test fixture")
            shifts[key]=tuple(map(int,(-1 if reverse else 1)*(shift+images[i]-images[j])))
            edges.append(dict(id=key,node_i=BASE+(j if reverse else i),node_j=BASE+(i if reverse else j),
                              radius=float(np.sqrt(.0025/np.pi)*unit)))
    if reverse:
        graph_nodes.reverse();edges.reverse()
    return StructureGraph.from_dict(dict(dimension=3,nodes=graph_nodes,edges=edges)),Q@cell*unit,shifts,sections

