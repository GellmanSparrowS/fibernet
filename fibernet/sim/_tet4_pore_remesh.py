# SPDX-License-Identifier: MIT
"""Optional native exact-boundary pore remeshing for conforming Tet4 meshes."""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fibernet.io.tet4_meshio import Tet4Bundle,_integers,_points
from fibernet.sim import tet4 as core

@dataclass(frozen=True)
class PoreRemeshResult:
    pore: Tet4Bundle
    original_boundary_node_ids: np.ndarray
    wall_node_ids: np.ndarray
    solid_wall_node_ids: np.ndarray
    wall_triangles: int
    volume_m3: float
    relative_volume_error: float
    maximum_cell_condition: float

def _boundary(points,cells):
    core._validate_topology(cells)
    if len(np.unique(cells))!=len(points) or len(np.unique(points,axis=0))!=len(points):
        raise ValueError('unused or coincident mesh vertices')
    F=np.concatenate([cells[:,[j for j in range(4) if j!=i]] for i in range(4)])
    O=np.concatenate([cells[:,i] for i in range(4)])
    owners=np.tile(np.arange(len(cells)),4)
    keys=np.sort(F,axis=1);order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]))
    sorted_keys=keys[order]
    starts=np.r_[0,np.flatnonzero(np.any(sorted_keys[1:]!=sorted_keys[:-1],axis=1))+1]
    count=np.diff(np.r_[starts,len(order)])
    if np.any(count>2):raise ValueError('nonmanifold boundary')
    pair=starts[count==2]
    if len(cells)>1:
        aa=order[pair];bb=order[pair+1]
        q=points[sorted_keys[pair]]
        normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
        da=np.einsum('ij,ij->i',normal,points[O[aa]]-q[:,0])
        db=np.einsum('ij,ij->i',normal,points[O[bb]]-q[:,0])
        if not np.isfinite([da,db]).all() or np.any(da==0.) or np.any(db==0.) or np.any(np.signbit(da)==np.signbit(db)):
            raise ValueError('same-side or degenerate shared tetrahedral face')
        graph=coo_matrix((np.ones(len(aa)),(owners[aa],owners[bb])),shape=(len(cells),len(cells)))
        if connected_components(graph,directed=False,return_labels=False)!=1:
            raise ValueError('mesh must be one face-connected body')
    ix=order[starts[count==1]];F=F[ix];O=O[ix]
    q=points[F]
    flip=np.einsum('ij,ij->i',np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),points[O]-q[:,0])>0.
    F[flip]=F[flip][:,[0,2,1]]
    return F

def _sort_faces(f):
    q=np.sort(f,axis=1)
    return q[np.lexsort((q[:,2],q[:,1],q[:,0]))]

def _paired_caps(points,left_faces,right_faces):
    from scipy.spatial import cKDTree
    left=np.unique(left_faces);right=np.unique(right_faces)
    if len(left)<3 or len(left)!=len(right):raise ValueError('periodic cap vertex inventory mismatch')
    err,j=cKDTree(points[left,1:]).query(points[right,1:])
    if err.max()>2e-11 or len(np.unique(j))!=len(left):raise ValueError('periodic cap coordinates do not pair bijectively')
    lut=np.arange(len(points));lut[right]=left[j]
    if not np.array_equal(_sort_faces(left_faces),_sort_faces(lut[right_faces])):
        raise ValueError('periodic cap triangulations do not match')

def _mesh(bundle):
    if not isinstance(bundle,Tet4Bundle):raise TypeError('Tet4Bundle required')
    for x in (bundle.points,bundle.tetrahedra,bundle.node_ids,bundle.cell_ids,bundle.material_ids):
        if np.ma.isMaskedArray(x):raise ValueError('explicit unmasked mesh arrays required')
    return core._validate(bundle.points,bundle.tetrahedra,bundle.node_ids,bundle.cell_ids,bundle.material_ids,bundle.materials,bundle.length_unit)

def _next_ids(old,number):
    top=int(np.max(old,initial=0))
    if top+number>np.iinfo(np.uint64).max:raise ValueError('insufficient stable uint64 ID range for remesh')
    return np.arange(number,dtype=np.uint64)+np.uint64(top+1) if number else np.empty(0,np.uint64)

def remesh_conforming_pore_wall(solid,pore,displacement_m,*,node_ids,random_seed=1,max_tets=160000):
    """Remesh a closed conforming pore wall; preserve existing boundary IDs.
    
    The solid and pore must be conforming, non-self-intersecting, single
    face-connected reference mesh bodies in the same length unit. The
    supplied solid displacement is SI metres in explicit stable-ID order.
    The entire inner wall stays inside the unchanged rectangular outer box.
    Gmsh is an optional standalone main-thread provider; install gmsh==4.13.1.
    Local topology, opposite-side incidence, volume, wall and periodic cap
    checks do not certify arbitrary nonlocal self-intersections.

    One uniform pore material label is required. Reference solid/pore share
    all inner facets, and the outside box is fixed. Existing interior and
    cell IDs are retired. No ALE interior or fluid solve is performed.
    """
    import threading
    if threading.current_thread() is not threading.main_thread():raise RuntimeError('standalone remeshing requires the main thread')
    if type(random_seed) is not int or not 1<=random_seed<=2147483647 or type(max_tets) is not int or not 100<=max_tets<=160000:
        raise ValueError('bounded remeshing settings')
    if not isinstance(solid,Tet4Bundle) or not isinstance(pore,Tet4Bundle) or solid.length_unit!=pore.length_unit:raise ValueError('same-length-unit solid/pore bundles required')
    if not 4<=core._row_count(pore.points,'points')<=50000 or not 1<=core._row_count(pore.tetrahedra,'tetrahedra')<=160000:
        raise ValueError('reference pore size outside admitted envelope')
    if not 4<=core._row_count(solid.points,'points')<=50000 or not 1<=core._row_count(solid.tetrahedra,'tetrahedra')<=160000:
        raise ValueError('reference solid size outside admitted envelope')
    s=_mesh(solid);p=_mesh(pore)
    P=p.points;S=s.points;C=p.tetrahedra;Sc=s.tetrahedra
    labels=np.unique(p.material_ids)
    if len(labels)!=1:raise ValueError('new pore cells require one uniform material label')
    if np.ma.isMaskedArray(node_ids) or np.ma.isMaskedArray(displacement_m):raise ValueError('masked displacement or stable IDs')
    si=_integers(node_ids,(len(S),),'solid displacement node IDs',unique=True).astype(np.uint64)
    order=np.argsort(si);su=s.node_ids.astype(np.uint64)
    if not np.array_equal(si[order],np.sort(su)):raise ValueError('solid displacement IDs mismatch')
    u=_points(displacement_m)
    if u.shape!=(len(S),3):raise ValueError('one displacement row per stable solid node required')
    u=u[order[np.searchsorted(si[order],su)]]
    scale=core._LENGTH_TO_M[p.length_unit]
    Sd=S+u/scale
    if not np.isfinite(Sd).all():raise ValueError('nonfinite displaced solid')
    lo=P.min(0);hi=P.max(0);width=float(hi[0]-lo[0]);width_si=width*scale
    if not np.isfinite(width_si) or not 1e-10<=width_si<=1. or np.min(hi-lo)<=0:
        raise ValueError('box x period in metres outside periodic Stokes domain')
    if np.max((hi-lo)/width)>20. or 64*np.finfo(float).eps*max(np.max(abs(lo)),np.max(abs(hi)))/width>1e-8:
        raise ValueError('box aspect or coordinate precision outside supported domain')
    if np.any(S<=lo) or np.any(S>=hi) or np.any(Sd<=lo) or np.any(Sd>=hi):
        raise ValueError('solid must remain strictly enclosed in the fixed pore box')
    # Solid mesh remains valid with positive volume orientation. Work in
    # scale-normalized coordinates to avoid overflow/underflow in determinants.
    a=((S-lo)/width)[Sc];b=((Sd-lo)/width)[Sc]
    det=np.linalg.det(a[:,1:]-a[:,:1]);new=np.linalg.det(b[:,1:]-b[:,:1])
    if not np.isfinite(new).all() or np.any(new==0) or np.any(det==0) or np.any(np.signbit(new)!=np.signbit(det)):raise ValueError('deformed solid reverses or collapses a cell')
    PN=(P-lo)/width;SN=(S-lo)/width;SDN=(Sd-lo)/width
    F=_boundary(PN,C);SF=_boundary(SN,Sc)
    def cell_volume(x,c):
        q=x[c];return float(np.sum(abs(np.linalg.det(q[:,1:]-q[:,:1])))/6)
    def shell_volume(x,f):
        return float(np.einsum('ij,ij->i',x[f[:,0]],np.cross(x[f[:,1]],x[f[:,2]])).sum()/6)
    def close_volume(a,b):
        if not np.isfinite([a,b]).all() or min(a,b)<=0 or abs(a-b)>1e-8*max(a,b):
            raise ValueError('reference or displaced mesh volume/shell closure')
    pv=cell_volume(PN,C);sv=cell_volume(SN,Sc);sdv=cell_volume(SDN,Sc)
    boxv=float(np.prod((hi-lo)/width))
    close_volume(pv,shell_volume(PN,F));close_volume(sv,shell_volume(SN,SF))
    close_volume(sdv,shell_volume(SDN,SF));close_volume(pv+sv,boxv)
    group=np.zeros(len(F),int)
    for ax in range(3):
        for j,bound in enumerate((lo[ax],hi[ax])):
            group[np.all(P[F,ax]==bound,axis=1)]=1+2*ax+j
    if np.any(np.bincount(group,minlength=7)==0):raise ValueError('expected closed solid and all six box planes')
    _paired_caps(PN,F[group==1],F[group==2])
    for g in range(1,7):
        ax=(g-1)//2;tri=PN[F[group==g]]
        area=float(.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum())
        exact=float(np.prod(np.delete((hi-lo)/width,ax)))
        if not np.isfinite(area) or abs(area-exact)>1e-8*exact:raise ValueError('outer reference plane area mismatch')
    inner=F[group==0];wall=np.unique(inner);lookup={tuple(v):i for i,v in enumerate(S)}
    if len(lookup)!=len(S):raise ValueError('duplicate solid coordinates')
    mapped=np.array([lookup[tuple(P[k])] for k in wall],int)
    if not np.array_equal(_sort_faces(mapped[np.searchsorted(wall,inner)]),_sort_faces(SF)):raise ValueError('nonconforming solid/pore wall triangles')
    if np.intersect1d(wall,np.unique(F[group!=0])).size:raise ValueError('inner wall meets outer box')
    X=P.copy();X[wall]=Sd[mapped]
    if np.any(X[wall]<=lo) or np.any(X[wall]>=hi):raise ValueError('deformed wall intersects box')
    # Geometric normalization internal to native provider only.
    xn=(X-lo)/width
    if np.max(xn)>20:raise ValueError('box aspect outside supported range')
    try:
        import gmsh
    except (ImportError,OSError) as exc:
        raise ImportError("pore remeshing requires gmsh==4.13.1 and its native runtime") from exc
    if gmsh.__version__!='4.13.1':raise ImportError('pore remeshing requires gmsh==4.13.1')
    if gmsh.isInitialized():raise RuntimeError('standalone Gmsh session required')
    try:
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber('General.Terminal',0);gmsh.option.setNumber('General.NumThreads',1);gmsh.option.setNumber('Mesh.MeshOnlyEmpty',1);gmsh.option.setNumber('Mesh.Renumber',0)
        gmsh.model.add('fibernet_remesh')
        tags=[];assigned=set()
        for g in range(7):
            q=F[group==g];tag=gmsh.model.addDiscreteEntity(2,g+1);tags.append(tag)
            fresh=np.array([k for k in np.unique(q) if k not in assigned],dtype=int);assigned.update(map(int,fresh))
            if len(fresh):gmsh.model.mesh.addNodes(2,tag,(fresh+1).tolist(),xn[fresh].ravel().tolist())
            gmsh.model.mesh.addElementsByType(tag,2,(np.flatnonzero(group==g)+1).tolist(),(q+1).ravel().tolist())
        outer=gmsh.model.geo.addSurfaceLoop(tags[1:]);shell=gmsh.model.geo.addSurfaceLoop([tags[0]])
        vol=gmsh.model.geo.addVolume([outer,shell]);gmsh.model.geo.synchronize()
        gmsh.option.setNumber('Mesh.Algorithm3D',1);gmsh.option.setNumber('Mesh.RandomSeed',random_seed);gmsh.model.mesh.generate(3)
        tags0,coords,_=gmsh.model.mesh.getNodes();order=np.argsort(tags0);tags0=tags0[order];coords=np.asarray(coords).reshape(-1,3)[order]
        if not 4<=len(tags0)<=50000:raise ValueError('new pore node limit')
        original=np.unique(F)+1;idx=np.searchsorted(tags0,original)
        if np.any(idx>=len(tags0)) or not np.array_equal(tags0[idx],original) or not np.array_equal(coords[idx],xn[original-1]):raise ValueError('original surface nodes changed')
        cap=[];surface_rows=[]
        for g,tag in enumerate(tags):
            ty,_,nn=gmsh.model.mesh.getElements(2,tag)
            if list(ty)!=[2]:raise ValueError('boundary triangle type')
            nt=np.asarray(nn[0]).reshape(-1,3);surface_rows.append(np.searchsorted(tags0,nt))
            if g==0:
                if not np.array_equal(_sort_faces(nt),_sort_faces(F[group==0]+1)):raise ValueError('native mesh changed inner wall triangles')
            else:
                a=(g-1)//2;j=(g-1)%2;xyz=coords[np.searchsorted(tags0,nt)]
                bound=(0.,(hi-lo)[a]/width)[j]
                if np.max(abs(xyz[:,:,a]-bound))>1e-12:raise ValueError('outer boundary plane changed')
                area=lambda q:.5*np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1).sum()
                if abs(area(xyz)/area(xn[F[group==g]])-1)>1e-9:raise ValueError('outer face area changed')
                if a==0:
                    v=coords[np.searchsorted(tags0,np.unique(nt))][:,1:];cap.append(v[np.lexsort((v[:,1],v[:,0]))])
        _paired_caps(coords,surface_rows[1],surface_rows[2])
        ty,et,nn=gmsh.model.mesh.getElements(3,vol)
        if list(ty)!=[4] or not 1<=len(et[0])<=max_tets:raise ValueError('linear tetrahedra budget')
        cells=np.searchsorted(tags0,np.asarray(nn[0],np.int64).reshape(-1,4))
        coords=coords*width+lo;coords[idx]=X[original-1] # exact preserved original boundary
        q=((coords-lo)/width)[cells];jac=q[:,1:]-q[:,:1];det=np.linalg.det(jac);flip=det<0;cells[flip]=cells[flip][:,[0,2,1,3]]
        cond=float(np.max(np.linalg.cond(jac)))
        if not np.isfinite(det).all() or np.any(det==0.) or not np.isfinite(cond) or cond>1e6:raise ValueError(f'new pore cell condition {cond}')
        core._validate_topology(cells)
        if len(np.unique(cells))!=len(coords):raise ValueError('new pore has unused vertices')
        if not np.array_equal(_sort_faces(_boundary((coords-lo)/width,cells)),_sort_faces(np.concatenate(surface_rows))):
            raise ValueError('generated tetrahedral boundary differs from audited mesh facets')
        edge=cells[:,[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]].reshape(-1,2)
        graph=coo_matrix((np.ones(len(edge)),(edge[:,0],edge[:,1])),shape=(len(coords),len(coords))).tocsr()
        if connected_components(graph,directed=False,return_labels=False)!=1:raise ValueError('new pore domain disconnected')
        # Check positive remeshed volume equals the exact oriented wall+box volume.
        vs=float(np.einsum('ij,ij->i',xn[F[:,0]],np.cross(xn[F[:,1]],xn[F[:,2]])).sum()/6)
        v=float(np.sum(abs(det))/6)
        if not np.isfinite([v,vs]).all() or v<=0 or vs<=0:raise ValueError('unresolved positive remesh volume')
        close_volume(v+sdv,boxv)
        err=abs(v-vs)/vs;volume_si=v*width_si**3
        if not np.isfinite([err,volume_si]).all() or volume_si<=0 or err>1e-8:raise ValueError('remesh volume closure or SI scale')
        node_ids_new=np.empty(len(tags0),np.uint64);node_ids_new[idx]=p.node_ids.astype(np.uint64)[original-1]
        added=np.ones(len(tags0),bool);added[idx]=False;node_ids_new[added]=_next_ids(p.node_ids,len(tags0)-len(idx))
        cell_ids=_next_ids(p.cell_ids,len(cells))
        bundle=Tet4Bundle(coords,cells,node_ids_new,cell_ids,np.full(len(cells),labels[0],np.uint64),deepcopy(p.materials),p.length_unit)
        def sealed(v):return np.frombuffer(np.ascontiguousarray(v).tobytes(),dtype=v.dtype).reshape(v.shape)
        return PoreRemeshResult(bundle,sealed(p.node_ids[original-1]),sealed(p.node_ids[wall]),sealed(s.node_ids[mapped]),len(inner),volume_si,err,cond)
    finally:
        if gmsh.isInitialized():gmsh.finalize()
