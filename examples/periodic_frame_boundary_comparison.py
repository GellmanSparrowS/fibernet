"""Compare periodic and affine end constraints on the same cut 3D beam network.

Run with python -m examples.periodic_frame_boundary_comparison [--study | --ensemble].
Small-strain welded Euler–Bernoulli rods. Affine (kinematic uniform) boundary
conditions set all cut-node translations to the macroscopic strain field
and their microrotations to zero. Periodic pairs instead share translations
after removing the affine jump, and share free microrotations. Volume means
the full cubic cell; rod volume is additive, not a welded-solid union.
The default measures one axial mode. With --six-modes, engineering shear
is included: a small axial gap need not imply a small shear gap.
--rotation-study also checks affine translations with independent free cut-node
rotations and periodic pairs with zero cut-node rotations. The former is a
boundary control, not canonical KUBC.
--ensemble compares paired boundary effects against all between-seed differences
at one size (4 mm, 12 seeds by default). The topology and checkerboard phases
are fixed. Seeds change only the nodal jitter; radii adjust to keep each rod's
nominal material volume. Pairwise differences share samples and are descriptive.
No statistical RVE convergence or traction-boundary comparison is claimed.
"""
import argparse
from itertools import combinations, product
from fibernet.core.material import Material
from fibernet.core.structure_graph import StructureGraph
import json,time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from fibernet.ml.beam_frame_fem import BeamFrameFEM
from fibernet.sim.homogenization import homogenize_periodic_frame

AMP_MM = .012
RADIUS_MM = (.017, .022)
E_PA = (220e6, 68e6)

def make_cell(n, field):
    p = 2*n
    node = lambda c: 2**54 + int(np.ravel_multi_index(tuple(c), (p,p,p)))
    nodes, edges, shifts, materials = [], [], {}, {}
    volume = np.zeros(2)
    material = [Material(youngs_modulus=E, poissons_ratio=.29) for E in E_PA]
    slender = 0.
    for c in product(range(p), repeat=3):
        a = np.asarray(c)
        i = node(c)
        X = .5*a + .25 + field[c]
        nodes.append(dict(id=i, position=X.tolist()))
        for d in range(3):
            b = a.copy()
            b[d] += 1
            carry, wrap = np.divmod(b, p)
            cc = tuple(wrap)
            D = .5*(b-a) + field[cc] - field[c]
            L = np.linalg.norm(D)
            phase = (sum(c) + d) % 2
            r = RADIUS_MM[phase] * np.sqrt(.5/L)
            slender = max(slender, r/L)
            key = 2**55 + 5*(i-2**54) + d
            edges.append(dict(id=key, node_i=i, node_j=node(cc), radius=float(r)))
            shifts[key] = tuple(map(int, carry))
            materials[key] = material[phase]
            volume[phase] += np.pi*r*r*L
    if slender > .07:
        raise ValueError("radius-to-length limit exceeded")
    np.testing.assert_allclose(volume, 12*n**3*np.pi*np.square(RADIUS_MM)*.5, rtol=2e-13)
    G = StructureGraph.from_dict(dict(dimension=3, nodes=nodes, edges=edges))
    if len(G.edges) != len(edges):
        raise RuntimeError("periodic duplicate geometric edges were lost")
    return G,shifts,materials,edges,volume

def compare(n=2, seed=6331, *, six_modes=False, rotation_study=False):
 if type(n) is not int or n not in (2,3,4):
  raise ValueError("n must be 2, 3 or 4")
 if type(seed) is not int or not 0<=seed<2**32:
  raise ValueError("seed must be an unsigned 32-bit integer")
 def require(ok,message):
  if not ok: raise ValueError(message)
 t=time.monotonic()
 field=np.random.default_rng(seed).normal(size=(2*n,2*n,2*n,3))
 field-=field.mean(axis=(0,1,2))
 field*=AMP_MM/np.sqrt(np.mean(np.sum(field**2,axis=-1)))
 require(np.max(np.linalg.norm(field,axis=-1))<=.060,"jitter exceeds geometry envelope")
 G, shifts, mats, edges, vol=make_cell(n,field)
 h=homogenize_periodic_frame(G,[n]*3,shifts,length_unit='mm',material_override=mats)
 coords=[np.asarray(node.position) for node in G.nodes.values()]
 rows={int(i):k for k,i in enumerate(G.nodes)}
 require(set(rows)=={int(vertex) for edge in edges for vertex in (edge["node_i"],edge["node_j"])}
         and set(G.edges)==set(shifts),"stable node or rod identities changed")
 labels=list(range(len(coords))); boundary=[]
 segments,radii,materials,inventory=[],[],[],[0.,0.]
 for e in edges:
  i,j=rows[e['node_i']],rows[e['node_j']]
  shift=np.array(shifts[e['id']]); axis=np.flatnonzero(shift)
  parts=[(i,j)]
  D=coords[j]+n*shift-coords[i]
  if len(axis):
   a=axis[0]; lam=(n-coords[i][a])/D[a]
   require(0.<lam<1.,"wrapping segment did not straddle its face")
   hi=coords[i]+lam*D; hi[a]=n
   lo=hi-n*shift
   np.testing.assert_allclose(hi-lo,n*shift,rtol=0,atol=1e-15)
   require(lo[a]==0. and hi[a]==n,"cut pair is not on the matching faces")
   require(all(0.<hi[b]<n for b in range(3) if b!=a),"unexpected multi-face crossing")
   k=len(coords)
   coords.extend((hi,lo)); labels.extend((k,k)); boundary.extend((k,k+1))
   parts=[(i,k),(k+1,j)]
  length=sum(np.linalg.norm(coords[v]-coords[u]) for u,v in parts)
  np.testing.assert_allclose(length,np.linalg.norm(D),rtol=1e-13,atol=0)
  segments.extend(parts); radii.extend([e['radius']]*len(parts))
  material=mats[e['id']]; materials.extend([material]*len(parts))
  inventory[int(material.youngs_modulus==E_PA[1])]+=np.pi*e['radius']**2*length
 np.testing.assert_allclose(inventory,vol,rtol=1e-12,atol=0)
 X=np.array(coords)*1e-3; V=(n*1e-3)**3; edge_array=np.array(segments).T
 macro=np.diag([1e-3,0.,0.]); e=np.array([1e-3 if k=='xx' else 0. for k in h.voigt_order])
 require(np.count_nonzero(e)==1,"unknown axial Voigt component")
 target=np.column_stack((X@macro,np.zeros_like(X))).ravel()
 beam=BeamFrameFEM(*[E_PA[0],.29])
 fixed=np.array(boundary)
 q=beam.solve_3d(edge_array,X,np.array(radii)*1e-3,edge_materials=materials,
      prescribed_disp={int(i):target[6*i:6*i+6] for i in fixed},fixed_nodes=[],damping=0.)
 K=q['K']; u=q['u'].ravel()
 remap=np.unique(labels,return_inverse=True)[1]
 ind=(6*remap[:,None]+np.arange(6)).ravel()
 T=sparse.coo_matrix((np.ones(len(ind)),(np.arange(len(ind)),ind))).tocsr()[:,3:]
 p=target+T@spsolve((T.T@K@T).tocsc(),-T.T@(K@target))
 def verify(z):
  r=K@z
  W=.5*z@r
  np.testing.assert_allclose(W,.5*target@r,rtol=1e-7,atol=0)
  rr=r.reshape(-1,6)
  reaction_stress=rr[:,:3].T@X/V
  np.testing.assert_allclose(2*W/V,np.sum(reaction_stress*macro),rtol=1e-7,atol=0)
  return W
 Wp=verify(p); Wa=verify(u); ref=.5*V*e@h.stiffness@e
 np.testing.assert_allclose(Wp,ref,rtol=1e-7,atol=0)
 require(Wa>=Wp*(1-1e-12),"affine energy cannot be smaller than periodic energy")
 report=dict(n=n,seed=seed,nodes=len(coords),edges=len(segments),ports=len(fixed),
   V_m3=V,phase_volume_mm3=vol.tolist(),PBC_Pa=2*Wp/(V*1e-6),KUBC_Pa=2*Wa/(V*1e-6),
   gap=Wa/Wp-1,public_periodic_rel=Wp/ref-1,seconds=time.monotonic()-t,
   cut_phase_volume_mm3=inventory, period_work_J=Wp, affine_work_J=Wa,
   original_node_id_min=min(rows),original_edge_id_min=min(G.edges))
 if six_modes or rotation_study:
  free=np.setdiff1d(np.arange(len(ind)),(6*fixed[:,None]+np.arange(6)).ravel())
  ta=sparse.eye(len(ind),format="csc")[:,free]
  extra=()
  if rotation_study:
   # In the affine/free control the two faces retain separate rotation DOFs.
   translation_dofs=(6*fixed[:,None]+np.arange(3)).ravel()
   af=sparse.eye(len(ind),format="csc")[:,np.setdiff1d(np.arange(len(ind)),translation_dofs)]
   # In periodic/zero only the shared cut-pair rotations are removed.
   pair_rotations=(6*np.unique(remap[fixed])[:,None]+np.arange(3,6)).ravel()-3
   pz=T[:,np.setdiff1d(np.arange(T.shape[1]),pair_rotations)]
   extra=(af,pz)
  report["six_modes"]=_six_mode_report(K,T,ta,X,V,h,fixed,extra)
 return report


def _six_mode_report(K,tp,ta,X,V,h,fixed,extra=()):
 # Columns ordered xx, yy, zz, yz, xz, xy; shear strain gamma=2*epsilon_ij.
 order=('xx','yy','zz','yz','xz','xy')
 if tuple(h.voigt_order)!=order:
  raise ValueError("Voigt order changed")
 basis=np.zeros((6,3,3))
 for k,(u,v) in enumerate(((0,0),(1,1),(2,2),(1,2),(0,2),(0,1))):
  basis[k,u,v]=basis[k,v,u]=1. if u==v else .5
 targets=np.column_stack([np.column_stack((X@a,np.zeros_like(X))).ravel() for a in basis])
 from scipy.sparse.linalg import splu
 C=[]
 mixed=np.array([.9,-.4,.2,.6,-.35,.77])*1e-3
 mixed_strain=np.einsum("k,kij->ij",mixed,basis)
 mixed_target=np.column_stack((X@mixed_strain,np.zeros_like(X))).ravel()
 receipt=[]
 for T in (tp,ta,*extra):
  start=time.monotonic()
  lu=splu((T.T@K@T).tocsc())
  fact=time.monotonic()-start
  def recover(x):
   return x+T@lu.solve(-T.T@(K@x))
  u=recover(targets*1e-3)
  r=K@u
  raw=u.T@r/(V*1e-6)
  measured=targets.T@r/(V*1e-3)
  np.testing.assert_allclose(raw,measured,rtol=5e-8,atol=2e-7)
  np.testing.assert_allclose(raw,raw.T,rtol=5e-8,atol=2e-7)
  A=(raw+raw.T)/2
  wm=recover(mixed_target)
  rf=K@wm
  independent=float(wm@rf/V)
  np.testing.assert_allclose(independent,mixed@A@mixed,rtol=1e-8,atol=0.)
  np.testing.assert_allclose(independent,mixed_target@rf/V,rtol=1e-8,atol=0.)
  # Independent face-virial check: only the actual cut-face reactions enter.
  # Cut-node rotation work vanishes for both primary boundary conditions.
  face_force=rf.reshape(-1,6)[fixed,:3]
  face_stress=face_force.T@X[fixed]/V
  face_response=np.einsum("kij,ij->k",basis,face_stress)
  face_power=float(face_response@mixed)
  np.testing.assert_allclose(face_power,independent,rtol=1e-8,atol=0.)
  np.testing.assert_allclose(face_response,A@mixed,rtol=1e-7,atol=2e-8)
  lam_min=float(np.linalg.eigvalsh(A)[0])
  if lam_min<=0.:
   raise ValueError("energy tensor is not positive definite")
  C.append(A)
  receipt.append(dict(factor_s=fact,seconds=time.monotonic()-start,reduced_dofs=T.shape[1],
       LU_nnz=lu.L.nnz+lu.U.nnz, energy_condition=np.linalg.cond(A),
       mixed_energy_density_J_m3=.5*independent, minimum_tensor_eigenvalue_Pa=lam_min,
       mixed_face_hill_mandel_relative_error=abs(face_power/independent-1.)))
 p,a=C[:2]
 np.testing.assert_allclose(p,h.stiffness,rtol=5e-8,atol=2e-7)
 from scipy.linalg import eigh
 gap=eigh(a-p,p,eigvals_only=True)
 # The checked tensor is not clipped: preserve the signed numerical residual.
 tol=256*np.finfo(float).eps*max(np.linalg.cond(p),np.linalg.cond(a),1.)
 if min(gap)<-tol:
  raise ValueError("affine-minus-periodic energy is not positive semidefinite")
 result=dict(voigt_order=order, PBC_Pa=p.tolist(), KUBC_Pa=a.tolist(),
   relative_energy_gap_eigenvalues=gap.tolist(), psd_roundoff_tolerance=tol,
   relative_shear_diag=(np.diag(a)[3:]/np.diag(p)[3:]-1).tolist(),
   mixed_engineering_strain=mixed.tolist(), mixed_energy_relative_gap=(
       receipt[1]["mixed_energy_density_J_m3"]/receipt[0]["mixed_energy_density_J_m3"]-1.),
   solver_receipts=receipt)
 if extra:
  af,pz=C[2:]
  pairs={"affine_zero_minus_affine_free":(a,af),
         "periodic_zero_minus_periodic_free":(pz,p),
         "affine_zero_minus_periodic_zero":(a,pz)}
  # The fourth nested comparison (affine zero vs periodic free) is above.
  nested={}
  for key,(upper,lower) in pairs.items():
   values=eigh(upper-lower,p,eigvals_only=True)
   tolerance=256*np.finfo(float).eps*max(np.linalg.cond(upper),np.linalg.cond(lower),
                                         np.linalg.cond(p),1.)
   if min(values)<-tolerance:
    raise ValueError(key+" is not positive semidefinite")
   nested[key]=values.tolist()
  result["rotation_study"]=dict(affine_free_Pa=af.tolist(),periodic_zero_Pa=pz.tolist(),
      nested_gap_eigenvalues=nested,solver_receipts=receipt[2:],
      affine_free_minus_periodic_zero=eigh(af-pz,p,eigvals_only=True).tolist(),
      affine_free_minus_periodic_free=eigh(af-p,p,eigvals_only=True).tolist())
 return result


def compare_ensemble(n=4, seed=412700, count=12):
    """Compare boundary-condition gaps and geometric spread at one fixed size.

    All gaps use the same denominator: strain energy in the ensemble mean
    periodic tensor. The spectral metric is the largest absolute directional
    energy change; the second metric is the RMS of the six generalized
    eigenvalues. Neither is a direction-averaged error, nor a confidence bound.
    """
    if type(n) is not int or n not in (2,3,4):
        raise ValueError("n must be 2, 3 or 4")
    if type(count) is not int or not 2<=count<=12:
        raise ValueError("count must be 2 to 12")
    if type(seed) is not int or not 0<=seed<=2**32-count:
        raise ValueError("the consecutive seeds must fit in uint32")
    samples=[compare(n,k,six_modes=True) for k in range(seed,seed+count)]
    p,a=(np.asarray([s["six_modes"][key] for s in samples])
         for key in ("PBC_Pa","KUBC_Pa"))
    baseline=p.mean(axis=0)
    from scipy.linalg import eigh

    def summarize(differences):
        eigen=np.asarray([eigh(d,baseline,eigvals_only=True) for d in differences])
        stats=np.column_stack((np.max(abs(eigen),axis=1),
                               np.sqrt(np.mean(eigen**2,axis=1))))
        return {name:dict(min=float(col.min()),median=float(np.median(col)),max=float(col.max()))
                for name,col in zip(("max_abs_directional","rms_eigenvalue"),stats.T)}

    pairs=list(combinations(range(count),2))
    return dict(
        n=n, seeds=[s["seed"] for s in samples], pair_count=len(pairs),
        reference_periodic_mean_Pa=baseline.tolist(),
        phase_volume_fractions=(np.array(samples[0]["phase_volume_mm3"])/n**3).tolist(),
        paired_boundary=summarize(a-p),
        between_seed_periodic=summarize([p[i]-p[j] for i,j in pairs]),
        between_seed_affine=summarize([a[i]-a[j] for i,j in pairs]),
        scope=("Fixed topology and checkerboard phases; random nodal jitter and "
               "volume-preserving radius adjustment. Pairwise differences are "
               "descriptive, not independent observations or RVE convergence."),
        samples=samples)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--study",action="store_true")
    group.add_argument("--ensemble",action="store_true",
                       help="compare paired boundary effects and geometric variability (4 mm, 12 seeds)")
    parser.add_argument("--six-modes",action="store_true",help="compare the full engineering-Voigt tensors")
    parser.add_argument("--rotation-study",action="store_true")
    args=parser.parse_args()
    if args.ensemble:
        if args.rotation_study:
            parser.error("--rotation-study cannot be combined with --ensemble")
        print(json.dumps(compare_ensemble(),sort_keys=True))
        return
    design=[(n,base+n) for n in (2,3,4) for base in (6329,7329)] if args.study else [(2,6331)]
    for n,seed in design:
        print(json.dumps(compare(n,seed,six_modes=args.six_modes,rotation_study=args.rotation_study),sort_keys=True))


if __name__=="__main__":
    main()
