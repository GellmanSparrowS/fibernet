"""Curved rectangular reference directors, independent compliance and roll."""
import importlib.util
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.spatial.transform import Rotation
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.sections import RectangularBeamSection
from fibernet.sim.geometrically_exact import solve_geometrically_exact_frame_3d
from fibernet.sim._geometric_reference import geometry_quality

R=.015; B=R/np.sqrt(15); E=2e9; NU=.3; G=E/(2*(1+NU))
W=.0004; D=.0018; ID=2**53+1001

def centerline(t):
    return np.c_[R*np.cos(t),R*np.sin(t),B*t]

def exact_frame(t,phase):
    radial=np.c_[np.cos(t),np.sin(t),np.zeros(len(t))]
    tangent=np.c_[-R*np.sin(t),R*np.cos(t),np.full(len(t),B)]/np.hypot(R,B)
    other=np.cross(tangent,radial)
    phi=phase-t*B/np.hypot(R,B)
    y=radial*np.cos(phi[:,None])+other*np.sin(phi[:,None])
    return np.stack((tangent,y,np.cross(tangent,y)),axis=2)

def section(phase):
    return RectangularBeamSection(W,D,exact_frame(np.array([0.]),phase)[0,:,1])

def test_bishop_holonomy_and_reversal():
    # The tangent returns to itself after one helix turn, but the material
    # axes do not: integrated torsion gives exactly -pi/2 director rotation.
    phase=.6; errors=[]
    for n in (25,49):
        pts=centerline(np.linspace(0,2*np.pi,n));q=geometry_quality(pts,2,5,section(phase))
        physical=q['frames']@q['section_chart'].T
        exact=exact_frame(np.linspace(0,2*np.pi,len(physical)),phase)
        errors.append(np.max(abs(physical-exact)))
    assert errors[-1] < .0006 and errors[-1]<errors[0]/4
    y0,y1=physical[[0,-1],:,1]
    angle=np.arctan2(physical[0,:,2]@y1,y0@y1)
    assert angle==pytest.approx(-np.pi/2,abs=.001)
    reversed_q=geometry_quality(pts[::-1],2,5,RectangularBeamSection(W,D,y1))
    reverse=reversed_q['frames']@reversed_q['section_chart'].T
    np.testing.assert_allclose(reverse[::-1],physical@np.diag([-1,1,-1]),atol=1e-12)


def test_native_chart_does_not_reorient_material():
    pts=centerline(np.linspace(0,2*np.pi,33))
    # A purely radial material axis cannot always fit this native rotation
    # chart. Arbitrary roll is forbidden: the solver must reject it.
    with pytest.raises(ValueError,match="rotation singularity"):
        geometry_quality(pts,2,5,section(0.))


def graph(pts,reverse=False,scale=1.):
    return StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=ID,position=(pts[0]*scale).tolist()),dict(id=ID+1,position=(pts[-1]*scale).tolist())],edges=[dict(id=ID+2,node_i=ID+int(reverse),node_j=ID+1-int(reverse),radius=.0005*scale,internal_points=(pts[1:-1][::-1 if reverse else 1]*scale).tolist())]))

@pytest.mark.skipif(not importlib.util.find_spec('exudyn'),reason='optional native backend')
def test_native_helix_complementary_energy_and_physical_roll():
    span=np.pi/2; pts=centerline(np.linspace(0,span,25));F=np.array([.00004,-.00003,.00002]); values=[]
    t=np.linspace(0,span,10001);p=centerline(t)
    odd=np.arange(1.,2001.,2.); J=D*W**3/3*(1-192*W/(np.pi**5*D)*sum(np.tanh(np.pi*D*odd/(2*W))/odd**5))
    k=np.array([E*W*D,(5/6)*G*W*D,(5/6)*G*W*D,G*J,E*W*D**3/12,E*D*W**3/12])
    def solve(g,sec,F,unit='m'):
        return solve_geometrically_exact_frame_3d(g,length_unit=unit,fixed_node_ids=[ID],forces_by_id={ID+1:F},material_override=Material(youngs_modulus=E,poissons_ratio=NU),section_override={ID+2:sec},reference_tolerance_m=2e-5,subdivisions=2,load_steps=16)
    for phase in (.6,1.1):
        sec=section(phase); frame=exact_frame(t,phase)
        f=np.einsum('nji,j->ni',frame,F); m=np.einsum('nji,nj->ni',frame,np.cross(pts[-1]-p,F))
        truth=simpson(.5*np.sum(np.c_[f,m]**2/k,axis=1),x=t)*np.hypot(R,B)
        a=solve(graph(pts),sec,F); values.append(a.strain_energy_J)
        assert a.strain_energy_J==pytest.approx(truth,rel=.002)
        assert a.force_residual_N < 1e-10*np.linalg.norm(F)
        q=geometry_quality(pts,2,5,sec);yend=(q['frames']@q['section_chart'].T)[-1,:,1]
        Q=Rotation.from_rotvec([.17,.12,-.21]).as_matrix()
        other=solve(graph(pts@Q.T,True,1000.),RectangularBeamSection(W,D,Q@yend),Q@F,'mm')
        assert other.strain_energy_J==pytest.approx(a.strain_energy_J,rel=1e-5)
        np.testing.assert_allclose(other.displacements_m,a.displacements_m@Q.T,rtol=2e-5,atol=1e-11)
    assert values[1]/values[0]>1.6

@pytest.mark.skipif(not importlib.util.find_spec('exudyn'),reason='optional native backend')
def test_reject_local_cross_section_folding_before_native_assembly():
    # A long tight curve can satisfy the overall length/width check while
    # the swept corner radius is too large relative to local curvature.
    radius=.005;t=np.linspace(0,3.6*np.pi,49)
    p=np.c_[np.zeros(len(t)),radius*np.cos(t),radius*np.sin(t)]
    with pytest.raises(ValueError,match='local curvature bound'):
        solve_geometrically_exact_frame_3d(graph(p),length_unit='m',fixed_node_ids=[ID],
            forces_by_id={ID+1:[1e-5,0,0]},material_override=Material(youngs_modulus=E,poissons_ratio=NU),
            section_override={ID+2:RectangularBeamSection(1.8*radius,1.8*radius,[1,0,0])},
            subdivisions=2,reference_tolerance_m=1e-5)

@pytest.mark.skipif(not importlib.util.find_spec('exudyn'),reason='optional native backend')
def test_curved_network_roll_changes_stored_energy_order():
    from scipy.interpolate import CubicSpline
    positions=[]; pairs=[]
    for layer in range(4):
        for j in range(6):
            theta=2*np.pi*j/6+.14*layer
            positions.append([.004*layer,.0016*np.cos(theta),.0016*np.sin(theta)])
            pairs.append((6*layer+j,6*layer+(j+1)%6,False))
            if layer:
                pairs.append((6*(layer-1)+j,6*layer+j,True))
    p=np.asarray(positions); ids=[ID+i for i in range(len(p))]
    edges=[];material={};sections=[{},{}]; t=np.linspace(0,1,5)[:,None]
    for i,(a,b,curved) in enumerate(pairs):
        key=ID+100+i; d=p[b]-p[a];radial=np.r_[0,p[a,1:]+p[b,1:]]
        radial-=d*(d@radial)/(d@d);radial/=np.linalg.norm(radial)
        edge=dict(id=key,node_i=ids[a],node_j=ids[b],radius=.00006)
        tangent=d/np.linalg.norm(d)
        if curved:
            other=np.cross(tangent,radial)
            points=p[a]+t*d+.00045*np.sin(np.pi*t)*radial+.00012*np.sin(2*np.pi*t)*other
            edge['internal_points']=points[1:-1].tolist()
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))];s/=s[-1]
            tangent=CubicSpline(s,points,axis=0)(0.,1);tangent/=np.linalg.norm(tangent)
        radial-=tangent*(tangent@radial);radial/=np.linalg.norm(radial)
        sections[0][key]=RectangularBeamSection(.000055,.00018,radial)
        sections[1][key]=RectangularBeamSection(.000055,.00018,np.cross(tangent,radial))
        material[key]=Material(youngs_modulus=1e9*(.85+.1*(i%4)),poissons_ratio=.3)
        edges.append(edge)
    g=StructureGraph.from_dict(dict(dimension=3,nodes=[dict(id=i,position=x.tolist()) for i,x in zip(ids,p)],edges=edges))
    for load, expected in ((.015,1),(.12,-1)):
        energy=[]
        for sec in sections:
            result=solve_geometrically_exact_frame_3d(g,length_unit='m',fixed_node_ids=ids[:6],
                forces_by_id={i:[load/6,.08*load/6,.04*load/6] for i in ids[-6:]},
                section_override=sec,material_override=material,reference_tolerance_m=4e-6,
                subdivisions=2,load_steps=48)
            assert result.force_residual_N < 1e-9*load
            assert result.moment_residual_Nm < 1e-9*load*.012
            assert sum(x.total_J for x in result.edge_strain_energy.values())==pytest.approx(result.strain_energy_J,rel=1e-10)
            energy.append(result.strain_energy_J)
        # Specific finite-load energy comparison, not a universal stiffness or
        # dissipation ranking. Geometry, section area and material are equal.
        assert expected*(energy[0]-energy[1]) > .05*max(energy)

def test_native_swept_section_jacobian_at_corners():
    from fibernet.sim._geometric_reference import _section_sweep_margin
    rng=np.random.default_rng(19);sec=section(.6)
    S=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    for _ in range(20):
        v=rng.normal(size=3)*.0002;w=rng.normal(size=3)
        exact=min(np.linalg.det(np.column_stack((v+np.cross(w,[0,y,z]),[0,1,0],[0,0,1])))
                  for y in (-W/2,W/2) for z in (-D/2,D/2))
        got=_section_sweep_margin(S.T@v,S.T@w,S,sec)
        assert got <= exact+1e-18
        assert got==pytest.approx(exact,abs=1e-16)
