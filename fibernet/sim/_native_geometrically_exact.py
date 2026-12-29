# SPDX-License-Identifier: MIT
"""Optional native equilibrium backend for bounded welded beam frames."""
from collections.abc import Mapping
from numbers import Integral, Real
import numpy as np
from scipy.spatial.transform import Rotation
import exudyn as ex
from exudyn.itemInterface import (NodeRigidBodyRxyz,ObjectBeamGeometricallyExact,MarkerNodeRigid,
 ObjectJointGeneric,LoadForceVector,LoadTorqueVector,ObjectGround,MarkerBodyRigid)
from fibernet.core.structure_graph import StructureGraph
from fibernet.core.material import Material
from fibernet.sim.nodal_controls import prepare_nodal_controls
from fibernet.units import LENGTH_FACTORS
from ._geometric_reference import select_reference_bounded, current_segment_lengths
from .sections import (_rectangular_properties, _resolve_rectangular_sections, _rectangular_axes)

from ._ge_frame_common import frame, _MAX_FRAME_EDGES, _MAX_NATIVE_SEGMENTS

def _rectangular_frame(delta, section):
    R = _rectangular_axes(delta, section)
    # The section is invariant under a simultaneous signed permutation of
    # principal axes and their stiffness coefficients. Choose this native
    # chart only when needed; convert returned section vectors back to the
    # requested axes. This is not a rotation of the physical section.
    S=np.eye(3)
    if abs(R[0,2]) > np.sin(1.3):
        S=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        R=R@S
    return R, Rotation.from_matrix(R).as_euler("XYZ"), S


def _chart_properties(properties, S):
    A,Iy,Iz,J=properties
    return (A,Iy,Iz,J) if S[1,1] else (A,Iz,Iy,J)


def _native_section(E,G,density,properties,kappa,length_ref,force_ref):
    A,Iy,Iz,J=properties
    sec=ex.BeamSection()
    # Static only. Positive inertia consistent with the physical area moments.
    sec.massPerLength=density*A*length_ref
    sec.inertia=np.diag([density*(Iy+Iz)/length_ref,density*Iy/length_ref,density*Iz/length_ref])
    sec.stiffnessMatrix=np.diag([E*A/force_ref,kappa*G*A/force_ref,kappa*G*A/force_ref,
         G*J/(force_ref*length_ref**2),E*Iy/(force_ref*length_ref**2),E*Iz/(force_ref*length_ref**2)])
    diag=np.diag(sec.stiffnessMatrix)
    if not (np.isfinite(diag).all() and np.all((diag>=1e-12)&(diag<=1e12))):
        raise ValueError("normalized stiffness outside supported range")
    if not np.isfinite(sec.massPerLength) or sec.massPerLength<=0 or not (np.isfinite(sec.inertia).all() and np.all(np.diag(sec.inertia)>0)):
        raise ValueError("invalid normalized inertia")
    return sec,diag


def _native_circular_section(E,G,density,radius,length_ref,force_ref):
    """The native static circular section, shared by both frame constraints."""
    A=np.pi*radius**2; I=np.pi*radius**4/4
    return _native_section(E,G,density,(A,I,I,2*I),.9,length_ref,force_ref)


def solve(g, *, length_unit, fixed_node_ids, forces_by_id=None, moments_by_id=None,
          material_override=None, section_override=None, subdivisions=4, load_steps=40, reference_tolerance_m=None, _disp=None, _rotation_fixed=None, _tangent_diagnostic=False):
    """Static equilibrium of isotropic welded beam frames."""
    if not isinstance(g,StructureGraph) or g.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length_unit required")
    if (type(subdivisions) is not int or not 1<=subdivisions<=8 or
        type(load_steps) is not int or not 4<=load_steps<=120):
        raise ValueError("unsupported subdivisions or load steps")
    if not 1<=len(g.edges)<=_MAX_FRAME_EDGES or len(g.edges)*subdivisions>_MAX_NATIVE_SEGMENTS:
        raise ValueError("frame exceeds pilot size")
    if len(g.nodes)>2*len(g.edges):
        raise ValueError("isolated node or unsupported component")
    if reference_tolerance_m is not None and (not isinstance(reference_tolerance_m, Real) or isinstance(reference_tolerance_m, (bool,np.bool_)) or not np.isfinite(reference_tolerance_m) or reference_tolerance_m<=0):
        raise ValueError("reference_tolerance_m must be a positive finite SI distance")
    # Bound source sampling before constructing any spline or native system.
    # Reserve the minimum subdivision budget for every edge; later adaptive
    # refinement can consume only the remaining budget.
    section_overrides=_resolve_rectangular_sections(g, section_override)
    intervals={}
    for eid,edge in sorted(g.edges.items()):
        try: count=0 if edge.internal_points is None else len(edge.internal_points)
        except TypeError as exc:raise ValueError("invalid curve interior") from exc
        if count and reference_tolerance_m is None:
            raise ValueError("curved edge requires explicit reference_tolerance_m for cubic-spline interpretation")
        intervals[eid]=count+1
    minimum_segments=sum(intervals.values())*subdivisions
    if minimum_segments>_MAX_NATIVE_SEGMENTS:
        raise ValueError("frame exceeds pilot size before curved reference subdivision")
    extra_segments=_MAX_NATIVE_SEGMENTS-minimum_segments
    scale=LENGTH_FACTORS[length_unit]
    ctrl=prepare_nodal_controls(g,fixed_node_ids=fixed_node_ids,forces_by_id=forces_by_id,
                               moments_by_id=moments_by_id)
    ids=ctrl.node_ids; fix={ids[i] for i in ctrl.fixed_rows}
    pres={}
    if _disp is not None:
        dc=prepare_nodal_controls(g,forces_by_id=_disp)
        pres={int(k):np.asarray(dc.forces[ids.index(k)]) for k in _disp}
    if _rotation_fixed is None:_rotation_fixed=()
    else:
        rc=prepare_nodal_controls(g,fixed_node_ids=_rotation_fixed)
        _rotation_fixed=tuple(rc.node_ids[i] for i in rc.fixed_rows)
    if set(pres)&fix or not set(_rotation_fixed)<=set(pres):raise ValueError("conflicting displacement or rotation controls")
    if pres and ctrl.moments is not None and np.any(ctrl.moments):
        raise ValueError("mixed applied moments and imposed displacement are not supported")
    if any(np.any(ctrl.forces[ids.index(k)]) for k in pres):
        raise ValueError("applied force conflicts with imposed translation")
    f=dict(zip(ids,np.asarray(ctrl.forces,float)))
    mom=dict(zip(ids,np.asarray(ctrl.moments if ctrl.moments is not None else np.zeros((len(ids),3)))))
    adjacency={k:set() for k in ids}
    for edge in g.edges.values():
        a,b=edge.node_i,edge.node_j
        adjacency[a].add(b); adjacency[b].add(a)
    seen=set()
    components=[]
    for k in ids:
        if k in seen:continue
        stack=[k]; group={k}
        while stack:
            for z in adjacency[stack.pop()]-group:
                group.add(z);stack.append(z)
        if not group & fix or len(group)==1:raise ValueError("isolated node or unsupported component")
        seen.update(group)
        components.append(tuple(sorted(group)))
    overrides={}
    if isinstance(material_override,Material):
        overrides={k:material_override for k in g.edges}
    elif isinstance(material_override,Mapping):
        for k,v in material_override.items():
            if not isinstance(k,Integral) or isinstance(k,(bool,np.bool_)) or k not in g.edges or not isinstance(v,Material):
                raise ValueError("material overrides must be known stable edge IDs and Material values")
            overrides[int(k)]=v
    elif material_override is not None:
        raise ValueError("material_override must be Material or a mapping")
    def material(eid,edge):
        m=overrides.get(eid,edge.material)
        if not isinstance(m,Material) or m.is_anisotropic:raise ValueError("explicit isotropic material required on every edge")
        E,nu,rho,G=m.youngs_modulus,m.poissons_ratio,m.density,m.shear_modulus
        if not all(isinstance(x,Real) and not isinstance(x,(bool,np.bool_)) and np.isfinite(x) for x in (E,nu,rho,G)) or not (1e3<=E<=1e13 and -.95<nu<.499 and 1e-1<=rho<=1e6 and G>0):
            raise ValueError("unsupported material")
        if not np.isclose(G,E/(2*(1+nu)),rtol=1e-10,atol=0):raise ValueError("inconsistent isotropic modulus")
        return E,G,rho
    raw_locations={k:np.asarray(g.nodes[k].position,float) for k in ids}
    if not all(np.isfinite(x).all() for x in raw_locations.values()):raise ValueError("nonfinite node")
    raw_origin=raw_locations[ids[0]].copy()
    origin=raw_origin*scale
    locations={k:(x-raw_origin)*scale for k,x in raw_locations.items()}
    if not np.isfinite(origin).all() or not all(np.isfinite(x).all() for x in locations.values()):raise ValueError("unrepresentable local SI coordinates")
    # Work on represented coordinates relative to a shared origin before
    # interpolating; do not round intermediate curve stations into world coordinates.
    # Scale lengths and forces before creating the native system.
    # Use the median bending force scale EI/L² for this slender-frame pilot.
    members=[];curves={};geometry_metrics={};rectangular={}
    for eid,edge in sorted(g.edges.items()):
        p,q=[locations[i] for i in (edge.node_i,edge.node_j)]
        interior=np.asarray(edge.internal_points,float) if edge.internal_points is not None else np.empty((0,3))
        if intervals[eid]>1 and interior.shape!=(intervals[eid]-1,3):
            raise ValueError("invalid curve interior")
        if interior.size:
            if reference_tolerance_m is None:
                raise ValueError("curved edge requires explicit reference_tolerance_m for cubic-spline interpretation")
            if interior.ndim!=2 or interior.shape[1]!=3:raise ValueError("invalid curve interior")
            max_sub=min(16,subdivisions+extra_segments//intervals[eid])
            ref,chosen,_=select_reference_bounded(np.vstack((p,(interior-raw_origin)*scale,q)),subdivisions,reference_tolerance_m,max_sub=max_sub,section=section_overrides.get(eid))
            extra_segments-=(chosen-subdivisions)*intervals[eid]
            native_reference=ref["local_positions"]+p
            native_reference[0]=p; native_reference[-1]=q
            curves[eid]=(native_reference,ref["frames"],ref["angles"],ref["lengths"])
            geometry_metrics[eid]=(ref["interpolation_bound_m"],ref["max_relative_arclength_error"])
            L=float(np.sum(ref["lengths"]))
        else:
            L=float(np.linalg.norm(q-p))
            geometry_metrics[eid]=(0.,0.)
        radius=float(edge.radius)*scale
        E,G,density=material(eid,edge)
        if not 1e-10<=L<=1e3:
            raise ValueError("invalid reference edge length")
        if eid in section_overrides:
            section=section_overrides[eid]
            if not 2e-12<=min(section.width_m,section.depth_m)<=max(section.width_m,section.depth_m)<=L/5:
                raise ValueError("invalid slender rectangular section")
            props=_rectangular_properties(section)
            if eid in curves:
                R,angles,S=ref["frames"][0],ref["angles"][0],ref["section_chart"]
            else:
                R,angles,S=_rectangular_frame(q-p,section)
            rectangular[eid]=(_chart_properties(props,S),R,angles,S)
            members.append((L,E*min(props[1:3])/L**2))
        else:
            if not 1e-12<=radius<=L/10:
                raise ValueError("invalid slender circular section")
            members.append((L,E*np.pi*radius**4/(4*L**2)))
    if sum(len(curves[eid][3]) if eid in curves else subdivisions for eid in g.edges)>_MAX_NATIVE_SEGMENTS:
        raise ValueError("frame exceeds pilot size after curved reference subdivision")
    length_ref=float(np.median([v[0] for v in members]))
    force_ref=float(np.median([v[1] for v in members]))
    energy_ref=force_ref*length_ref
    if any(np.linalg.norm(v)/length_ref>0.15 for v in pres.values()):
        raise ValueError("imposed displacement outside bounded pilot")
    if not np.isfinite(force_ref) or force_ref<=0 or not np.isfinite(energy_ref) or energy_ref<=0:
        raise ValueError("unrepresentable bending force or energy scale")
    normalized_f={k:v/force_ref for k,v in f.items()}
    normalized_m={k:v/energy_ref for k,v in mom.items()}
    if not all(np.isfinite(v).all() and np.max(abs(v))<=1e4
               for v in (*normalized_f.values(),*normalized_m.values())):
        raise ValueError("load outside normalized force or moment scale")
    xyz={k:v/length_ref for k,v in locations.items()}
    if not all(np.isfinite(v).all() and np.linalg.norm(v)<=1e6 for v in xyz.values()):
        raise ValueError("geometry outside normalized scale")
    translation_floor_m=128*np.finfo(float).eps*max(length_ref,max(float(np.max(abs(v)))*scale for v in raw_locations.values()))
    # Coordinates are normalized for native assembly. A long component can
    # still lose fine edge geometry even after the common world origin is removed.
    for eid,(raw,_,_,_) in curves.items():
        local_floor=64*np.finfo(float).eps*max(length_ref,float(np.max(abs(raw))))
        estimate,arc_error=geometry_metrics[eid]
        if estimate+local_floor>reference_tolerance_m:
            raise ValueError("requested curved reference tolerance is unresolved at native coordinate scale")
        geometry_metrics[eid]=(estimate+local_floor,arc_error)
    subdiv=subdivisions
    sc=ex.SystemContainer(); m=sc.AddSystem(); U=ex.OutputVariableType
    reps={k:[] for k in ids}; records=[]; joints=[]; charts={}; native_chains={}; edge_sections={}
    for eid,edge in g.edges.items():
        a,b=edge.node_i,edge.node_j
        p,q=[xyz[i] for i in (a,b)]
        L=float(np.linalg.norm(q-p)); radius=float(edge.radius)*scale
        E,G,density=material(eid,edge)
        if eid in curves:
            raw,frames,angles_matrix,lengths=curves[eid]
            points=raw/length_ref; lengths=lengths/length_ref
            chain=[]
            for j,(x,R,angles) in enumerate(zip(points,frames,angles_matrix)):
                n=m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[x,angles]))
                charts[n]=angles.copy();chain.append(n)
                if j in (0,len(points)-1):
                    gid=a if j==0 else b
                    mark=m.AddMarker(MarkerNodeRigid(nodeNumber=n))
                    reps[gid].append((n,mark,R))
        else:
            if not np.isfinite(L) or L<=0:raise ValueError("invalid normalized edge")
            R,angles=rectangular[eid][1:3] if eid in rectangular else frame(q-p)
            local=[]
            for gid,x in ((a,p),(b,q)):
                n=m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[x,angles]))
                charts[n]=angles.copy()
                mark=m.AddMarker(MarkerNodeRigid(nodeNumber=n))
                reps[gid].append((n,mark,R)); local.append(n)
            inner=[m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[p+(q-p)*(j/subdiv),angles]))
                   for j in range(1,subdiv)]
            for n in inner: charts[n]=angles.copy()
            chain=[local[0],*inner,local[1]]
            lengths=np.full(subdiv,L/subdiv)
        native_chains[eid]=chain
        sec,diag=(_native_section(E,G,density,rectangular[eid][0],5/6,length_ref,force_ref)
                  if eid in rectangular else _native_circular_section(E,G,density,radius,length_ref,force_ref))
        edge_sections[eid]=[]
        for k,j,ell in zip(chain[:-1],chain[1:],lengths):
            o=m.AddObject(ObjectBeamGeometricallyExact(nodeNumbers=[k,j],length=float(ell),sectionData=sec))
            records.append(o)
            edge_sections[eid].append((o,float(ell),diag.copy()))
    from exudyn.itemInterface import NodePointGround, MarkerNodeCoordinate, ObjectConnectorCoordinate
    disp_support={}; rot_support={}
    support={}
    for gid in sorted(fix):
        ground=m.AddObject(ObjectGround(referencePosition=xyz[gid]))
        n0,_,R0=reps[gid][0]
        ground_marker=m.AddMarker(MarkerBodyRigid(bodyNumber=ground))
        anchor=m.AddMarker(MarkerNodeRigid(nodeNumber=n0,localHT=ex.HT(rotation=R0.T,translation=[0,0,0])))
        support[gid]=m.AddObject(ObjectJointGeneric(markerNumbers=[ground_marker,anchor]))
    for gid,v in pres.items():
        n0,_,R0=reps[gid][0]
        ground=m.AddNode(NodePointGround())
        ground_marker=m.AddMarker(MarkerNodeCoordinate(nodeNumber=ground,coordinate=0))
        sliders=[]
        for c,delta in enumerate(np.asarray(v)/length_ref):
            marker=m.AddMarker(MarkerNodeCoordinate(nodeNumber=n0,coordinate=c))
            def off(m,t,item,value,delta=float(delta)):return t*delta
            def vel(m,t,item,value,delta=float(delta)):return delta
            sliders.append(m.AddObject(ObjectConnectorCoordinate(markerNumbers=[ground_marker,marker],offset=float(delta),offsetUserFunction=off,offsetUserFunction_t=vel)))
        disp_support[gid]=sliders
        if gid in _rotation_fixed:
            gnd=m.AddObject(ObjectGround(referencePosition=xyz[gid]))
            ma=m.AddMarker(MarkerBodyRigid(bodyNumber=gnd))
            mb=m.AddMarker(MarkerNodeRigid(nodeNumber=n0,localHT=ex.HT(rotation=R0.T,translation=[0,0,0])))
            rot_support[gid]=m.AddObject(ObjectJointGeneric(markerNumbers=[ma,mb],constrainedAxes=[0,0,0,1,1,1]))
    for gid,group in reps.items():
        n0,a,R0=group[0]
        for n,b,R in group[1:]:
            ma=m.AddMarker(MarkerNodeRigid(nodeNumber=n0,localHT=ex.HT(rotation=R0.T,translation=[0,0,0])))
            mb=m.AddMarker(MarkerNodeRigid(nodeNumber=n,localHT=ex.HT(rotation=R.T,translation=[0,0,0])))
            joints.append(m.AddObject(ObjectJointGeneric(markerNumbers=[ma,mb])))
        if np.any(f[gid]):
            m.AddLoad(LoadForceVector(markerNumber=a,loadVector=normalized_f[gid].tolist(),bodyFixed=False))
        if np.any(mom[gid]):
            m.AddLoad(LoadTorqueVector(markerNumber=a,loadVector=normalized_m[gid].tolist(),bodyFixed=False))
    path=[]; force_path=[]; chart_log=[]; previous_relative_quaternions=None
    force_nodes=[(reps[k][0][0],v) for k,v in f.items() if np.any(v)]
    # Principal SE(3) logarithm of each element must stay on a resolved branch.
    # Track canonical relative rotations at accepted steps, not just individual Euler charts.
    chart_rows={n:i for i,n in enumerate(charts)}
    pair_rows=np.array([(chart_rows[a],chart_rows[b]) for chain in native_chains.values()
                        for a,b in zip(chain[:-1],chain[1:])],dtype=int)
    def relative_quaternions(matrices):
        relative=np.swapaxes(matrices[pair_rows[:,0]],1,2)@matrices[pair_rows[:,1]]
        rotations=Rotation.from_matrix(relative).as_quat()
        if np.any(np.abs(rotations[:,3])<np.sin(5e-7)):
            raise ValueError("element rotation is near the SE(3) logarithm ambiguity")
        return rotations*np.where(rotations[:,3:]<0.,-1.,1.)

    def observe(m,t):
        nonlocal previous_relative_quaternions
        angles=np.array([v[1]+m.GetNodeOutput(n,U.Coordinates)[4] for n,v in charts.items()])
        matrices=np.array([m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3) for n in charts])
        if not np.allclose(abs(np.sin(angles)),abs(matrices[:,0,2]),atol=5e-12,rtol=0):raise ValueError("rotation convention mismatch")
        margin=np.sqrt(np.maximum(0.,1.-abs(np.sin(angles))))
        if np.any(margin<.1):raise ValueError("accepted static step too close to Euler singularity")
        rotations=relative_quaternions(matrices)
        if previous_relative_quaternions is not None and np.any(np.sum(previous_relative_quaternions*rotations,axis=1)<=0):
            raise ValueError("accepted element rotation crosses its principal logarithm branch or jumps too far")
        previous_relative_quaternions=rotations
        cells=np.floor((angles+np.pi/2)/np.pi)
        if chart_log and np.any(cells!=chart_log[-1][1]):raise ValueError("Euler singular interval crossed")
        chart_log.append((float(t),cells,float(margin.min())))
        drive=0.
        for gid,joints in disp_support.items():
            n0,_,R0=reps[gid][0]
            if gid in rot_support and not np.allclose(m.GetNodeOutput(n0,U.RotationMatrix).reshape(3,3),R0,atol=1e-8,rtol=0):raise ValueError("fixed imposed rotation not met")
            if not np.allclose(m.GetNodeOutput(n0,U.Coordinates)[:3]*length_ref,t*np.asarray(pres[gid]),atol=1e-9*length_ref,rtol=0):raise ValueError("imposed displacement not met")
            r=-force_ref*np.array([float(np.asarray(m.GetObjectOutput(j,U.Force)).ravel()[0]) for j in joints])
            drive+=r@np.asarray(pres[gid])
        if disp_support:
            if not np.isfinite(drive):raise ValueError("nonfinite imposed-displacement reaction work")
            path.append((float(t),drive))
        if force_nodes:
            projection=sum(float(load @ (m.GetNodeOutput(n,U.Coordinates)[:3]*length_ref))
                           for n,load in force_nodes)
            if not np.isfinite(projection):raise ValueError("nonfinite applied-force work")
            force_path.append((float(t),projection))
        return True
    m.SetPostStepUserFunction(observe)
    m.Assemble()
    previous_relative_quaternions=relative_quaternions(np.array([m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3) for n in charts]))
    for group in reps.values():
        for n,_,R in group:
            if not np.allclose(m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3),R,atol=1e-13,rtol=0):raise ValueError("reference rotation mismatch")
    def energy():
        return sum(float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0]) for o in records)
    # Native arc length is not necessarily the spline arclength parameter.
    initial_arc_lengths={eid:current_segment_lengths(m,chain,U,length_ref)[1] for eid,chain in native_chains.items()}
    en0=energy()
    if not np.isfinite(en0) or abs(en0)>1e-12:raise ValueError("nonzero native reference energy")
    s=ex.SimulationSettings();s.solution.file.write=False;s.staticSolver.numberOfLoadSteps=load_steps
    s.staticSolver.verboseMode=0
    s.linearSolver.solverType=ex.LinearSolverType.EigenSparse
    # Include the geometric derivative of welded-junction reactions in Newton.
    # The native default omits it; isolated members need no junction correction.
    if joints or rot_support:
        s.staticSolver.newton.numericalDifferentiation.constraintReactionDerivative=True
    s.staticSolver.newton.relativeTolerance=1e-10;s.staticSolver.newton.absoluteTolerance=1e-13
    if not ex.SolveStatic(m,s):raise ValueError("native static solve did not converge")
    times=np.asarray([v[0] for v in chart_log])
    if not (len(times)>=load_steps+1 and times[0]==0 and np.isclose(times[-1],1) and np.all(np.diff(times)>0)):
        raise ValueError("incomplete accepted static path")
    pos={}; displacement={}; max_joint=0.; max_rotation=0.
    for gid,group in reps.items():
        n,_,R=group[0]; pos[gid]=m.GetNodeOutput(n,U.Position)
        displacement[gid]=m.GetNodeOutput(n,U.Coordinates)[:3]
        Q=m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3)@R.T
        for z,_,Rj in group:
            max_joint=max(max_joint,float(np.linalg.norm(m.GetNodeOutput(z,U.Position)-pos[gid])))
            max_rotation=max(max_rotation,float(np.linalg.norm(m.GetNodeOutput(z,U.RotationMatrix).reshape(3,3)@Rj.T-Q)))
    if max_joint>1e-9 or max_rotation>1e-8:raise ValueError("weld constraints not satisfied")
    reactions=np.zeros((len(ids),6))
    for k,j in support.items():
        reactions[ids.index(k)]=-np.r_[m.GetObjectOutput(j,U.ForceLocal)*force_ref,m.GetObjectOutput(j,U.TorqueLocal)*force_ref*length_ref]
    for k,j in disp_support.items():
        reactions[ids.index(k),:3]=-force_ref*np.array([float(np.asarray(m.GetObjectOutput(v,U.Force)).ravel()[0]) for v in j])
    for k,j in rot_support.items():
        reactions[ids.index(k),3:]=-m.GetObjectOutput(j,U.TorqueLocal)*force_ref*length_ref
    u=np.array([displacement[k]*length_ref for k in ids])
    center=pos[ids[0]]
    x=np.array([(pos[k]-center)*length_ref for k in ids])
    forces=np.array([f[k] for k in ids]); moments=np.array([mom[k] for k in ids])
    rforce=forces+reactions[:,:3]
    F_error=M_error=0.
    row_by_id={k:i for i,k in enumerate(ids)}
    for group in components:
        ii=[row_by_id[k] for k in group]
        f_res=float(np.linalg.norm(rforce[ii].sum(0)))
        gx=x[ii]-x[ii[0]]
        m_res=float(np.linalg.norm((np.cross(gx,rforce[ii])+moments[ii]+reactions[ii,3:]).sum(0)))
        fs=float(np.sum(np.linalg.norm(forces[ii],axis=1)))
        ms=float(np.sum(np.linalg.norm(moments[ii],axis=1)))+float(np.max(np.linalg.norm(gx,axis=1)))*fs
        if set(group)&set(pres):
            # Displacement-driven components have no applied-load scale.
            # Use the magnitudes of their actual balancing forces and moments,
            # rather than the element stiffness floor alone. The relative
            # tolerances and the force-driven path are unchanged.
            fs=max(fs,float(np.sum(np.linalg.norm(rforce[ii],axis=1))))
            ms=max(ms,float(np.sum(np.linalg.norm(np.cross(gx,rforce[ii]),axis=1)))
                      +float(np.sum(np.linalg.norm(moments[ii]+reactions[ii,3:],axis=1))))
        if (not np.isfinite([f_res,m_res,fs,ms]).all() or f_res>max(1e-12*force_ref,1e-6*fs)
                or m_res>max(1e-12*force_ref*length_ref,1e-6*ms)):
            raise ValueError("component physical equilibrium not verified")
        F_error=max(F_error,f_res); M_error=max(M_error,m_res)
    physical_energy=energy()*force_ref*length_ref
    if not np.isfinite(physical_energy) or physical_energy<0 or not np.isfinite(u).all() or not np.isfinite(reactions).all():
        raise ValueError("nonfinite or invalid native result")
    # Exudyn's elastic SE(3) section strain is relative to the reference
    # configuration. The section stiffness is diagonal and static, so the
    # six conjugate force/strain products partition its stored energy.
    # Check both section outputs and the native per-element energy.
    edge_energy={};edge_fields={}
    for eid,sections in edge_sections.items():
        by_component=np.zeros(6);field_rows=[]
        for o,ell,di in sections:
            strain=np.asarray(m.GetObjectOutputBody(o,U.StrainLocal,[0,0,0]),float)
            curvature=np.asarray(m.GetObjectOutputBody(o,U.CurvatureLocal,[0,0,0]),float)
            resultants=np.r_[m.GetObjectOutputBody(o,U.ForceLocal,[0,0,0]),
                              m.GetObjectOutputBody(o,U.TorqueLocal,[0,0,0])]
            q=np.r_[strain[[0,5,4]],curvature]
            modes=.5*ell*di*q*q
            dual=.5*ell*resultants*resultants/di
            native=float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0])
            total=float(np.sum(modes))
            dual_total=float(np.sum(dual))
            discrepancy=float(np.sum(np.abs(modes-dual)))
            energy_scale=max(total,abs(native),dual_total)
            if (not np.isfinite(np.r_[modes,dual,native,total,dual_total,discrepancy]).all()
                    or native<0 or abs(total-native)>5e-9*energy_scale
                    or discrepancy>5e-9*energy_scale):
                raise ValueError("unresolved native section strain energy")
            by_component+=modes
            # Convert all section quantities to SI once. Their order matches
            # the edge's native geometry chain, in stored edge orientation.
            physical=np.r_[ell*length_ref,q[:3],q[3:]/length_ref,
                           resultants[:3]*force_ref,resultants[3:]*energy_ref]
            if not np.isfinite(physical).all() or physical[0]<=0:
                raise ValueError("unresolved SI section fields")
            field_rows.append(physical)
        fields=np.asarray(field_rows)
        # Restore the requested physical local principal coordinate system.
        S = rectangular[eid][3] if eid in rectangular else np.eye(3)
        edge_fields[eid]=(fields[:,0],*(fields[:,c:c+3]@S.T for c in (1,4,7,10)))
        axial,shear_y,shear_z,torsion,bending_y,bending_z=by_component*energy_ref
        edge_energy[eid]=np.array((axial,shear_y+shear_z,torsion,bending_y+bending_z))
    recovered=sum(float(np.sum(v)) for v in edge_energy.values())
    if not np.isfinite(recovered) or abs(recovered-physical_energy)>5e-9*max(recovered,physical_energy):
        raise ValueError("unresolved frame energy partition")
    edge_geometry={}
    for eid,chain in native_chains.items():
        _,current_lengths=current_segment_lengths(m,chain,U,length_ref)
        positions=np.asarray([m.GetNodeOutput(n,U.Position)*length_ref for n in chain])
        if not np.isfinite(positions).all():raise ValueError("nonfinite native centerline")
        edge_geometry[eid]=(positions,initial_arc_lengths[eid],current_lengths,*geometry_metrics[eid])
    work=float(sum(.5*(a[1]+b[1])*(b[0]-a[0]) for a,b in zip(path[:-1],path[1:]))) if disp_support else None
    if work is not None and not np.isfinite(work):raise ValueError("nonfinite imposed-displacement work")
    force_work=float(sum(.5*(a[0]+b[0])*(b[1]-a[1]) for a,b in zip(force_path[:-1],force_path[1:]))) if force_nodes else None
    if force_work is not None and not np.isfinite(force_work):raise ValueError("nonfinite applied-force work")
    diagnostic=None
    if _tangent_diagnostic:
        from ._ge_compatible_tangent import diagnose
        diagnostic=diagnose(m,U,charts,reps,native_chains,edge_sections,fix,pres,_rotation_fixed,length_ref,normalized_m)
    return dict(tangent_diagnostic=diagnostic,imposed_work_J=work,applied_force_work_J=force_work,edge_geometry=edge_geometry,edge_strain_energy=edge_energy,edge_section_fields=edge_fields,geometry_origin_m=origin,node_ids=ids,displacements_m=u,reactions=reactions,strain_energy_J=physical_energy,
                joint_gap_m=max_joint*length_ref,joint_rotation_error=max_rotation,
                stability_checked=False,translation_resolution_m=translation_floor_m,
                translation_above_roundoff_floor=bool(np.linalg.norm(u)>10*translation_floor_m),
                length_scale_m=length_ref,force_scale_N=force_ref,
                force_residual_N=F_error,moment_residual_Nm=M_error,
                accepted_chart_margin=min(x[-1] for x in chart_log))
