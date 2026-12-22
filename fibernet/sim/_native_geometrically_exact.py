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

def frame(v):
    x=v/np.linalg.norm(v)
    choices=[]
    for e in np.eye(3)[[1,2,0]]:
        y=e-x*(e@x)
        if np.linalg.norm(y)<1e-8:continue
        y/=np.linalg.norm(y)
        R=np.column_stack([x,y,np.cross(x,y)])
        choices.append((abs(R[0,2]),R))
    worst,R=min(choices,key=lambda y:y[0])
    angles=Rotation.from_matrix(R).as_euler('XYZ')
    if abs(angles[1])>1.3: raise ValueError("near parameterization singularity")
    return R,angles

def solve(g, *, length_unit, fixed_node_ids, forces_by_id=None, moments_by_id=None,
          material_override=None, subdivisions=4, load_steps=40):
    """Internal staged API candidate: static isotropic straight welded frames."""
    if not isinstance(g,StructureGraph) or g.dimension != 3:
        raise ValueError("expected a three-dimensional StructureGraph")
    if not isinstance(length_unit,str) or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit length_unit required")
    if (type(subdivisions) is not int or not 1<=subdivisions<=8 or
        type(load_steps) is not int or not 4<=load_steps<=120):
        raise ValueError("unsupported subdivisions or load steps")
    if not 1<=len(g.edges)<=64 or len(g.edges)*subdivisions>256:
        raise ValueError("frame exceeds pilot size")
    scale=LENGTH_FACTORS[length_unit]
    ctrl=prepare_nodal_controls(g,fixed_node_ids=fixed_node_ids,forces_by_id=forces_by_id,
                               moments_by_id=moments_by_id)
    ids=ctrl.node_ids; fix={ids[i] for i in ctrl.fixed_rows}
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
    locations={k:np.asarray(g.nodes[k].position,float)*scale for k in ids}
    if not all(np.isfinite(x).all() for x in locations.values()):raise ValueError("nonfinite node")
    # Scale lengths and forces before creating the native system.
    # Use the median bending force scale EI/L² for this slender-frame pilot.
    members=[]
    for eid,edge in g.edges.items():
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError("explicitly subdivide curved edges before native frame assembly")
        p,q=[locations[i] for i in (edge.node_i,edge.node_j)]
        L=float(np.linalg.norm(q-p)); radius=float(edge.radius)*scale
        E,G,density=material(eid,edge)
        if not 1e-10<=L<=1e3 or not 1e-12<=radius<=L/10:
            raise ValueError("invalid slender circular section")
        members.append((L,E*np.pi*radius**4/(4*L**2)))
    length_ref=float(np.median([v[0] for v in members]))
    force_ref=float(np.median([v[1] for v in members]))
    energy_ref=force_ref*length_ref
    if not np.isfinite(force_ref) or force_ref<=0 or not np.isfinite(energy_ref) or energy_ref<=0:
        raise ValueError("unrepresentable bending force or energy scale")
    normalized_f={k:v/force_ref for k,v in f.items()}
    normalized_m={k:v/energy_ref for k,v in mom.items()}
    if not all(np.isfinite(v).all() and np.max(abs(v))<=1e4
               for v in (*normalized_f.values(),*normalized_m.values())):
        raise ValueError("load outside normalized force or moment scale")
    origin=locations[ids[0]].copy()
    xyz={k:(v-origin)/length_ref for k,v in locations.items()}
    if not all(np.isfinite(v).all() and np.linalg.norm(v)<=1e6 for v in xyz.values()):
        raise ValueError("geometry outside normalized scale")
    translation_floor_m=128*np.finfo(float).eps*max(length_ref,max(float(np.max(abs(v))) for v in locations.values()))
    subdiv=subdivisions
    sc=ex.SystemContainer(); m=sc.AddSystem(); U=ex.OutputVariableType
    reps={k:[] for k in ids}; records=[]; joints=[]; charts={}
    for eid,edge in g.edges.items():
        if edge.internal_points is not None and np.size(edge.internal_points):
            raise ValueError("explicitly subdivide curved edges before native frame assembly")
        a,b=edge.node_i,edge.node_j
        p,q=[xyz[i] for i in (a,b)]
        L=float(np.linalg.norm(q-p)); radius=float(edge.radius)*scale
        E,G,density=material(eid,edge)
        if not np.isfinite(L) or L<=0:raise ValueError("invalid normalized edge")
        R,angles=frame(q-p); local=[]
        for gid,x in ((a,p),(b,q)):
            n=m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[x,angles]))
            charts[n]=angles.copy()
            mark=m.AddMarker(MarkerNodeRigid(nodeNumber=n))
            reps[gid].append((n,mark,R)); local.append(n)
        A=np.pi*radius**2; I=np.pi*radius**4/4
        sec=ex.BeamSection()
        # Static only. The dimensionless inertia corresponds to a consistent
        # positive mass scaling; it has no role in the static residual.
        sec.massPerLength=density*A*length_ref
        sec.inertia=np.diag([2*density*I/length_ref,density*I/length_ref,density*I/length_ref])
        sec.stiffnessMatrix=np.diag([E*A/force_ref,.9*G*A/force_ref,.9*G*A/force_ref,
             2*G*I/(force_ref*length_ref**2),E*I/(force_ref*length_ref**2),E*I/(force_ref*length_ref**2)])
        diag=np.diag(sec.stiffnessMatrix)
        if not (np.isfinite(diag).all() and np.all((diag>=1e-12)&(diag<=1e12))):
            raise ValueError("normalized stiffness outside supported range")
        if not np.isfinite(sec.massPerLength) or sec.massPerLength<=0 or not (np.isfinite(sec.inertia).all() and np.all(np.diag(sec.inertia)>0)):
            raise ValueError("invalid normalized inertia")
        inner=[m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[p+(q-p)*(j/subdiv),angles]))
               for j in range(1,subdiv)]
        for n in inner: charts[n]=angles.copy()
        chain=[local[0],*inner,local[1]]
        for k,j in zip(chain[:-1],chain[1:]):
            o=m.AddObject(ObjectBeamGeometricallyExact(nodeNumbers=[k,j],length=L/subdiv,sectionData=sec))
            records.append(o)
    support={}
    for gid in sorted(fix):
        ground=m.AddObject(ObjectGround(referencePosition=xyz[gid]))
        n0,_,R0=reps[gid][0]
        ground_marker=m.AddMarker(MarkerBodyRigid(bodyNumber=ground))
        anchor=m.AddMarker(MarkerNodeRigid(nodeNumber=n0,localHT=ex.HT(rotation=R0.T,translation=[0,0,0])))
        support[gid]=m.AddObject(ObjectJointGeneric(markerNumbers=[ground_marker,anchor]))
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
    chart_log=[]
    def observe(m,t):
        angles=np.array([v[1]+m.GetNodeOutput(n,U.Coordinates)[4] for n,v in charts.items()])
        matrices=np.array([m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3) for n in charts])
        if not np.allclose(abs(np.sin(angles)),abs(matrices[:,0,2]),atol=5e-12,rtol=0):raise ValueError("rotation convention mismatch")
        margin=np.sqrt(np.maximum(0.,1.-abs(np.sin(angles))))
        if np.any(margin<.1):raise ValueError("accepted static step too close to Euler singularity")
        cells=np.floor((angles+np.pi/2)/np.pi)
        if chart_log and np.any(cells!=chart_log[-1][1]):raise ValueError("Euler singular interval crossed")
        chart_log.append((float(t),cells,float(margin.min())))
        return True
    m.SetPostStepUserFunction(observe)
    m.Assemble()
    for group in reps.values():
        for n,_,R in group:
            if not np.allclose(m.GetNodeOutput(n,U.RotationMatrix).reshape(3,3),R,atol=1e-13,rtol=0):raise ValueError("reference rotation mismatch")
    def energy():
        return sum(float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0]) for o in records)
    en0=energy()
    if not np.isfinite(en0) or abs(en0)>1e-12:raise ValueError("nonzero native reference energy")
    s=ex.SimulationSettings();s.solution.file.write=False;s.staticSolver.numberOfLoadSteps=load_steps
    s.staticSolver.verboseMode=0
    s.staticSolver.newton.relativeTolerance=1e-10;s.staticSolver.newton.absoluteTolerance=1e-13
    if not ex.SolveStatic(m,s):raise ValueError("native static solve did not converge")
    if len(chart_log)!=load_steps+1 or not np.isclose(chart_log[-1][0],1.):raise ValueError("incomplete accepted static path")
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
        if (not np.isfinite([f_res,m_res,fs,ms]).all() or f_res>max(1e-12*force_ref,1e-6*fs)
                or m_res>max(1e-12*force_ref*length_ref,1e-6*ms)):
            raise ValueError("component physical equilibrium not verified")
        F_error=max(F_error,f_res); M_error=max(M_error,m_res)
    physical_energy=energy()*force_ref*length_ref
    if not np.isfinite(physical_energy) or physical_energy<0 or not np.isfinite(u).all() or not np.isfinite(reactions).all():
        raise ValueError("nonfinite or invalid native result")
    return dict(node_ids=ids,displacements_m=u,reactions=reactions,strain_energy_J=physical_energy,
                joint_gap_m=max_joint*length_ref,joint_rotation_error=max_rotation,
                stability_checked=False,translation_resolution_m=translation_floor_m,
                translation_above_roundoff_floor=bool(np.linalg.norm(u)>10*translation_floor_m),
                length_scale_m=length_ref,force_scale_N=force_ref,
                force_residual_N=F_error,moment_residual_Nm=M_error,
                accepted_chart_margin=min(x[-1] for x in chart_log))
