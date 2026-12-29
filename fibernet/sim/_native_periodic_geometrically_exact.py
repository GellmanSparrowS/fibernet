# SPDX-License-Identifier: MIT
"""Native periodic static equilibrium for bounded straight welded frames.
Share the exact SI cell/member preparation and native circular section
with existing owners; no independent public solver or optional dependency.
"""
import numpy as np
import exudyn as ex
from exudyn.itemInterface import (NodeRigidBodyRxyz,ObjectBeamGeometricallyExact,MarkerNodeRigid,ObjectJointGeneric,NodePointGround,MarkerNodeCoordinate,ObjectConnectorCoordinate)
from scipy.spatial.transform import Rotation
from ._native_geometrically_exact import (frame,_native_circular_section,_native_section,
    _rectangular_frame,_chart_properties,_MAX_FRAME_EDGES,_MAX_NATIVE_SEGMENTS)
from fibernet.sim._geometric_reference import current_segment_lengths
from fibernet.sim._ge_compatible_tangent import _xi
from ._ge_periodic_tangent import condensed_tangent
from ._ge_periodic_input import prepare,VOIGT
from ._ge_periodic_reference import _edge_energy_components


def solve(graph,cell,image_shift,*,length_unit,macro_strain,material_override=None,section_override=None,subdivisions=4,load_steps=24,tangent_diagnostic=False):
    prepared=prepare(
        graph,cell,image_shift,length_unit=length_unit,macro_strain=macro_strain,
        material_override=material_override,section_override=section_override,
        subdivisions=subdivisions,load_steps=load_steps)
    if not np.any(prepared.strain):
        from ._ge_periodic_reference import reference_result
        return reference_result(prepared,tangent_diagnostic)
    sub,steps=prepared.subdivisions,prepared.load_steps
    eps,M,C,volume=prepared.strain,prepared.macro_gradient,prepared.cell,prepared.volume
    rectangles,ids,xyz,root=prepared.rectangles,prepared.node_ids,prepared.exact_coordinates,prepared.root_id
    edge_ids,e,sh,p=prepared.edge_ids,prepared.edge_rows,prepared.shifts,prepared.positions
    exact,L,represented=prepared.exact_deltas,prepared.lengths,prepared.represented_deltas
    r,materials,props=prepared.radii,prepared.materials,prepared.properties
    if rectangles:
        moments=np.array([min(section["Iy"],section["Iz"]) for section in props])
        force_ref=float(np.median(materials[:,0]*moments/L**2))
    else:
        # Preserve the all-circular normalization exactly.
        force_ref=float(np.median(materials[:,0]*np.pi*r**4/(4*L**2)))
    length_ref=float(np.median(L));energy_ref=force_ref*length_ref
    if not np.isfinite(force_ref) or force_ref<=0 or not np.isfinite(energy_ref) or energy_ref<=0 or np.max(abs(p))/length_ref>1e6 or np.max(abs(sh@C.T))/length_ref>1e6:raise ValueError("bounded normalized geometry")
    sc=ex.SystemContainer();m=sc.AddSystem();U=ex.OutputVariableType
    reps={i:[] for i in range(len(p))};charts={};records=[];chains=[];owner={};refp={};refR={};groups=len(p)
    for k,(i,j) in enumerate(e):
        E,G,density=materials[k]
        x=p[i]/length_ref;y=(p[j]+C@sh[k])/length_ref;delta=y-x;ell=float(np.linalg.norm(delta))/sub
        section=rectangles.get(edge_ids[k])
        if section is not None:
            R,angles,S=_rectangular_frame(delta,section)
        else:
            R,angles=frame(delta)
        chain=[]
        for s in range(sub+1):
            z=x+s*delta/sub;v=m.AddNode(NodeRigidBodyRxyz(referenceCoordinates=np.r_[z,angles]));charts[v]=angles;refp[v]=z;refR[v]=R;chain.append(v)
            if s==0: gid=int(i);img=np.zeros(3)
            elif s==sub: gid=int(j);img=sh[k]
            else:gid=groups;groups+=1;img=None
            owner[int(v)]=gid
            if img is not None:reps[gid].append((v,R,img.copy()))
        chains.append(chain)
        sec,diag=(_native_section(E,G,density,_chart_properties(tuple(props[k][name] for name in ("A","Iy","Iz","J")),S),5/6,length_ref,force_ref)
                  if section is not None else _native_circular_section(E,G,density,r[k],length_ref,force_ref))
        for a,b in zip(chain[:-1],chain[1:]):
            o=m.AddObject(ObjectBeamGeometricallyExact(nodeNumbers=[a,b],length=ell,sectionData=sec));records.append((o,a,b,ell,diag))
    drive=[];macro_drives=[];joints=[]
    for gid,group in reps.items():
        a,Ra,img0=group[0]
        for b,Rb,img in group[1:]:
            offset=(M@((C@(img-img0))))/length_ref
            for c,d in enumerate(offset):
                ma=m.AddMarker(MarkerNodeCoordinate(nodeNumber=a,coordinate=c));mb=m.AddMarker(MarkerNodeCoordinate(nodeNumber=b,coordinate=c))
                def off(m,t,item,value,d=float(d)):return t*d
                def vel(m,t,item,value,d=float(d)):return d
                j=m.AddObject(ObjectConnectorCoordinate(markerNumbers=[ma,mb],offset=float(d),offsetUserFunction=off,offsetUserFunction_t=vel))
                drive.append((j,float(d)));macro_drives.append((j,np.einsum("aij,j->ai",VOIGT,(C@(img-img0))/length_ref)[:,c]))
            ma=m.AddMarker(MarkerNodeRigid(nodeNumber=a,localHT=ex.HT(rotation=Ra.T,translation=[0,0,0])))
            mb=m.AddMarker(MarkerNodeRigid(nodeNumber=b,localHT=ex.HT(rotation=Rb.T,translation=[0,0,0])))
            joints.append(m.AddObject(ObjectJointGeneric(markerNumbers=[ma,mb],constrainedAxes=[0,0,0,1,1,1])))
    anchor,Ra,img0=reps[0][0]
    ground=m.AddNode(NodePointGround());ma=m.AddMarker(MarkerNodeCoordinate(nodeNumber=ground,coordinate=0))
    # Anchor periodic fluctuation, not physical image shift.
    off0=M@((C@img0))/length_ref
    for c,d in enumerate(off0):
        mb=m.AddMarker(MarkerNodeCoordinate(nodeNumber=anchor,coordinate=c))
        def off(m,t,item,value,d=float(d)):return t*d
        def vel(m,t,item,value,d=float(d)):return d
        j=m.AddObject(ObjectConnectorCoordinate(markerNumbers=[ma,mb],offset=float(d),offsetUserFunction=off,offsetUserFunction_t=vel));drive.append((j,float(d)));macro_drives.append((j,np.einsum("aij,j->ai",VOIGT,(C@img0)/length_ref)[:,c]))
    path=[];previous_quat=None;previous_chart_cell=None;max_periodic_gap=0.;max_periodic_rotation=0.;min_chart_margin=1.;anchor_joints=[j for j,_ in drive[-3:]]
    pairs=np.array([[int(a),int(b)] for _,a,b,_,_ in records])
    def observe(m,t):
        nonlocal previous_quat,previous_chart_cell,max_periodic_gap,max_periodic_rotation,min_chart_margin
        ap=m.GetNodeOutput(anchor,U.Coordinates)[:3]
        if not np.all(np.isfinite(ap)) or np.linalg.norm(ap-t*off0)>1e-8:raise ValueError("translational gauge displacement residual")
        if previous_chart_cell is None and abs(t)>1e-12:raise ValueError("missing reference checkpoint")
        for gid,group in reps.items():
            a,Ra,img0=group[0];pa=m.GetNodeOutput(a,U.Coordinates)[:3];Qa=m.GetNodeOutput(a,U.RotationMatrix).reshape(3,3)@Ra.T
            for b,Rb,img in group[1:]:
                pb=m.GetNodeOutput(b,U.Coordinates)[:3]
                gap=float(np.linalg.norm(pb-pa-t*M@(C@(img-img0))/length_ref))
                rot_error=float(np.linalg.norm(m.GetNodeOutput(b,U.RotationMatrix).reshape(3,3)@Rb.T-Qa))
                if not np.isfinite([gap,rot_error]).all() or gap>1e-8 or rot_error>1e-8:raise ValueError("periodic constraint residual")
                max_periodic_gap=max(max_periodic_gap,gap*length_ref)
                max_periodic_rotation=max(max_periodic_rotation,rot_error)
        angles=np.array([q[1]+m.GetNodeOutput(v,U.Coordinates)[4] for v,q in charts.items()])
        matrices=np.array([m.GetNodeOutput(v,U.RotationMatrix).reshape(3,3) for v in charts])
        if not np.all(np.isfinite(matrices)) or not np.all(np.isfinite(angles)) or not np.allclose(abs(np.sin(angles)),abs(matrices[:,0,2]),atol=5e-12,rtol=0):raise ValueError("rotation convention or finite chart")
        margin=float(np.min(np.sqrt(np.maximum(0.,1.-abs(np.sin(angles))))))
        if margin<.1:raise ValueError("Euler chart margin")
        min_chart_margin=min(min_chart_margin,margin)
        cells=np.floor((angles+np.pi/2)/np.pi)
        if previous_chart_cell is not None and np.any(cells!=previous_chart_cell):raise ValueError("Euler interval changed")
        quat=Rotation.from_matrix(np.swapaxes(matrices[pairs[:,0]],1,2)@matrices[pairs[:,1]]).as_quat()
        if np.any(abs(quat[:,3])<np.sin(5e-7)):raise ValueError("principal-log ambiguity")
        quat=quat*np.where(quat[:,3:]<0.,-1.,1.)
        if previous_quat is not None and np.any(np.sum(previous_quat*quat,axis=1)<=0):raise ValueError("principal-log interval changed")
        previous_quat=quat;previous_chart_cell=cells
        # Constraint multipliers with existing owner sign convention.
        slope=-sum(float(np.asarray(m.GetObjectOutput(j,U.Force)).ravel()[0])*d for j,d in drive)
        if not np.isfinite(slope):raise ValueError("nonfinite reaction work")
        path.append((float(t),slope));return True
    m.SetPostStepUserFunction(observe);m.Assemble()
    for v,ref in refR.items():
        actual=m.GetNodeOutput(v,U.RotationMatrix).reshape(3,3)
        if not np.allclose(actual,ref,atol=1e-13,rtol=0):raise ValueError("native reference rotation mismatch")
    initial_energy=sum(float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0]) for o,*_ in records)
    if not np.isfinite(initial_energy) or abs(initial_energy)>1e-12:raise ValueError("nonzero native reference energy")
    initial_arcs=[current_segment_lengths(m,chain,U,length_ref)[1] for chain in chains]
    settings=ex.SimulationSettings();settings.solution.file.write=False;settings.staticSolver.numberOfLoadSteps=steps;settings.staticSolver.verboseMode=0
    settings.linearSolver.solverType=ex.LinearSolverType.EigenSparse
    settings.staticSolver.newton.numericalDifferentiation.constraintReactionDerivative=True
    settings.staticSolver.newton.relativeTolerance=1e-10;settings.staticSolver.newton.absoluteTolerance=1e-13
    if not ex.SolveStatic(m,settings):raise ValueError('native periodic static solve not converged')
    if not (len(path)>=steps+1 and abs(path[0][0])<1e-12 and abs(path[-1][0]-1)<1e-12 and np.all(np.diff([t for t,_ in path])>0)):raise ValueError("incomplete accepted path")
    native=sum(float(np.asarray(m.GetObjectOutputBody(o,U.PotentialEnergy,[0,0,0])).reshape(-1)[0]) for o,*_ in records)
    aa=np.array([[int(a),int(b)] for _,a,b,_,_ in records],dtype=int);lens=np.array([ell for _,_,_,ell,_ in records]);diag=np.array([d for *_,d in records])
    if [int(v) for v in charts]!=list(range(len(charts))):raise ValueError("unexpected native-node index ordering")
    P=np.array([m.GetNodeOutput(v,U.Position) for v in charts]);R=np.array([m.GetNodeOutput(v,U.RotationMatrix).reshape(3,3) for v in charts]);p0=np.array([refp[v] for v in charts]);R0=np.array([refR[v] for v in charts]);rest=_xi(p0[aa],R0[aa])
    def energies(P,R):
        xi=_xi(P,R)-rest
        return .5*np.sum(diag*xi**2,axis=1)/lens
    manual=float(np.sum(energies(P[aa],R[aa])))
    if abs(native-manual)>1e-7*max(abs(native),1e-20):raise ValueError('native energy mismatch')
    # Independent compatible first variation, sum each end into the shared pose.
    grad=np.zeros((groups,6));local_grad=np.zeros((len(aa),2,6));h=1e-6
    for side in (0,1):
        for j in range(6):
            zz=np.zeros((len(aa),2,6));zz[:,side,j]=h
            Eplus=energies(P[aa]+zz[:,:,:3],Rotation.from_rotvec(zz[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(aa),2,3,3)@R[aa])
            Eminus=energies(P[aa]-zz[:,:,:3],Rotation.from_rotvec(-zz[:,:,3:].reshape(-1,3)).as_matrix().reshape(len(aa),2,3,3)@R[aa])
            local_grad[:,side,j]=(Eplus-Eminus)/(2*h)
            np.add.at(grad[:,j],[owner[int(v)] for v in aa[:,side]],local_grad[:,side,j])
    anchor_grad=float(np.linalg.norm(grad[0,:3]))
    anchor_reaction=float(np.linalg.norm([float(np.asarray(m.GetObjectOutput(j,U.Force)).ravel()[0]) for j in anchor_joints]))
    scale=max(np.linalg.norm(local_grad),1e-30)
    if max(anchor_grad,anchor_reaction)/scale>1e-6:raise ValueError("translational datum carries force")
    grad[0,:3]=0
    rel_force=np.linalg.norm(grad[:,:3])/max(np.linalg.norm(local_grad[:,:,:3]),1e-30)
    rel_moment=np.linalg.norm(grad[:,3:])/max(np.linalg.norm(local_grad[:,:,3:]),1e-30)
    # The midpoint force derivative above is finite-difference, not exact residual.
    # Six nominal virtual-work coefficients: symmetric displacement gradient
    # coordinates, engineering shear. Not Cauchy or Green-Lagrange stresses.
    macro_stress=-sum(float(np.asarray(m.GetObjectOutput(j,U.Force)).ravel()[0])*d for j,d in macro_drives)*energy_ref/volume
    affine_grad=np.einsum("aij,msj->amsi",VOIGT,p0[aa])
    stress_oracle=np.einsum("msi,amsi->a",local_grad[:,:,:3],affine_grad)*energy_ref/volume
    stress_rel=float(np.linalg.norm(macro_stress-stress_oracle)/max(np.linalg.norm(macro_stress),1e-30))
    slope_rel=abs(float(macro_stress@eps)*volume-path[-1][1]*energy_ref)/max(abs(path[-1][1]*energy_ref),1e-30)
    if not np.isfinite(macro_stress).all() or not np.isfinite(stress_oracle).all() or stress_rel>1e-6 or slope_rel>1e-10:raise ValueError("macroscopic virtual work mismatch")
    q=P-p0-p0@M.T;q-=q[int(anchor)]
    work=sum(.5*(x[1]+y[1])*(y[0]-x[0]) for x,y in zip(path[:-1],path[1:]))*energy_ref
    if not np.isfinite([work,native,manual,rel_force,rel_moment]).all() or native<=0 or np.linalg.norm(grad)/scale>1e-6:raise ValueError("compatible equilibrium did not close")
    if abs(work/(native*energy_ref)-1.)>5e-3:raise ValueError("force work not resolved at requested step size")
    tangent_result=None
    if tangent_diagnostic:
        tangent_result=condensed_tangent(P,R,p0,rest,aa,lens,diag,owner,groups,energy_ref,volume,VOIGT)
    seg=[current_segment_lengths(m,chain,U,length_ref)[1] for chain in chains]
    arc=np.array([x.sum() for x in seg])
    # Map back through actual stable owner IDs; coordinate gauge is arbitrary.
    node_fluc=np.array([q[int(reps[i][0][0])] for i in range(len(ids))])*length_ref
    pcur=p@(np.eye(3)+M).T+node_fluc;Ccur=(np.eye(3)+M)@C
    lifted_start=pcur[e[:,0]]
    lifted_end=pcur[e[:,1]]+sh@Ccur.T
    actual_start=np.array([P[int(chain[0])]*length_ref for chain in chains])
    actual_end=np.array([P[int(chain[-1])]*length_ref for chain in chains])
    chord=np.linalg.norm(actual_end-actual_start,axis=1)
    endpoint_error=np.maximum(np.linalg.norm(actual_start-lifted_start,axis=1),
                              np.linalg.norm(actual_end-lifted_end,axis=1))
    vector_error=np.linalg.norm((actual_end-actual_start)-(lifted_end-lifted_start),axis=1)
    relative_endpoint=float(np.max(np.maximum(endpoint_error,vector_error)/L))
    if (not np.isfinite(arc).all() or not np.isfinite(relative_endpoint)
            or np.any(arc<chord-1e-10*L) or relative_endpoint>1e-7):
        raise ValueError("invalid native periodic edge geometry")
    edge_geometry={}
    for k,(eid,chain,initial,current) in enumerate(zip(edge_ids,chains,initial_arcs,seg)):
        points=np.asarray([P[int(v)]*length_ref for v in chain])
        reference_position_error=float(np.linalg.norm(represented[k]-exact[k]))
        reference_relative_arc_error=float(abs(np.sum(initial)-L[k])/L[k])
        if reference_relative_arc_error>1e-8:
            raise ValueError("unresolved native reference arc")
        edge_geometry[eid]=(points,initial,current,reference_position_error,reference_relative_arc_error)
    edge_strain_energy=_edge_energy_components(edge_ids,sub,
                    .5*diag*(_xi(P[aa],R[aa])-rest)**2/lens[:,None]*energy_ref,native*energy_ref)
    origin=np.asarray([float(x) for x in xyz[root]])
    return dict(node_ids=tuple(ids),periodic_positions_relative_m=pcur,geometry_origin_m=origin,
                    reference_cell_m=C,deformed_cell_m=Ccur,macro_strain=eps,macro_stress_Pa=macro_stress,
                    strain_energy_J=native*energy_ref,prescribed_work_J=work,work_relative_error=abs(work/(native*energy_ref)-1.),
                    force_residual_N=float(np.linalg.norm(grad[:,:3])*force_ref),moment_residual_Nm=float(np.linalg.norm(grad[:,3:])*energy_ref),
                    equilibrium_relative=float(np.linalg.norm(grad)/max(np.linalg.norm(local_grad),1e-30)),
                    energy_stress_relative=stress_rel,maximum_edge_endpoint_relative_error=relative_endpoint,equilibrium_force_relative=float(rel_force),equilibrium_moment_relative=float(rel_moment),maximum_periodic_gap_m=max_periodic_gap,maximum_periodic_rotation_error=max_periodic_rotation,minimum_chart_margin=min_chart_margin,edge_geometry=edge_geometry,edge_strain_energy=edge_strain_energy,tangent_result=tangent_result)
