# SPDX-License-Identifier: MIT
"""Shared exact SI periodic input for native and compatible frame research."""
import numpy as np
from numbers import Real
from dataclasses import dataclass
from fibernet.core.structure_graph import StructureGraph, _reject_temporal_values
from ._periodic_frame import _prepare_periodic_frame_cell,_prepare_periodic_frame_members,_winding_basis,_VOIGT
from ._ge_frame_common import _MAX_FRAME_EDGES,_MAX_NATIVE_SEGMENTS
from .sections import _resolve_rectangular_sections

VOIGT=np.zeros((6,3,3))
for k,(a,b) in enumerate(_VOIGT):
    VOIGT[k,a,b]=1. if a==b else .5
    if a!=b:VOIGT[k,b,a]=.5

@dataclass(frozen=True)
class _PeriodicInput:
    subdivisions: int
    load_steps: int
    strain: np.ndarray
    macro_gradient: np.ndarray
    cell: np.ndarray
    volume: float
    rectangles: dict
    node_ids: list
    exact_coordinates: dict
    root_id: int
    edge_ids: list
    edge_rows: np.ndarray
    shifts: np.ndarray
    positions: np.ndarray
    exact_deltas: np.ndarray
    lengths: np.ndarray
    represented_deltas: np.ndarray
    radii: np.ndarray
    materials: np.ndarray
    properties: list


def prepare(graph,cell,image_shift,*,length_unit,macro_strain,material_override=None,section_override=None,subdivisions=4,load_steps=24,_size_limits=None):
    if not isinstance(graph,StructureGraph) or graph.dimension!=3:raise TypeError("expected 3D StructureGraph")
    sub=subdivisions;steps=load_steps
    max_edges,max_segments=(_MAX_FRAME_EDGES,_MAX_NATIVE_SEGMENTS) if _size_limits is None else _size_limits
    if not (type(max_edges) is int and type(max_segments) is int and 1<=max_edges<=165000 and 1<=max_segments<=200000):
        raise ValueError("bounded private periodic resource limits")
    if type(sub) is not int or not 1<=sub<=8 or type(steps) is not int or not 4<=steps<=120 or not 1<=len(graph.edges)<=max_edges or len(graph.edges)*sub>max_segments or len(graph.nodes)>2*len(graph.edges):raise ValueError("bounded periodic frame size")
    if np.ma.isMaskedArray(macro_strain) and np.any(np.ma.getmaskarray(macro_strain)):
        raise ValueError("macro_strain may not contain masked components")
    _reject_temporal_values(macro_strain, "macro strain")
    raw_eps=np.asarray(macro_strain,dtype=object)
    if raw_eps.shape!=(6,) or not all(isinstance(v,Real) and not isinstance(v,(bool,np.bool_,np.datetime64,np.timedelta64)) for v in raw_eps):raise ValueError("expected six real engineering gradient coordinates")
    eps=np.asarray(raw_eps,float)
    norm=float(np.linalg.norm(eps))
    if eps.shape!=(6,) or not np.isfinite(eps).all() or not norm<=.02 or (norm==0 and np.any(eps)):
        raise ValueError("bounded finite engineering displacement-gradient vector")
    M=np.einsum("a,aij->ij",eps,VOIGT)
    c_exact,C,volume,h,fac=_prepare_periodic_frame_cell(graph,cell,length_unit,max_entries=2500 if _size_limits is None else max_edges)
    rectangles=_resolve_rectangular_sections(graph,section_override)
    ids,rows,xyz,inc,prepared,resolved,shifts=_prepare_periodic_frame_members(graph,image_shift,material_override,c_exact,fac,h,rectangular_sections=rectangles)
    # One connected winding component, exact integer spanning-tree lifts.
    root=ids[0];lift={root:(0,0,0)};todo=[root];wind=[]
    while todo:
        u=todo.pop()
        for v,shift in inc[u]:
            z=tuple(a+b for a,b in zip(lift[u],shift))
            if v not in lift:lift[v]=z;todo.append(v)
            elif z!=lift[v]:wind.append(tuple(a-b for a,b in zip(z,lift[v])))
    if len(lift)!=len(ids) or len(_winding_basis(wind))!=3:raise ValueError("only one full-winding connected cell")
    edge_ids=[k for *_,k in prepared]
    e=np.asarray([(rows[i],rows[j]) for i,j,*_ in prepared],dtype=int)
    sh=np.asarray([shifts.get(k,(0,0,0)) for k in edge_ids],dtype=np.int64)
    p=np.asarray([[float(v-o) for v,o in zip(xyz[k],xyz[root])] for k in ids])
    exact=np.asarray([d for i,j,d,section,k in prepared]);L=np.linalg.norm(exact,axis=1);represented=p[e[:,1]]-p[e[:,0]]+sh@C.T
    if np.max(np.linalg.norm(represented-exact,axis=1)/L)>1e-9:raise ValueError("unresolved represented edge geometry")
    r=np.asarray([resolved[k][0] for k in edge_ids]);mats=[resolved[k][1] for k in edge_ids]
    materials=np.array([(float(m.youngs_modulus),float(m.shear_modulus),float(m.density)) for m in mats])
    if not np.isfinite(materials).all() or np.any(materials[:,2]<.1) or np.any(materials[:,2]>1e6):raise ValueError("unsupported density")
    props=[section for i,j,d,section,k in prepared]
    return _PeriodicInput(sub,steps,eps,M,C,volume,rectangles,ids,xyz,root,edge_ids,e,sh,p,exact,L,represented,r,materials,props)


def prepare_compatible_data(graph,cell,image_shift,*,length_unit,macro_strain,material_override,
                             section_override,subdivisions,load_steps,tangent_diagnostic,max_segments,max_coordinates):
    large=False
    if isinstance(graph,StructureGraph) and type(subdivisions) is int and 1<=subdivisions<=8:
        edges=len(graph.edges);segments=edges*subdivisions
        dofs=6*(len(graph.nodes)+edges*(subdivisions-1))-3
        large=edges>_MAX_FRAME_EDGES or segments>_MAX_NATIVE_SEGMENTS or dofs>6150
        if large:
            if segments>max_segments or dofs>max_coordinates:
                raise ValueError("large compatible frame exceeds tested segment/coordinate bounds")
            if tangent_diagnostic:
                raise ValueError("large compatible equilibrium does not support condensed tangent diagnostic")
    data=prepare(graph,cell,image_shift,length_unit=length_unit,macro_strain=macro_strain,
                 material_override=material_override,section_override=section_override,
                 subdivisions=subdivisions,load_steps=load_steps,
                 _size_limits=(max_segments,max_segments) if large else None)
    return data,large


def _sensitivity_number(value,label,*,positive=False):
    """Strict binary64 macro/conductivity admission before optional providers."""
    from numbers import Integral
    if np.ma.is_masked(value) or not isinstance(value,Real) or isinstance(value,(bool,np.bool_,np.datetime64,np.timedelta64)):
        raise ValueError(label+" must be a finite real scalar")
    try:x=float(value)
    except (ValueError,OverflowError,TypeError) as exc:raise ValueError(label+" outside binary64") from exc
    if (not np.isfinite(x) or (positive and x<=0) or (value!=0 and x==0)
        or 0<abs(x)<np.finfo(float).tiny
        or (isinstance(value,Integral) and int(x)!=int(value))
        or (isinstance(value,np.floating) and value.dtype.itemsize>8 and type(value)(x)!=value)):
        raise ValueError(label+" not resolved in binary64")
    return x


def _sensitivity_unmasked(value,label):
    if np.ma.isMaskedArray(value):
        if np.any(np.ma.getmaskarray(value)):
            raise ValueError(label+" may not contain masked values")
        value=value.data
    if isinstance(value,(list,tuple)):
        for part in value:_sensitivity_unmasked(part,label)
    elif isinstance(value,np.ndarray) and value.dtype==object:
        for part in value.ravel():_sensitivity_unmasked(part,label)


def sensitivity_inputs(graph,cell,macro_strain,conductivity,length_unit,load_steps):
    from collections.abc import Mapping
    from numbers import Integral
    from fibernet.units import LENGTH_FACTORS
    if not graph.nodes or not graph.edges:
        raise ValueError("sensitivity requires a nonempty graph")
    if type(length_unit) is not str or length_unit not in LENGTH_FACTORS:
        raise ValueError("explicit supported length_unit required")
    if type(load_steps) is not int or not 4<=load_steps<=120:
        raise ValueError("load_steps must be an integer from 4 to 120")
    _sensitivity_unmasked(cell,"cell")
    _sensitivity_unmasked(macro_strain,"macro_strain")
    _reject_temporal_values(cell, "sensitivity cell")
    _reject_temporal_values(macro_strain, "sensitivity macro strain")
    raw_cell=np.asarray(cell,dtype=object)
    if raw_cell.shape not in ((3,),(3,3)):
        raise ValueError("cell must contain three periods or a 3-by-3 matrix")
    checked_cell=np.array([_sensitivity_number(v,"cell") for v in raw_cell.ravel()]).reshape(raw_cell.shape)
    raw=np.asarray(macro_strain,dtype=object)
    if raw.shape!=(6,):
        raise ValueError("macro_strain must have six engineering coordinates")
    eps=np.array([_sensitivity_number(v,"macro_strain") for v in raw])
    if not np.isfinite(np.linalg.norm(eps)) or np.linalg.norm(eps)>.02-1e-5:
        raise ValueError("macro_strain outside sensitivity perturbation domain")
    if (not isinstance(conductivity,Mapping) or any(not isinstance(k,Integral) or isinstance(k,(bool,np.bool_,np.datetime64,np.timedelta64)) for k in conductivity)
        or set(conductivity)!=set(graph.edges)):
        raise ValueError("conductivity requires one value for every stable edge ID")
    sigma={k:_sensitivity_number(conductivity[k],"conductivity",positive=True) for k in graph.edges}
    return checked_cell,eps,sigma
