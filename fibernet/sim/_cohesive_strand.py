# SPDX-License-Identifier: MIT
"""Candidate axial-fiber seam for distinct coincident tips with retained halves."""
from itertools import islice

import numpy as np
from ._cohesive_junction import BilinearPointJunction
from .affine_sphere_contact import _id, _number


def evaluate_strand_seams(points_m, previous_max_m, material, *, shear_weight=.38, compression_ratio=1.):
    """Return accepted-candidate history, stored/spent J and four nodal forces.

    Each stencil contains the left shoulder, left tip, right tip and
    right shoulder. Shoulder axis rotation is included in the forces.
    Axial compression is elastic and does not drive damage; the compressive
    term is not a general interpenetration model.
    """
    x=np.asarray(points_m,dtype=float)
    if x.ndim != 3 or x.shape[1:] != (4,3) or not np.isfinite(x).all():
        raise ValueError("strand seam coordinates must be finite with shape (n, 4, 3)")
    if not isinstance(material,BilinearPointJunction):
        raise TypeError("expected BilinearPointJunction material envelope")
    beta=_number(shear_weight,"seam shear weight",lower=0.,upper=1.)
    left,tip_l,tip_r,right=np.moveaxis(x,1,0)
    span=right-left
    separation=tip_r-tip_l
    length=np.linalg.norm(span,axis=1)
    if not np.isfinite(length).all() or np.any(length<1.e-9):
        raise ValueError("strand seam shoulder axis collapsed")
    n=span/length[:,None]
    axial=np.einsum('ij,ij->i',separation,n)
    shear=separation-axial[:,None]*n
    tension=np.maximum(axial,0.)
    compression=np.minimum(axial,0.)
    opening=np.sqrt(tension**2+beta*np.einsum('ij,ij->i',shear,shear))
    maximum,k,stored,spent=material.trial(opening,previous_max_m)
    kc=material.stiffness_N_per_m*_number(compression_ratio,"seam compression ratio",lower=0.,upper=1.)
    axial_force=k*tension+kc*compression
    grad_sep=axial_force[:,None]*n+beta*k[:,None]*shear
    grad_span=((axial_force-beta*k*axial)/length)[:,None]*shear
    energy=stored+(.5*kc*compression)*compression
    force=np.stack((grad_span,grad_sep,-grad_sep,-grad_span),axis=1)
    if not np.isfinite(force).all() or not np.isfinite(energy).all():
        raise ValueError("strand seam force or stored energy outside supported finite domain")
    return maximum,energy,spent,force


class BodySeams:
    """Private bounded history for declared, retained-end strand interfaces."""
    def __init__(self, stencils, row, points, material, shear_weight, compression_ratio,
                 graph, junction_pairs=()):
        if not isinstance(material, BilinearPointJunction):
            raise TypeError("body seam material must be a BilinearPointJunction")
        try:
            raw = tuple(tuple(_id(i, "body seam node ID") for i in islice(p, 5))
                        for p in islice(stencils, 513))
        except TypeError as exc:
            raise TypeError("body seams require an iterable of four-node stencils") from exc
        if not raw or len(raw)>512 or any(len(p)!=4 or len(set(p))!=4 for p in raw):
            raise ValueError("body seams need four distinct stable node IDs per stencil")
        if any(i not in row for p in raw for i in p):
            raise ValueError("body seam stencil refers to an unknown graph node")
        tip_to_shoulder = {}
        shoulders = {i for l, _, _, r in raw for i in (l, r)}
        joint_nodes = {i for pair in junction_pairs for i in pair}
        for l, a, b, r in raw:
            for tip, shoulder in ((a, l), (b, r)):
                if tip in tip_to_shoulder or tip in shoulders or tip in joint_nodes:
                    raise ValueError("body seam tips cannot be shared with another fracture interface")
                tip_to_shoulder[tip] = shoulder
        incident = dict.fromkeys(tip_to_shoulder, 0)
        for edge in graph.edges.values():
            for tip, other in ((edge.node_i, edge.node_j), (edge.node_j, edge.node_i)):
                if tip in incident:
                    if other != tip_to_shoulder[tip] or incident[tip]:
                        raise ValueError("each body seam tip needs exactly one physical edge to its shoulder")
                    incident[tip] += 1
        if not all(incident.values()):
            raise ValueError("each body seam tip needs exactly one physical edge to its shoulder")
        self.stencils=raw
        self.ids=np.asarray([[row[i] for i in p] for p in raw],dtype=int)
        q = points[self.ids]
        left, a, b, right = np.moveaxis(q,1,0)
        if not np.array_equal(a,b):
            raise ValueError("body seam tips must be initially coincident")
        u, v = a-left, right-b
        lu, lv = np.linalg.norm(u,axis=1), np.linalg.norm(v,axis=1)
        if (np.any(np.minimum(lu, lv) < 1e-9)
                or np.any(np.einsum("ij,ij->i",u,v) < (1.-1e-10)*lu*lv)):
            raise ValueError("initial body seam must split a straight resolved span")
        self.half_min_m=.5*np.stack((lu,lv),axis=1)
        self.material=material
        self.beta=_number(shear_weight,"seam shear weight",lower=0.,upper=1.)
        self.cr=_number(compression_ratio,"seam compression ratio",lower=0.,upper=1.)
        self.history=np.zeros(len(raw))
        self.steps=np.full(len(raw),-1,dtype=int)
        self.spent=0.

    def stiffness(self,n):
        return self.material.stiffness_N_per_m*np.bincount(self.ids[:,1:3].ravel(),minlength=n)

    def check_drift(self, points, drift):
        """Refuse a swept collapse even when both endpoint states look valid."""
        q=points[self.ids]
        v=drift[self.ids]
        start=q[:,(3,1,3)]-q[:,(0,0,2)]
        change=v[:,(3,1,3)]-v[:,(0,0,2)]
        norm2=np.einsum("ijk,ijk->ij",change,change)
        dot=np.einsum("ijk,ijk->ij",start,change)
        tau=np.clip(np.divide(-dot,norm2,out=np.zeros_like(dot),where=norm2>0.),0.,1.)
        minimum=np.linalg.norm(start+tau[:,:,None]*change,axis=2)
        if (not np.isfinite(minimum).all() or np.any(minimum[:,0]<1.e-9)
                or np.any(minimum[:,1:]<self.half_min_m)):
            raise ValueError("body seam or half-edge collapses during drift; reduce time_step_s")

    def accept(self,points,forces,step):
        h,u,d,f=evaluate_strand_seams(points[self.ids],self.history,self.material,
                                     shear_weight=self.beta,compression_ratio=self.cr)
        x0,xf=self.material.onset_m,self.material.failure_m
        if np.any(np.clip(h,x0,xf)-np.clip(self.history,x0,xf)>.2*(xf-x0)):
            raise ValueError("body-seam softening step exceeds budget")
        self.history=h
        self.steps[(self.steps<0)&(h>=xf)]=step
        self.spent=float(d.sum())
        np.add.at(forces,self.ids.ravel(),f.reshape(-1,3))
        return float(u.sum())
