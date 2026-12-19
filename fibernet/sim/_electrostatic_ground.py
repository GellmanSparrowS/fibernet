"""Induced static loads on finite line charges above planar layered ground."""

from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss

from ._electrostatic_line import distribution
from ._electrostatic_pairs import _rule


_REFLECT = np.array([1., 1., -1.])


def _images(depth_m, contrast):
    if depth_m == 0.:
        return np.array([0.]), np.array([-1.])
    r = (1. - contrast) / (1. + contrast)
    if r == 0.:
        return np.array([depth_m]), np.array([-1.])
    # Total absolute weight of the omitted images: (1+|r|)|r|**terms.
    # Distances increase along the image series, so this also bounds the
    # omitted potential/force versus the corresponding unsigned first-image
    # Coulomb bounds (not versus a possibly canceled net result).
    terms = int(np.ceil(np.log(1.e-14 / (1.+abs(r))) / np.log(abs(r))))
    n = np.arange(terms+1)
    return depth_m*n, np.r_[r, -(1.-r*r)*np.power(r,n[:-1])]


@lru_cache(maxsize=1)
def _distant_rule():
    t, w = leggauss(8)
    return np.column_stack(((1-t)*.5,(1+t)*.5)), np.outer(w,w)*.25


def ground_load(x, edges, q, depth_m, contrast, coefficient):
    """Apply fixed-charge image terms, including self and same-fibre images."""
    layers, strengths = _images(depth_m, contrast)
    F = np.zeros_like(x)
    if not len(edges):
        return F,0.
    segments=x[edges]
    lengths=np.linalg.norm(segments[:,1]-segments[:,0],axis=1)
    i_all,j_all=np.triu_indices(len(edges))
    z_low=segments[:,:,2].min(axis=1)
    z_dist=z_low[i_all,None]-(-z_low[j_all,None]-2*layers)
    max_len=np.maximum(lengths[i_all],lengths[j_all])
    # Keep the original quadrature partitions and preflight guard.
    near=z_dist<=.31*max_len[:,None]
    if np.count_nonzero(near)>1024:
        raise ValueError('grounded slab requires too many near-image integrals; subdivide long segments or narrow the scope')
    distant=(~near)&(z_dist>=8.*max_len[:,None])
    # A small vertical separation does not imply a close image pair.
    lo,hi=segments[:,:,:2].min(axis=1),segments[:,:,:2].max(axis=1)
    lateral=np.maximum(np.maximum(lo[i_all]-hi[j_all],lo[j_all]-hi[i_all]),0.)
    pad=24*np.finfo(float).eps*np.max(np.abs(segments),initial=0.)
    lateral_bound=np.linalg.norm(lateral,axis=1)-pad
    min_len=np.minimum(lengths[i_all],lengths[j_all])
    # Leave extreme segment ratios to the existing adaptive checks.
    lateral_far=(lateral_bound>np.maximum(2.*(max_len+pad),1.e-12))
    lateral_far &= min_len-pad>1.e-5*(max_len+pad)
    near &= ~lateral_far[:,None]
    qpair=coefficient*q[i_all]*q[j_all]*np.where(i_all==j_all,.5,1.)
    f=np.zeros((len(i_all),4,3));up=np.zeros(len(i_all))
    for p,k in zip(*np.nonzero(near)):
        a=segments[i_all[p]]
        b=segments[j_all[p]]*_REFLECT
        b[:,2]-=2*layers[k]
        u, ff, _=distribution(a,b,1e-12)
        w=qpair[p]*strengths[k]
        f[p]+=w*ff
        up[p]+=w*u
    # Batch the smooth image terms without changing either quadrature rule.
    # Index by pair first: several images can contribute to one endpoint.
    for mask,(Q,W) in (((~near)&(~distant),_rule()),(distant,_distant_rule())):
        pair,image=np.nonzero(mask)
        for start in range(0,len(pair),96):
            sub=slice(start,start+96)
            p,k=pair[sub],image[sub]
            a=segments[i_all[p]]
            b=segments[j_all[p]]*_REFLECT
            b[:,:,2]-=2*layers[k,None]
            anchor=a[:,0,None,:]
            xq=Q@(a-anchor); yq=Q@(b-anchor)
            delta=xq[:,:,None,:]-yq[:,None,:,:]
            inv=1/np.sqrt(np.einsum("...d,...d->...",delta,delta))
            weighted=(qpair[p]*strengths[k])[:,None,None]*W[None]*inv
            np.add.at(up,p,weighted.sum(axis=(1,2)))
            tf=(weighted*(inv*inv))[...,None]*delta
            np.add.at(f[:,:2],p,Q.T@tf.sum(axis=2))
            np.add.at(f[:,2:],p,-Q.T@tf.sum(axis=1))
    np.add.at(F,edges[i_all].ravel(),f[:,:2].reshape(-1,3))
    np.add.at(F,edges[j_all].ravel(),(f[:,2:]*_REFLECT).reshape(-1,3))
    return F,float(up.sum())

