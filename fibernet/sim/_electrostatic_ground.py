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
    U = 0.
    segments = x[edges]
    lengths = np.linalg.norm(segments[:, 1]-segments[:, 0], axis=1)
    i_all,j_all=np.triu_indices(len(edges))
    # These images grow monotonically farther below the plane. Bound the
    # number of expensive near integrals before doing any pair work.
    z_low=segments[:,:,2].min(axis=1)
    z_dist=z_low[i_all,None]-(-z_low[j_all,None]-2*layers)
    max_len = np.maximum(lengths[i_all], lengths[j_all])
    near=z_dist<=.31*max_len[:, None]
    if np.count_nonzero(near) > 1024:
        raise ValueError('grounded slab requires too many near-image integrals; subdivide long segments or narrow the scope')
    N, W = _rule()
    small_rule = _distant_rule()
    for i,j,near_pair,gap,longest in zip(i_all,j_all,near,z_dist,max_len):
        a = segments[i]
        mirrored = segments[j]*_REFLECT - np.column_stack(
            (np.zeros_like(layers), np.zeros_like(layers), 2*layers))[:,None,:]
        # Reuse the preflight masks rather than re-derive the threshold
        # with slightly different floating-point associations.
        far=~near_pair
        weights = coefficient*q[i]*q[j]*strengths*(.5 if i==j else 1.)
        f = np.zeros((4,3))
        for k in np.flatnonzero(~far):
            u, ff, _ = distribution(a, mirrored[k], 1.e-12)
            U += weights[k]*u
            f += weights[k]*ff
        # Lower-bounded vertical clearance controls smoothness in both local
        # coordinates. Do not reduce the rule for intermediate or near images.
        distant = far & (gap >= 8. * longest)
        for selected,(Q,V) in ((far&~distant,(N,W)),(distant,small_rule)):
            if not np.any(selected):
                continue
            origin=a[0]
            delta=(Q@(a-origin))[None,:,None,:]-(Q@(mirrored[selected]-origin))[:,None,:,:]
            d=np.linalg.norm(delta,axis=-1)
            wg=weights[selected,None,None]*V
            U += float(np.sum(wg/d))
            tf=(wg/d**3)[...,None]*delta
            f[:2] += Q.T@np.sum(tf,axis=(0,2))
            f[2:] -= Q.T@np.sum(tf,axis=(0,1))
        F[edges[i]]+=f[:2]
        F[edges[j]]+=f[2:]*_REFLECT
    return F,U
