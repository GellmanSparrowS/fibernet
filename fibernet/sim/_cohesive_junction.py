# SPDX-License-Identifier: MIT
"""Pure trial response for irreversible, isotropic point junctions in SI."""
from dataclasses import dataclass
import numpy as np

from .affine_sphere_contact import _number


@dataclass(frozen=True)
class BilinearPointJunction:
    stiffness_N_per_m: float
    peak_N: float
    fracture_work_J: float

    def __post_init__(self):
        bounds = {
            "stiffness_N_per_m": (1e-6, 1e6),
            "peak_N": (1e-12, 1.),
            "fracture_work_J": (1e-18, 1e-2),
        }
        for label, (lower,upper) in bounds.items():
            value = _number(getattr(self, label), label, lower=lower, upper=upper)
            object.__setattr__(self, label, value)
        onset = self.peak_N / self.stiffness_N_per_m
        end = 2 * (self.fracture_work_J / self.peak_N)
        if not (1e-9 <= onset < end <= .01 and end-onset >= 1e-9):
            raise ValueError("junction onset and failure openings must be separated by at least 1 nm and within 1 nm to 10 mm")
        object.__setattr__(self, "onset_m", onset)
        object.__setattr__(self, "failure_m", end)

    def trial(self, opening_m, previous_max_m, *, formation_fraction=None):
        """Return maximum opening, secant stiffness, stored and spent energy per junction.

        The caller decides whether a trial step is accepted; the input state never changes.
        Junctions do not support compression/contact after complete separation.
        An optional, fixed formed-area fraction in [0, 1] scales stiffness,
        force and both energies together without changing the opening thresholds.
        Pass the same fraction throughout this junction's accepted loading history;
        this is not a law for updating formation or rebonding after damage.
        """
        opening, previous = np.asarray(opening_m, dtype=float), np.asarray(previous_max_m, dtype=float)
        if opening.shape != previous.shape or not all(np.isfinite(a).all() and (a >= 0).all()
                                                       for a in (opening, previous)):
            raise ValueError("junction opening and history need equal shapes and finite nonnegative SI data")
        maximum = np.maximum(opening, previous)
        loading = np.clip(maximum, self.onset_m, self.failure_m)
        progress = (loading-self.onset_m)/(self.failure_m-self.onset_m)
        secant = self.stiffness_N_per_m*self.onset_m*(1-progress)/np.maximum(maximum,self.onset_m)
        secant = np.where(maximum<=self.onset_m, self.stiffness_N_per_m, secant)
        # Norm is evaluated outside this law. Capping exactly at complete failure
        # also keeps stored energy zero for an arbitrarily large finite opening.
        elastic_opening = np.where(secant>0, opening, 0.)
        stored = (.5*secant*elastic_opening)*elastic_opening
        spent = self.fracture_work_J*progress
        if not (np.isfinite(secant).all() and np.isfinite(stored).all()):
            raise ValueError("unresolved junction stiffness or stored energy")
        if formation_fraction is not None:
            fraction = _number(formation_fraction, "formation_fraction", lower=0., upper=1.)
            # Check the original real value too: conversion can round a positive
            # fraction to zero or round a slightly out-of-range fraction to a bound.
            if not 0 <= formation_fraction <= 1:
                raise ValueError("formation_fraction must lie in [0, 1]")
            if formation_fraction != 0 and self.fracture_work_J * fraction < np.finfo(float).tiny:
                raise ValueError("formed junction work is below the SI numerical range")
            secant, stored, spent = secant * fraction, stored * fraction, spent * fraction
        return maximum, secant, stored, spent


class PointJunctions:
    """Index and track independent pairs with a shared material law."""
    def __init__(self, pairs, rows, points, law):
        if not isinstance(pairs, (list,tuple)) or not pairs or len(pairs) > 2500:
            raise ValueError("junction pairs must be a nonempty sequence of at most 2500 node-ID pairs")
        if not isinstance(law, BilinearPointJunction):
            raise TypeError("junction pairs require a BilinearPointJunction")
        self.law, self.ids = law, []
        seen = set()
        for pair in pairs:
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:
                raise ValueError("each junction requires two different stable node IDs")
            left,right=pair
            if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer))
                   or v not in rows for v in (left,right)) or left==right:
                raise ValueError("each junction requires two different stable node IDs")
            key = tuple(sorted((int(left),int(right))))
            if key in seen:
                raise ValueError("duplicate junction pair")
            seen.add(key)
            self.ids.append(key)
        self.ids=tuple(self.ids)
        self.a,self.b=np.array([(rows[a],rows[b]) for a,b in self.ids],dtype=int).T
        if not np.array_equal(points[self.a],points[self.b]):
            raise ValueError("junction node pairs must be coincident in the input graph")
        self.maximum=np.zeros(len(self.ids))
        self.failure_step=np.full(len(self.ids),-1,dtype=int)
        self.spent=0.
        # Each junction has its own work ledger; unrelated kinetic energy
        # cannot enlarge the accepted integration defect of this interface.
        self._previous_displacement = np.zeros((len(self.ids), 3))
        self._previous_force = np.zeros_like(self._previous_displacement)
        self._previous_energy = np.zeros(len(self.ids))
        self._work_defect = np.zeros(len(self.ids))

    def incidence(self,n):
        incident=np.bincount(self.a,minlength=n)+np.bincount(self.b,minlength=n)
        return self.law.stiffness_N_per_m*incident

    def accept(self, points, forces, step):
        displacement=points[self.b]-points[self.a]
        opening=np.linalg.norm(displacement,axis=1)
        maximum,k,elastic,spent=self.law.trial(opening,self.maximum)
        lower,upper=self.law.onset_m,self.law.failure_m
        advance=np.clip(maximum,lower,upper)-np.clip(self.maximum,lower,upper)
        if np.any(advance > .2*(upper-lower)):
            raise ValueError("junction softening advance exceeds the timestep budget; reduce time_step_s")
        g=k[:,None]*displacement
        # The force pair is conjugate to relative displacement. Compare
        # trapezoidal interface work with the independently recovered
        # stored + irreversible energy increment before accepting history.
        energy = elastic + spent
        work = .5*np.einsum('ij,ij->i', self._previous_force + g,
                            displacement - self._previous_displacement)
        defect = self._work_defect + np.abs(energy - self._previous_energy - work)
        if (not np.isfinite(defect).all() or
                np.any(defect > 1e-3*self.law.fracture_work_J)):
            raise ValueError("junction local work defect exceeds the integration budget; reduce time_step_s")
        self._previous_displacement = displacement
        self._previous_force = g
        self._previous_energy = energy
        self._work_defect = defect
        self.maximum=maximum
        new=(self.maximum>=self.law.failure_m)&(self.failure_step<0)
        self.failure_step[new]=step
        self.spent=float(spent.sum())
        for i in range(3):
            forces[:,i]+=np.bincount(self.a,weights=g[:,i],minlength=len(points))
            forces[:,i]-=np.bincount(self.b,weights=g[:,i],minlength=len(points))
        return float(elastic.sum())
