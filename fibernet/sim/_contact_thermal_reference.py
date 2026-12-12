"""Reference for local transient conduction across two planar half-spaces.

Not a moving fibre, collector, or weld solver. No convection, phase change,
finite thickness, or spatial variation of interface resistance is modelled.
"""
from typing import NamedTuple

import numpy as np
from scipy.special import erfcx


class _InterfaceResponse(NamedTuple):
    left_temperature_K: np.ndarray
    right_temperature_K: np.ndarray
    heat_flux_W_m2: np.ndarray


def _scaled_flux(delta, factor, scale, denominator):
    # Separate powers of two so a representable flux is not lost in an
    # otherwise overflowing or underflowing intermediate product or quotient.
    md, ed = np.frexp(delta)
    mf, ef = np.frexp(factor)
    ms, es = np.frexp(scale)
    mn, en = np.frexp(denominator)
    return np.ldexp(((md * mf) * ms) / mn, ed + ef + es - en)


def _constant_contact_response(
    elapsed_s,
    *,
    left_temperature_K,
    right_temperature_K,
    left_effusivity,
    right_effusivity,
    resistance_m2_K_W=0.0,
):
    """Return surface temperatures and signed left-to-right heat flux.

    Effusivities are sqrt(k*rho*cp) in SI; initial bulk temperatures are
    spatially uniform. Time is strictly positive because perfect-contact heat
    flux is singular at first touch. The resistance is an areal resistance.
    """
    t = np.asarray(elapsed_s, dtype=float)
    L, R, eL, eR, rc = (
        float(left_temperature_K),
        float(right_temperature_K),
        float(left_effusivity),
        float(right_effusivity),
        float(resistance_m2_K_W),
    )
    if (
        not all(np.isfinite([L, R, eL, eR, rc]))
        or min(L, R, rc) < 0
        or min(eL, eR) <= 0
        or not np.all(np.isfinite(t) & (t > 0))
        or not t.size
    ):
        raise ValueError("finite Kelvin temperatures, positive time/effusivity, and nonnegative resistance required")

    emax = max(eL, eR)
    # Weights sum to one without forming an overflowing sum of effusivities.
    wL = (eR / emax) / (eL / emax + eR / emax)
    wR = (eL / emax) / (eL / emax + eR / emax)
    e_pair = min(eL, eR) / (1.0 + min(eL, eR) / emax)
    delta = L - R
    smallest_normal = np.finfo(float).tiny
    if min(e_pair, wL, wR) < smallest_normal:
        raise ValueError("combined effusivity exceeds supported floating-point range")
    root_t = np.sqrt(t)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if rc == 0.0:
            S = np.zeros_like(t)
            thermal_fraction = np.ones_like(t)
            flux = _scaled_flux(delta, 1.0 / np.sqrt(np.pi), e_pair, root_t)
        else:
            # log scaling avoids overflow before classifying either limit.
            ln_x = np.log(root_t) - np.log(e_pair) - np.log(rc)
            if np.any(np.abs(ln_x) > 700.0):
                raise ValueError("dimensionless contact time exceeds supported floating-point range")
            x = np.exp(ln_x)
            S = erfcx(x)
            small = x < 1e-4
            z = np.where(small, x, 0.0)
            thermal_fraction = np.where(
                small, z * (2 / np.sqrt(np.pi) - z + (4 / (3 * np.sqrt(np.pi))) * z * z),
                1.0 - S,
            )
            # Work with conductances; multiply by delta last. Near the perfect
            # limit, do not multiply a vanishing erfcx by 1/rc.
            small_x = x < 1.0
            flux = _scaled_flux(delta, np.where(small_x, S, x * S),
                                np.where(small_x, 1.0, e_pair),
                                np.where(small_x, rc, root_t))
    # Evaluate both remaining-temperature and transferred-temperature terms;
    # 1 - weight*transfer could round away a small but representable residue.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        TL = _scaled_flux(L, wL, S, 1.) + L * wR + _scaled_flux(R, wL, thermal_fraction, 1.)
        TR = _scaled_flux(R, wR, S, 1.) + R * wL + _scaled_flux(L, wR, thermal_fraction, 1.)
    if (not np.all(np.isfinite(flux) & np.isfinite(TL) & np.isfinite(TR))
            or (delta != 0.0 and np.any(np.abs(flux) < smallest_normal))):
        raise ValueError("interface response exceeds supported floating-point range")
    return _InterfaceResponse(np.asarray(TL), np.asarray(TR), np.asarray(flux))
