"""Compare short-time fibre contact with an illustrative polymer or glass.

Use --recontact for the finite-slab history comparison.

Run from the repository checkout: python -m examples.contact_temperature_reference
"""
import argparse
import json

import numpy as np
from scipy.linalg import eigh_tridiagonal

from fibernet.sim._contact_thermal_reference import _constant_contact_response


def run():
    times_s = np.array([5e-6, 50e-6])
    material_properties = {
        "polymer": (0.21, 2.2e6),
        "glass": (1.2, 2230 * 830.0),
    }
    e_fibre = np.sqrt(np.prod(material_properties["polymer"]))
    out = {"elapsed_s": times_s.tolist(), "receivers": {}}
    for receiver, properties in material_properties.items():
        T = _constant_contact_response(
            times_s,
            left_temperature_K=353.15,
            right_temperature_K=299.15,
            left_effusivity=e_fibre,
            right_effusivity=np.sqrt(np.prod(properties)),
            resistance_m2_K_W=1e-5,
        )
        out["receivers"][receiver] = {
            "fibre_temperature_K": T.left_temperature_K.tolist(),
            "receiver_temperature_K": T.right_temperature_K.tolist(),
            "heat_flux_W_m2": T.heat_flux_W_m2.tolist(),
        }
    return out


def _finite_contact_history(left, right, stages, *, left_K, right_K, resistance):
    """Return two slab surface histories and signed interface heat per unit area.

    Each slab is (thickness [m], conductivity [W/(m K)], volumetric heat
    capacity [J/(m³ K)], cell count). Each stage is (seconds, in_contact).
    Outer faces are insulated. The example has no phase change or mechanics.
    """
    if not np.isfinite([left_K, right_K, resistance]).all() or min(left_K, right_K, resistance) < 0:
        raise ValueError("temperatures and interface resistance must be finite and nonnegative")
    for depth, conductivity, heat_capacity, cells in (left, right):
        if (not np.isfinite([depth, conductivity, heat_capacity]).all()
                or min(depth, conductivity, heat_capacity) <= 0
                or not isinstance(cells, (int, np.integer)) or cells < 1):
            raise ValueError("slab properties and cell count must be positive")
    left_d, right_d = (data[0] / data[3] for data in (left, right))
    n = left[3]
    k = np.repeat([left[1], right[1]], [n, right[3]])
    spacing = np.repeat([left_d, right_d], [n, right[3]])
    capacity = spacing * np.repeat([left[2], right[2]], [n, right[3]])
    root_c = np.sqrt(capacity)
    half_r = spacing / (2 * k)
    base_conductance = 1 / (half_r[:-1] + half_r[1:])
    reference = right_K
    defect = np.repeat([left_K - reference, 0.0], [n, right[3]])
    modes = {}
    heat = 0.0
    elapsed = 0.0
    history = []

    for duration, in_contact in stages:
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("stage duration must be finite and positive")
        if in_contact not in modes:
            conductance = base_conductance.copy()
            conductance[n - 1] = (1 / (half_r[n - 1] + resistance + half_r[n])
                                  if in_contact else 0.0)
            diagonal = -(np.r_[conductance, 0.0] + np.r_[0.0, conductance]) / capacity
            off = conductance / (root_c[:-1] * root_c[1:])
            lam, vec = eigh_tridiagonal(diagonal, off)
            # Insulated components give exactly one or two zero modes.
            lam[-(1 if in_contact else 2):] = 0.0
            modes[in_contact] = lam, vec, conductance[n - 1]
        lam, vec, g = modes[in_contact]
        state = vec.T @ (root_c * defect)
        factor = np.exp(lam * duration)
        step_heat = 0.0
        if in_contact:
            integral = np.full_like(lam, duration)
            np.divide(np.expm1(lam * duration), lam, out=integral, where=(lam != 0))
            interface_modes = vec[n - 1] / root_c[n - 1] - vec[n] / root_c[n]
            step_heat = g * (interface_modes @ (state * integral))
        defect = (vec @ (state * factor)) / root_c
        flux = g * (defect[n - 1] - defect[n])
        elapsed += duration
        heat += step_heat
        history.append({
            "elapsed_s": elapsed,
            "in_contact": in_contact,
            "fibre_temperature_K": reference + defect[n - 1] - half_r[n - 1] * flux,
            "receiver_temperature_K": reference + defect[n] + half_r[n] * flux,
            "fibre_mean_temperature_K": reference + capacity[:n] @ defect[:n] / sum(capacity[:n]),
            "receiver_mean_temperature_K": reference + capacity[n:] @ defect[n:] / sum(capacity[n:]),
            "heat_flux_W_m2": flux,
            "stage_heat_J_m2": step_heat,
            "cumulative_heat_J_m2": heat,
        })
    return history


def _run_history():
    fibre = (10e-6, 0.21, 2.2e6, 128)
    receivers = {
        "polymer": fibre,
        "glass": (60e-6, 1.2, 2230 * 830.0, 240),
    }
    schedules = {
        "continuous": [(50e-6, True), (150e-6, False)],
        "interrupted": [(25e-6, True), (150e-6, False), (25e-6, True)],
    }
    return {
        "model": "finite planar slabs, insulated outer faces, illustrative properties",
        "receivers": {
            name: {
                case: _finite_contact_history(
                    fibre, receiver, stages, left_K=353.15, right_K=299.15, resistance=1e-5,
                )
                for case, stages in schedules.items()
            }
            for name, receiver in receivers.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recontact", action="store_true",
                        help="compare uninterrupted and interrupted contact of finite slabs")
    print(json.dumps(_run_history() if parser.parse_args().recontact else run(), indent=2))
