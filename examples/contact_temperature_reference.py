"""Compare short-time fibre contact with an illustrative polymer or glass.

Run from the repository checkout: python -m examples.contact_temperature_reference
"""
import json

import numpy as np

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


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
