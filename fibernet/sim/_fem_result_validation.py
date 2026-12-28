"""Validate persisted beam attachments without treating absent legacy fields as data."""
import numpy as np


def validate_fem_attachments(data, array):
    from fibernet.ml.beam_frame_fem import BeamFrameFEM, _beam_resultant_contract

    n, m = data['n_nodes'], data['n_edges']
    dimensions = []
    contract = data.get('beam_resultant_contract')
    if contract is not None:
        if not isinstance(contract, dict):
            raise ValueError('invalid beam_resultant_contract')
        dim = contract.get('dimension')
        components = contract.get('components')
        if (type(dim) is not int or dim not in (2, 3)
                or not isinstance(components, list) or len(components) != 3
                or not isinstance(components[0], dict)
                or components[0].get('status') not in ('available', 'approximate')
                or contract != _beam_resultant_contract(dim, components[0]['status'])):
            raise ValueError('invalid beam_resultant_contract')
        dimensions.append(dim)
        if 'max_force' not in data:
            raise ValueError('beam result with component contract requires max_force')
    energy = data.get('beam_energy')
    if energy is not None:
        if not isinstance(energy, dict) or energy.get('dimension') not in (2, 3):
            raise ValueError('invalid beam_energy dimension')
        dimensions.append(energy['dimension'])
        BeamFrameFEM._copy_beam_energy(energy, energy['dimension'])

    reaction = data.get('reactions')
    if reaction is not None:
        a = array(reaction, 'reactions')
        if a.shape == (0,) and n == 0:
            pass
        elif a.ndim != 2 or a.shape[0] != n or a.shape[1] not in (3, 6):
            raise ValueError('reactions must have n_nodes rows and 3 or 6 components')
        else:
            dimensions.append(2 if a.shape[1] == 3 else 3)
    if len(set(dimensions)) > 1:
        raise ValueError('beam result attachment dimensions disagree')

    beam = data.get('beam_resultants')
    if beam is not None:
        a = array(beam, 'beam_resultants')
        if a.shape != (m, 3) and not (m == 0 and a.shape == (0,)):
            # Legacy two-column resultants were not given a component contract.
            if contract is not None or a.shape != (m, 2):
                raise ValueError('beam_resultants must have n_edges rows and 3 components')
        forces = data.get('edge_forces')
        if a.ndim == 2 and forces is not None:
            f = array(forces, 'edge_forces')
            if not np.array_equal(a[:, 0], f[:, 0] if f.ndim == 2 else f):
                raise ValueError('beam_resultants axial force disagrees with edge_forces')
    for name in ('sigma_axial', 'sigma_bending', 'sigma_total'):
        if data.get(name) is not None:
            a = array(data[name], name)
            if a.shape != (m,) and not (a.shape == (0,) and 'reference_geometry_digest' not in data and energy is None):
                raise ValueError(name + ' must match n_edges')
    material = data.get('material_contract')
    if material is not None:
        if not isinstance(material, dict):
            raise ValueError('invalid material_contract')
        rows = material.get('input_edge_rows')
        if not isinstance(rows, list) or len(rows) != m:
            raise ValueError('material_contract input_edge_rows must match n_edges')
        # Match the producer's isotropic E/nu/G admission in column form;
        # do not reconstruct one Material object per edge just to load arrays.
        if (type(material.get('schema_version')) is not int or material['schema_version'] != 1
                or material.get('model') != 'isotropic_linear_elastic'
                or material.get('source') not in ('graph', 'edge_materials')
                or material.get('unit_system') not in ('SI', 'not_declared')
                or material.get('shear_modulus_rule') != 'E / (2 * (1 + nu))'
                or any(type(row) is not int or row < 0 for row in rows)
                or len(set(rows)) != m):
            raise ValueError('invalid material_contract')
        columns = [array(material.get(name), 'material_contract.' + name)
                   for name in ('youngs_modulus', 'poissons_ratio', 'shear_modulus')]
        if any(col.shape != (m,) for col in columns):
            raise ValueError('material_contract columns must match n_edges')
        E, nu, G = columns
        with np.errstate(over='ignore', divide='ignore', invalid='ignore', under='ignore'):
            expected = E / (2 * (1 + nu))
            valid = (np.all(E > 0) and np.all(G > 0)
                     and np.all((-1 < nu) & (nu < .5))
                     and np.isfinite(expected).all() and np.all(expected > 0)
                     and np.allclose(G, expected, rtol=1e-6, atol=0.0))
        if not valid:
            raise ValueError('material_contract requires valid isotropic E, nu and G')
        ids = material.get('edge_ids')
        if ids is not None:
            if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
                    or len(ids) != m or len(set(ids)) != m or ids != data.get('edge_ids')):
                raise ValueError('material_contract edge_ids disagree with result edge_ids')
