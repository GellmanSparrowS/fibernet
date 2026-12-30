"""
Beam Frame FEM - Corrected & Enhanced
==========================================
Fixes from v4/v5:
  1. Corrected moment formula (shape function 2nd derivatives, not stiffness eq)
  2. Added bending stress sigma = M*c/I (was missing)
  3. Added displacement BC support (prescribed non-zero displacements)
  4. Fixed nonlinear solver stress computation
  5. Per-node stress/strain for graph-level analysis
"""
import numpy as np
from numbers import Integral
from scipy import sparse
from scipy.sparse.linalg import spsolve, MatrixRankWarning
from typing import Dict, List, Tuple, Optional
import sys
import warnings

from fibernet.core._nodal_moments import _validated_moment_components
from fibernet.core._fem_row_identity import reference_digest, validate_prepared_rows, graph_reference_digest


def _require_supported_frame(node_pos, edge_index, edge_list, fixed_dofs):
    """Check rigid-body constraints independently of numerical regularization.

    Valid welded beam members have only rigid-body zero-energy modes. This
    check is necessary for that model; it is not a numerical condition-number
    or general nonlinear stability certificate.
    """
    n, dim = node_pos.shape
    ndof = 3 if dim == 2 else 6
    i, j = edge_index[:, edge_list]
    lengths = np.linalg.norm(node_pos[j] - node_pos[i], axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < 1e-12):
        raise ValueError("frame requires finite member lengths >= 1e-12")
    adjacency = sparse.csr_matrix(
        (np.ones(len(i), dtype=np.bool_), (i, j)), shape=(n, n))
    count, labels = sparse.csgraph.connected_components(adjacency, directed=False)
    fixed = np.zeros(n * ndof, dtype=bool)
    fixed[fixed_dofs] = True
    clamped = fixed.reshape(n, ndof).all(axis=1)
    supported = np.zeros(count, dtype=bool)
    supported[labels[clamped]] = True
    if supported.all():
        return
    # Group only constrained rows, not every node, once. Full clamps are
    # common and already handled above. Rank tests have at most six columns.
    node_rows = fixed_dofs // ndof
    order = np.argsort(labels[node_rows], kind='stable')
    grouped = labels[node_rows[order]]
    for component in np.flatnonzero(~supported):
        begin = np.searchsorted(grouped, component)
        end = np.searchsorted(grouped, component, side='right')
        dofs = fixed_dofs[order[begin:end]]
        if len(dofs) < ndof:
            raise ValueError("frame component has unconstrained rigid-body modes")
        xyz = node_pos[dofs // ndof]
        xyz = xyz - xyz[0]
        scale = np.max(np.abs(xyz))
        xyz = xyz / scale if scale > 0 else xyz
        rigid = np.zeros((len(dofs), ndof))
        for row, (component_dof, x) in enumerate(zip(dofs % ndof, xyz)):
            if component_dof >= dim:
                rigid[row, component_dof] = 1.
            else:
                rigid[row, component_dof] = 1.
                if dim == 2:
                    rigid[row, 2] = (-x[1], x[0])[component_dof]
                else:
                    rigid[row, 3:] = np.cross(x, np.eye(3)[component_dof])
        if np.linalg.matrix_rank(rigid) < ndof:
            raise ValueError("frame component has unconstrained rigid-body modes")


def _solve_verified_linear(K, f_global, prescribed, fixed_dofs, free_dofs, damping, *, ndof):
    """Solve the physical frame, or an explicitly requested perturbation."""
    if (isinstance(damping, (bool, np.bool_))
            or not isinstance(damping, (int, float, np.integer, np.floating))
            or not np.isfinite(damping) or damping < 0):
        raise ValueError("damping must be a finite nonnegative real number")
    if not np.isfinite(K.data).all():
        raise ValueError("nonfinite assembled frame stiffness")
    if damping:
        warnings.warn("Explicit damping is artificial diagonal stiffness; "
                      "this is a perturbed diagnostic, not the undamped physical solution.",
                      UserWarning, stacklevel=3)
    matrix = K + damping * sparse.eye(K.shape[0], format='csr') if damping else K
    rhs = _ordered_prescribed_rhs(matrix, f_global, prescribed)
    u = np.zeros(K.shape[0])
    for dof, value in prescribed.items():
        u[dof] = value
    if len(free_dofs):
        reduced = matrix[free_dofs, :][:, free_dofs]
        if np.any(reduced.diagonal() <= 0):
            raise ValueError("nonpositive free stiffness diagonal")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', MatrixRankWarning)
                u[free_dofs] = spsolve(reduced, rhs[free_dofs])
        except MatrixRankWarning as exc:
            raise ValueError("singular frame stiffness; no verified solution") from exc
    if not np.isfinite(u).all():
        raise ValueError("nonfinite frame solution")
    residual = K @ u - f_global
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite physical frame reactions")
    if not damping and len(free_dofs):
        # Componentwise, rather than mixing force and moment in a single
        # dimensional norm; denominator is a backward-error scale.
        scale = abs(K) @ np.abs(u) + np.abs(f_global)
        # A nominally unloaded row can have a near-zero denominator from
        # rounded zero transverse displacements. Allow only a roundoff
        # floor per physical quantity (force versus moment). Roundoff in
        # one Cartesian direction can be induced by elimination in another,
        # so same-unit vector components share the roundoff scale only.
        reshaped = scale.reshape(-1, ndof)
        dimension = 2 if ndof == 3 else 3
        force_floor = 128 * np.finfo(float).eps * np.max(reshaped[:, :dimension], initial=0.)
        moment_floor = 128 * np.finfo(float).eps * np.max(reshaped[:, dimension:], initial=0.)
        floor = np.where(free_dofs % ndof < dimension, force_floor, moment_floor)
        tolerance = 1e-8 * scale[free_dofs] + floor
        if (not np.isfinite(scale).all() or not np.isfinite(residual).all()
                or np.any(np.abs(residual[free_dofs]) > tolerance)):
            raise ValueError("physical free-DOF equilibrium residual exceeds tolerance")
    return u


def _ordered_prescribed_rhs(stiffness, force, prescribed):
    """Apply Dirichlet lifting without repeatedly densifying sparse columns.

    For ordinary canonical, finite sparse stiffness and binary64 loads, the
    subtraction sequence for every affected row is unchanged. Keep the
    original column route for unusual representations and signed-zero loads.
    """
    rhs = force.copy()
    active = [(dof, val) for dof, val in prescribed.items() if val != 0.0]
    if not active:
        return rhs
    if (
        len(active) >= 16
        and getattr(stiffness, 'format', None) == 'csr'
        and stiffness.has_canonical_format
        and stiffness.dtype == np.dtype(np.float64)
        and rhs.dtype == np.dtype(np.float64)
        and np.isfinite(stiffness.data).all()
        and np.isfinite(rhs).all()
        and not np.any((rhs == 0) & np.signbit(rhs))
        and all(type(val) in (float, np.float64) and np.isfinite(val) for _, val in active)
    ):
        # Under round-to-nearest, implicit zero subtraction cannot alter
        # a normal finite value or positive zero. Gradual underflow preserves
        # this invariant automatically for finite binary64 subtraction.
        # Some BLAS/native runtimes enable FTZ/DAZ, notably on Windows.
        # In that mode check stored bits, not float comparisons (which may
        # themselves flush subnormals); abandon the sparse route if an
        # exceptional intermediate could be changed by a skipped zero.
        from fibernet.sim._roundoff import _require_gradual_underflow
        one = np.float64(1.0)
        eps = np.float64(np.finfo(np.float64).eps)
        nearest = (np.add(one, eps / 2) == one
                   and np.subtract(one, eps / 4) == one)
        try:
            _require_gradual_underflow()
            gradual = True
        except ArithmeticError:
            gradual = False

        def normal_or_positive_zero(values):
            bits = values.view(np.uint64)
            exponent = bits & np.uint64(0x7ff0000000000000)
            return (not np.any((exponent == 0) & (bits != 0))
                    and not np.any(exponent == np.uint64(0x7ff0000000000000)))

        # Dense sparse-to-array conversion accumulates entries into zero
        # storage. With FTZ (even without DAZ), that can flush a stored
        # subnormal coefficient before multiplication; reading CSC data
        # directly would not. Require ordinary coefficient bits as well.
        if nearest and (gradual or (normal_or_positive_zero(rhs)
                                    and normal_or_positive_zero(stiffness.data))):
            columns = stiffness.tocsc()
            for dof, val in active:
                start, stop = columns.indptr[dof:dof + 2]
                rows = columns.indices[start:stop]
                if gradual:
                    rhs[rows] -= columns.data[start:stop] * val
                else:
                    updated = rhs[rows] - columns.data[start:stop] * val
                    if not normal_or_positive_zero(updated):
                        # Recompute from the original load, before any
                        # skipped implicit operations could affect a sign.
                        rhs = force.copy()
                        break
                    rhs[rows] = updated
            else:
                return rhs
    # Preserve the legacy ordering/IEEE special-value behavior outside the
    # fast path; do not silently alter existing admitted raw inputs.
    for dof, val in active:
        rhs -= stiffness[:, dof].toarray().flatten() * val
    return rhs


def _reject_missing(value, name):
    """Never expose masked backing values through ndarray coercion."""
    if np.ma.isMaskedArray(value):
        if np.ma.getmaskarray(value).any():
            raise ValueError(f'{name} must not contain masked values')
    elif isinstance(value, (tuple, list)):
        for component in value:
            _reject_missing(component, name)


def _beam_array(value, name):
    _reject_missing(value, name)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a real numeric array') from exc
    if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ValueError(f'{name} must contain finite real, non-boolean values')
    return array


def _beam_float_array(value, name, *, exact=False):
    array = _beam_array(value, name)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        out = array.astype(np.float64, copy=False)
        # Comparing an integer directly to a float64 promotes the integer,
        # hiding rounded values above 2**53. Round trip in the original dtype.
        if exact and not np.array_equal(out.astype(array.dtype, copy=False), array):
            raise ValueError(f'{name} cannot be represented exactly in float64')
    if not np.isfinite(out).all() or np.any((out == 0) & (array != 0)):
        raise ValueError(f'{name} must be finite and representable in float64')
    # A heterogeneous Python sequence can already lose an integer during
    # np.asarray promotion. Inspect the original scalars only in that case,
    # and avoid object boxing for ordinary arrays or safely sized values.
    if (exact and isinstance(value, (tuple, list)) and array.dtype.kind == 'f'
            and np.any(np.abs(out) >= 2**53)):
        for original, converted in zip(np.asarray(value, dtype=object).flat, out.flat):
            if isinstance(original, Integral) and int(original) != int(converted):
                raise ValueError(f'{name} cannot be represented exactly in float64')
    return out


def _beam_positions(node_pos, dim):
    positions = _beam_float_array(node_pos, 'node_pos', exact=True)
    if positions.ndim != 2 or positions.shape[1] != dim:
        raise ValueError(f'node_pos must have shape (n_nodes, {dim})')
    return positions


def _beam_edges(edge_index, n_nodes, dim):
    edges = _beam_array(edge_index, 'edge_index')
    if edges.ndim != 2 or edges.shape[0] != 2:
        if dim == 3:
            raise ValueError('3-D beam FEM requires two-endpoint beam edges with edge_index '
                             'shape (2, M); it does not accept tetrahedral connectivity.')
        raise ValueError('2-D beam FEM requires edge_index shape (2, M)')
    if (edges.dtype.kind == 'f' and np.any(edges != np.trunc(edges))) or (
            np.any(edges < 0) or np.any(edges >= n_nodes)):
        raise ValueError('edge_index must contain integer input-row indices within node_pos')
    return edges.astype(np.intp, copy=False)


def _beam_radii(radii, n_edges):
    radii = _beam_array(radii, 'beam radius array')
    if radii.shape != (n_edges,):
        raise ValueError('beam radii must have one value per input edge')
    return radii


def _beam_prescribed_rows(prescribed_disp, dim):
    """Keep the existing bounded prefix contract, validating before assembly."""
    from itertools import islice
    width = 2 if dim == 2 else 6
    rows = []
    for node, disp in prescribed_disp.items():
        _reject_missing(disp, 'prescribed_disp')
        try:
            values = tuple(islice(disp, width + 1))
        except TypeError as exc:
            raise ValueError('prescribed_disp must contain iterable nodal components') from exc
        if dim == 2 and len(values) != width:
            raise ValueError(f'2-D FEM prescribed_disp for node row {node} must contain two components')
        if len(values) > width:
            raise ValueError(f'3-D FEM prescribed_disp for node row {node} must contain at most six components')
        checked = []
        for value in values:
            component = _beam_float_array(value, 'prescribed_disp')
            if component.ndim != 0:
                raise ValueError('prescribed_disp must contain scalar nodal components')
            checked.append(float(component))
        rows.append((node, tuple(checked)))
    return rows


def _beam_resultant_contract(dimension, status='available'):
    """Return fresh component metadata for the known beam producer layout.

    Availability is not an accuracy, equilibrium or unit-system assertion.
    The caller supplies the producer dimension; array width is not evidence.
    """
    if dimension not in (2, 3):
        raise ValueError('beam resultant dimension must be 2 or 3')
    components = [{'name': 'axial_N', 'quantity_kind': 'force', 'status': status}]
    if dimension == 2:
        components.extend([
            {'name': 'shear_V', 'quantity_kind': 'force', 'status': status},
            {'name': 'mean_bending_moment', 'quantity_kind': 'moment',
             'status': status, 'definition': '(M_i + M_j) / 2'},
        ])
    else:
        components.extend([
            {'name': name, 'quantity_kind': 'force', 'status': 'unavailable',
             'reason': 'not_recovered_by_3d_solver'}
            for name in ('shear_V_y', 'shear_V_z')
        ])
    return {
        'schema_version': 1, 'dimension': dimension, 'components': components,
        'unit_system': 'not_declared',
    }


class BeamFrameFEM:
    """Beam frames with welded joints: 2-D incremental geometry, 3-D linear only.

    The uniform isotropic material requires finite real scalars ``E > 0`` and
    ``-1 < nu < 0.5``; booleans are not material values. The derived shear
    modulus must also be finite and positive. Graph Material does not override
    these explicit constructor parameters in the default uniform mode. Linear
    raw solves accept edge_materials; stretch_test can explicitly select the
    graph's materials. Neither mode infers or converts units.
    """
    
    def __init__(self, E: float = 1e9, nu: float = 0.3):
        def finite_real(value):
            if (isinstance(value, (bool, np.bool_, np.timedelta64)) or
                    not isinstance(value, (int, float, np.integer, np.floating))):
                return False
            try:
                return bool(np.isfinite(float(value)))
            except (TypeError, ValueError, OverflowError):
                return False

        if not finite_real(E) or E <= 0:
            raise ValueError('E must be a finite positive real scalar, not bool')
        if not finite_real(nu) or not -1 < nu < 0.5:
            raise ValueError('nu must be a finite real scalar in (-1, 0.5), not bool')
        with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
            G = E / (2 * (1 + nu))
        if not finite_real(G) or G <= 0:
            raise ValueError('E and nu must produce a finite positive shear modulus')
        self.E = E
        self.nu = nu
        self.G = G

    @staticmethod
    def _snapshot_edge_materials(edge_materials, n_edges):
        """Validate all original rows, then detach the isotropic E/nu/G values."""
        if edge_materials is None:
            return None
        from fibernet.core.material import Material
        try:
            materials = list(edge_materials)
        except TypeError as exc:
            raise ValueError('edge_materials must contain one Material per input edge row') from exc
        if len(materials) != n_edges:
            raise ValueError('edge_materials must contain one Material per input edge row')
        snapshot = []
        for row, material in enumerate(materials):
            try:
                if type(material) is not Material:
                    raise ValueError('requires a Material, not a missing or custom constitutive object')
                if material.stiffness_tensor is not None:
                    raise ValueError('anisotropic stiffness_tensor is unsupported')
                law = BeamFrameFEM(E=material.youngs_modulus, nu=material.poissons_ratio)
                # The working matrix is float64. Check its represented values,
                # including a longdouble input that underflows on conversion.
                law = BeamFrameFEM(E=float(law.E), nu=float(law.nu))
                if material.shear_modulus is not None:
                    supplied = material.shear_modulus
                    if (isinstance(supplied, (bool, np.bool_, np.timedelta64))
                            or not isinstance(supplied, (int, float, np.integer, np.floating))
                            or not np.isfinite(float(supplied)) or float(supplied) <= 0):
                        raise ValueError('shear_modulus must be a finite positive real scalar, not bool')
                    supplied = float(supplied)
                    if not np.isclose(supplied, law.G, rtol=1e-6, atol=0.0):
                        raise ValueError('shear_modulus must agree with E / (2 * (1 + nu))')
                snapshot.append(Material(youngs_modulus=law.E,
                                         poissons_ratio=law.nu, shear_modulus=law.G))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f'FEM material input edge row {row}: {exc}') from exc
        return tuple(snapshot)

    @staticmethod
    def _edge_material_record(materials, edge_list):
        if materials is None:
            return {}
        selected = [materials[int(row)] for row in edge_list]
        return {'material_contract': {
            'schema_version': 1, 'model': 'isotropic_linear_elastic',
            'source': 'edge_materials', 'unit_system': 'not_declared',
            'input_edge_rows': [int(row) for row in edge_list],
            'youngs_modulus': [m.youngs_modulus for m in selected],
            'poissons_ratio': [m.poissons_ratio for m in selected],
            'shear_modulus': [m.shear_modulus for m in selected],
            'shear_modulus_rule': 'E / (2 * (1 + nu))',
        }}

    @staticmethod
    def _copy_material_record(record, edge_list):
        """Admit and detach the producer's selected-row material snapshot."""
        if (not isinstance(record, dict) or type(record.get('schema_version')) is not int
                or record['schema_version'] != 1
                or record.get('model') != 'isotropic_linear_elastic'
                or record.get('source') not in ('edge_materials', 'graph')
                or record.get('unit_system') not in ('not_declared', 'SI')
                or record.get('shear_modulus_rule') != 'E / (2 * (1 + nu))'):
            raise ValueError('invalid FEM material_contract')
        rows = record.get('input_edge_rows')
        selected = np.asarray(edge_list)
        if (not isinstance(rows, list) or any(type(row) is not int or row < 0 for row in rows)
                or len(set(rows)) != len(rows)
                or selected.ndim != 1 or selected.dtype.kind not in 'iu'
                or any(isinstance(row, (bool, np.bool_)) for row in edge_list)
                or rows != list(edge_list)):
            raise ValueError('material_contract input_edge_rows must match edge_list')
        values = []
        for name in ('youngs_modulus', 'poissons_ratio', 'shear_modulus'):
            column = record.get(name)
            if not isinstance(column, list) or len(column) != len(rows):
                raise ValueError('material_contract values must match selected edge rows')
            values.append(column)
        from fibernet.core.material import Material
        if any(value is None for column in values for value in column):
            raise ValueError('material_contract requires effective E, nu and G values')
        materials = [Material(youngs_modulus=E, poissons_ratio=nu, shear_modulus=G)
                     for E, nu, G in zip(*values)]
        materials = BeamFrameFEM._snapshot_edge_materials(materials, len(rows))
        result = BeamFrameFEM._edge_material_record(materials, range(len(rows)))['material_contract']
        result.update(input_edge_rows=rows.copy(), source=record['source'],
                      unit_system=record['unit_system'])
        return result

    def history(self, graph, *, material, times, constraints, loads=None,
                length_unit, initial_state=None):
        """Quasistatic 2-D viscoelastic response through the existing frame.

        Use one LinearViscoelasticMaterial or a complete stable edge ID
        dictionary. Neither uses static moduli. times[0] is the unloaded
        initial time, or the supplied committed state time.
        Histories map stable node IDs to (len(times),3) endpoint samples.
        Loads are Fx/Fy/Mz in N/N/N m. Constraint samples are ux/uy/rz in
        m/m/rad; None means free and zero means constrained to zero. The mask
        is constant in time. Graph positions and radii use length_unit.

        Returns separate losses and a detached final_state. Mapped laws
        continue in memory only; single-law JSON is unchanged. No inputs are
        mutated. Curved members, 3-D, mechanisms and nonfinite results fail.
        """
        from fibernet.sim._viscoelastic_fem import solve_history
        return solve_history(self, graph, material=material, times=times,
                             constraints=constraints, loads=loads,
                             length_unit=length_unit, initial_state=initial_state)
    
    @staticmethod
    def section_properties(r: float) -> Dict[str, float]:
        """Circular section from a finite positive real radius.

        Section arithmetic uses float64, like the assembled stiffness. Reject
        unrepresentable sections rather than emitting zero or infinite moments
        of area. The original radius object is retained in the returned record.
        """
        if (isinstance(r, (bool, np.bool_, np.timedelta64)) or
                not isinstance(r, (int, float, np.integer, np.floating))):
            raise ValueError('beam radius must be a finite positive real scalar, not bool')
        try:
            radius = float(r)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('beam radius must be a finite positive real scalar') from exc
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('beam radius must be a finite positive real scalar')
        try:
            A = np.pi * radius**2
            I = (np.pi / 4) * radius**4
            J = (np.pi / 2) * radius**4
        except OverflowError as exc:
            raise ValueError('beam radius produces unrepresentable section properties') from exc
        if not all(np.isfinite(value) and value > 0 for value in (A, I, J)):
            raise ValueError('beam radius produces unrepresentable section properties')
        return {'A': A, 'I': I, 'J': J, 'r': r}
    
    @staticmethod
    def _validate_nodes(n_nodes, fixed_nodes, prescribed_disp):
        """Require integral input-row indices, excluding booleans, within range.

        Python and NumPy integers are accepted. Floats and coercible strings
        are rejected rather than truncated; these are row indices, not stable
        StructureGraph node IDs. Empty constraint collections remain valid.
        """
        bad_fixed = [n for n in fixed_nodes if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
                     or int(n) < 0 or int(n) >= n_nodes]
        if bad_fixed:
            raise ValueError(
                f"fixed_nodes contains invalid indices {bad_fixed} "
                f"(n_nodes={n_nodes}, valid range: 0..{n_nodes-1})"
            )
        bad_prescribed = [n for n in prescribed_disp if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral)
                     or int(n) < 0 or int(n) >= n_nodes]
        if bad_prescribed:
            raise ValueError(
                f"prescribed_disp contains invalid node indices {bad_prescribed} "
                f"(n_nodes={n_nodes}, valid range: 0..{n_nodes-1})"
            )

    @staticmethod
    def _validate_force_shape(forces, n_nodes, dim):
        """Reject omitted or extra load components before stiffness assembly."""
        expected_shape = (n_nodes, dim)
        actual_shape = getattr(forces, 'shape', None)
        if actual_shape != expected_shape:
            raise ValueError(
                f"forces must have shape {expected_shape}: one row per node "
                f"and {dim} translational force components; got {actual_shape}. "
                "Rotational columns for applied moments are not supported in forces. "
                "Use forces=None for zero loads."
            )

    @staticmethod
    def _linear_beam_energy(K, u, dimension):
        """Snapshot the assembled physical quadratic form, not load work.

        K excludes the numerical diagonal used in the solve. Availability is
        not an equilibrium, conditioning or model-validity certificate. Keep
        invalid numerical outcomes explicit rather than clipping them to zero.
        """
        with np.errstate(over='ignore', invalid='ignore'):
            value = float(0.5 * np.dot(u, K @ u))
        record = {
            'schema_version': 1, 'model': 'linear_beam_frame',
            'dimension': dimension, 'status': 'available',
            'strain_energy': value,
            'definition': '0.5 * u.T @ K_physical @ u',
            'included_terms': ['axial', 'bending'] + (['torsion'] if dimension == 3 else []),
            'excluded_terms': ['numerical_regularization'],
            'unit_system': 'not_declared',
        }
        if not np.isfinite(value) or value < 0:
            record.update(
                status='unavailable', strain_energy=None,
                reason=('nonfinite_quadratic_form' if not np.isfinite(value)
                        else 'negative_quadratic_form'))
        return record

    @staticmethod
    def _copy_beam_energy(record, dimension):
        """Validate and detach an explicit producer snapshot; never infer one."""
        from copy import deepcopy
        from math import isfinite
        record = deepcopy(record)

        def invalid():
            raise ValueError('beam_energy requires a valid dimension-matched v1 producer record')

        common = {'schema_version', 'model', 'dimension', 'status',
                  'strain_energy', 'unit_system'}
        if (not isinstance(record, dict) or type(record.get('schema_version')) is not int
                or record['schema_version'] != 1 or type(record.get('dimension')) is not int
                or record['dimension'] != dimension
                or any(type(record.get(key)) is not str
                       for key in ('model', 'status', 'unit_system'))
                or record.get('unit_system') not in ('not_declared', 'SI')):
            invalid()
        if 'reason' in record and type(record['reason']) is not str:
            invalid()
        if record.get('model') == 'incremental_updated_geometry_linear_solves':
            if (set(record) != common | {'reason'} or dimension != 2
                    or record.get('status') != 'unavailable'
                    or record.get('strain_energy', object()) is not None
                    or record.get('reason') != 'final_nonlinear_energy_not_recovered'
                    or record['unit_system'] != 'not_declared'):
                invalid()
            return record
        keys = common | {'definition', 'included_terms', 'excluded_terms'}
        if (record.get('model') != 'linear_beam_frame'
                or type(record.get('definition')) is not str
                or record.get('definition') != '0.5 * u.T @ K_physical @ u'
                or any(type(record.get(key)) is not list
                       or any(type(term) is not str for term in record[key])
                       for key in ('included_terms', 'excluded_terms'))
                or record.get('included_terms') != ['axial', 'bending'] + (
                    ['torsion'] if dimension == 3 else [])
                or record.get('excluded_terms') != ['numerical_regularization']):
            invalid()
        if record.get('status') == 'available':
            value = record.get('strain_energy')
            if set(record) != keys or type(value) not in (int, float):
                invalid()
            try:
                value = float(value)
            except (OverflowError, TypeError, ValueError):
                invalid()
            if not isfinite(value) or value < 0:
                invalid()
            record['strain_energy'] = value
        elif record.get('status') == 'unavailable':
            if (set(record) != keys | {'reason'}
                    or record.get('strain_energy', object()) is not None
                    or record.get('reason') not in (
                        'nonfinite_quadratic_form', 'negative_quadratic_form')):
                invalid()
        else:
            invalid()
        return record

    @staticmethod
    def _linear_numerical_diagnostics(reactions, free_dofs, damping):
        """Copy physical free-DOF residuals; this is not a stability verdict."""
        if np.ndim(reactions) != 2 or reactions.shape[1] not in (3, 6):
            raise ValueError('numerical_diagnostics requires 3 or 6 DOFs per node')
        components = ('ux', 'uy', 'rz') if reactions.shape[1] == 3 else (
            'ux', 'uy', 'uz', 'rx', 'ry', 'rz')
        ndof = len(components)
        coefficient = float(damping)
        regularization = {
            'status': 'available', 'method': 'diagonal_identity',
            'coefficient': coefficient,
            'interpretation': 'numerical_not_physical_support',
        }
        if np.isfinite(coefficient) and coefficient > 0.:
            regularization['solution_scope'] = 'perturbed_diagnostic_only'
        if not np.isfinite(coefficient):
            regularization.update(
                status='unavailable', coefficient=None,
                reason='nonfinite_regularization_coefficient')
        values = np.asarray(reactions).ravel()[free_dofs]
        residual = {
            'status': 'available',
            'definition': 'K_physical_u_minus_applied_load',
            'index_kind': 'input_node_row',
            'node_rows': [int(dof // ndof) for dof in free_dofs],
            'dof_components': [components[int(dof % ndof)] for dof in free_dofs],
            'values': [float(value) for value in values],
        }
        if not np.isfinite(values).all():
            residual.update(status='unavailable', values=None,
                            reason='nonfinite_recovered_residual')
        return {
            'schema_version': 1, 'model': 'linear_beam_frame',
            'regularization': regularization,
            'physical_free_residual': residual,
            'physical_equilibrium': 'not_evaluated',
            'load_compatibility': 'not_evaluated',
            'solution_uniqueness': 'not_evaluated',
        }

    @staticmethod
    def _copy_numerical_diagnostics(diagnostics, n_nodes, ndof, node_ids=None):
        """Validate v1 metadata and, when mapped, replace row indices with IDs."""
        from copy import deepcopy
        import json

        def invalid(message):
            raise ValueError(f"numerical_diagnostics {message}")

        def finite_number(value):
            return (not isinstance(value, (bool, np.bool_))
                    and isinstance(value, (int, float, np.integer, np.floating))
                    and np.isfinite(value))

        if ndof not in (3, 6):
            invalid('requires 3 or 6 DOFs per node')
        diagnostic = deepcopy(diagnostics)
        if (not isinstance(diagnostic, dict)
                or type(diagnostic.get('schema_version')) is not int
                or diagnostic['schema_version'] != 1):
            invalid('requires schema_version 1')
        for name in ('physical_equilibrium', 'load_compatibility', 'solution_uniqueness'):
            if diagnostic.get(name) != 'not_evaluated':
                invalid(f'{name} must remain not_evaluated')
        regularization = diagnostic.get('regularization')
        if (not isinstance(regularization, dict)
                or regularization.get('method') != 'diagonal_identity'
                or regularization.get('interpretation') != 'numerical_not_physical_support'):
            invalid('requires diagonal_identity regularization metadata')
        if regularization.get('status') == 'available':
            if not finite_number(regularization.get('coefficient')) or 'reason' in regularization:
                invalid('available regularization requires a finite coefficient and no reason')
        elif regularization.get('status') == 'unavailable':
            if (regularization.get('coefficient', object()) is not None
                    or regularization.get('reason') != 'nonfinite_regularization_coefficient'):
                invalid('unavailable regularization requires null coefficient and its reason')
        else:
            invalid('has an invalid regularization status')
        residual = diagnostic.get('physical_free_residual')
        if (not isinstance(residual, dict)
                or residual.get('definition') != 'K_physical_u_minus_applied_load'):
            invalid('requires the physical free residual definition')
        nonlinear = diagnostic.get('model') == 'incremental_updated_geometry_linear_solves'
        if nonlinear:
            if (residual.get('status') != 'unavailable'
                    or residual.get('reason') != 'final_nonlinear_equilibrium_residual_not_recovered'
                    or residual.get('values', object()) is not None
                    or any(key in residual for key in ('index_kind', 'node_rows', 'node_ids', 'dof_components'))
                    or regularization.get('scope') != 'inner_linear_solves'):
                invalid('final nonlinear residual must be unavailable without increment indices')
        else:
            if (diagnostic.get('model') != 'linear_beam_frame'
                    or residual.get('index_kind') != 'input_node_row'
                    or 'node_ids' in residual):
                invalid('linear raw residuals require input_node_row indices')
            rows = residual.get('node_rows')
            components = residual.get('dof_components')
            allowed = ('ux', 'uy', 'rz') if ndof == 3 else ('ux', 'uy', 'uz', 'rx', 'ry', 'rz')
            if (not isinstance(rows, list) or not isinstance(components, list)
                    or len(rows) != len(components)
                    or any(type(row) is not int or row < 0 or row >= n_nodes for row in rows)
                    or any(type(component) is not str or component not in allowed
                           for component in components)):
                invalid('row/component arrays must have equal lengths and valid input DOFs')
            if len(set(zip(rows, components))) != len(rows):
                invalid('free DOF records must not contain duplicate row/component pairs')
            if residual.get('status') == 'available':
                values = residual.get('values')
                if (not isinstance(values, list) or len(values) != len(rows)
                        or not all(finite_number(value) for value in values)
                        or 'reason' in residual):
                    invalid('available residual requires equally sized finite values and no reason')
            elif residual.get('status') == 'unavailable':
                if (residual.get('values', object()) is not None
                        or residual.get('reason') != 'nonfinite_recovered_residual'):
                    invalid('unavailable residual requires null values and its reason')
            else:
                invalid('has an invalid physical residual status')
            if node_ids is not None:
                if (len(node_ids) != n_nodes or len(set(node_ids)) != n_nodes
                        or any(isinstance(nid, (bool, np.bool_))
                               or not isinstance(nid, (int, np.integer)) or nid < 0
                               for nid in node_ids)):
                    invalid('resolved node map must cover all input node rows')
                residual['node_ids'] = [int(node_ids[row]) for row in rows]
                del residual['node_rows']
                residual['index_kind'] = 'stable_node_id'
        try:
            json.dumps(diagnostic, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('numerical_diagnostics must contain JSON-native finite values or null') from exc
        return diagnostic

    def _deduplicate_edges(self, edge_index: np.ndarray) -> np.ndarray:
        seen = set()
        unique = []
        for e in range(edge_index.shape[1]):
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            key = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return np.array(unique)
    
    def build_stiffness_2d(self, edge_index, node_pos, radii, deduplicate=False,
                           *, edge_materials=None):
        node_pos = _beam_positions(node_pos, 2)
        edge_index = _beam_edges(edge_index, len(node_pos), 2)
        radii = _beam_radii(radii, edge_index.shape[1])
        materials = self._snapshot_edge_materials(edge_materials, edge_index.shape[1])
        if deduplicate:
            edge_list = self._deduplicate_edges(edge_index)
        else:
            edge_list = np.arange(edge_index.shape[1])
        
        n_nodes = node_pos.shape[0]
        n_dof = 3 * n_nodes
        rows, cols, vals = [], [], []
        
        for e in edge_list:
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            r = radii[e]
            dx = node_pos[j, 0] - node_pos[i, 0]
            dy = node_pos[j, 1] - node_pos[i, 1]
            L = np.sqrt(dx**2 + dy**2)
            if not np.isfinite(L):
                raise ValueError('nonfinite 2-D beam length during stiffness assembly')
            if L < 1e-12:
                continue
            cx, cy = dx / L, dy / L
            props = self.section_properties(r)
            A, I = props['A'], props['I']
            E = self.E if materials is None else materials[e].youngs_modulus
            L2, L3 = L**2, L**3
            
            k_local = np.array([
                [E*A/L, 0, 0, -E*A/L, 0, 0],
                [0, 12*E*I/L3, 6*E*I/L2, 0, -12*E*I/L3, 6*E*I/L2],
                [0, 6*E*I/L2, 4*E*I/L, 0, -6*E*I/L2, 2*E*I/L],
                [-E*A/L, 0, 0, E*A/L, 0, 0],
                [0, -12*E*I/L3, -6*E*I/L2, 0, 12*E*I/L3, -6*E*I/L2],
                [0, 6*E*I/L2, 2*E*I/L, 0, -6*E*I/L2, 4*E*I/L]
            ])
            if not np.isfinite(k_local).all():
                raise ValueError('nonfinite 2-D local beam stiffness; check material and geometry scales')
            
            T = np.array([
                [cx, cy, 0, 0, 0, 0],
                [-cy, cx, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, cx, cy, 0],
                [0, 0, 0, -cy, cx, 0],
                [0, 0, 0, 0, 0, 1]
            ])
            
            k_global = T.T @ k_local @ T
            if not np.isfinite(k_global).all():
                raise ValueError('nonfinite 2-D transformed beam stiffness; check material and geometry scales')
            dofs = [3*i, 3*i+1, 3*i+2, 3*j, 3*j+1, 3*j+2]
            
            for a in range(6):
                for b in range(6):
                    if abs(k_global[a, b]) > 0:
                        rows.append(dofs[a])
                        cols.append(dofs[b])
                        vals.append(k_global[a, b])
        
        K = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)).tocsr()
        if not np.isfinite(K.data).all():
            raise ValueError('nonfinite assembled 2-D stiffness; check material and geometry scales')
        return K, edge_list
    
    @staticmethod
    def _hermite_endpoint_curvatures(length, transverse_dofs):
        """Return v'' at x=0,L for Hermite DOFs [v_i, v'_i, v_j, v'_j]."""
        L = length
        second_derivatives = np.array([
            [-6/L**2, -4/L, 6/L**2, -2/L],
            [6/L**2, 2/L, -6/L**2, 4/L],
        ])
        return second_derivatives @ transverse_dofs

    def _compute_element_stress_2d(self, node_pos, u, edge_index, edge_list, radii,
                                 *, axial_eigenstrain=None, edge_materials=None):
        """Recover linear stresses from cubic Hermite curvature.

        The scalar convention M=-EI*v'' gives M_i=q_local[2],
        M_j=-q_local[5], and V=(M_j-M_i)/L=-q_local[1]=q_local[4].
        Thus the endpoint energy-gradient vectors are (-N,-V,M_i) and
        (N,V,-M_j); reported endpoint moments are not both nodal moments.
        """
        materials = self._snapshot_edge_materials(edge_materials, edge_index.shape[1])
        if axial_eigenstrain is not None:
            axial_eigenstrain = np.asarray(axial_eigenstrain, dtype=float)
            if (axial_eigenstrain.shape != (edge_index.shape[1],)
                    or not np.isfinite(axial_eigenstrain).all()):
                raise ValueError('axial_eigenstrain requires finite original input edge rows')
        n_edges = len(edge_list)
        sigma_axial = np.zeros(n_edges)
        sigma_bending = np.zeros(n_edges)
        moments = np.zeros((n_edges, 2))
        edge_forces = np.zeros((n_edges, 3))  # [axial_N, shear_V, moment_avg]
        
        for idx, e in enumerate(edge_list):
            E = self.E if materials is None else materials[e].youngs_modulus
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            r = radii[e]
            
            dx = node_pos[j, 0] - node_pos[i, 0]
            dy = node_pos[j, 1] - node_pos[i, 1]
            L = np.sqrt(dx**2 + dy**2)
            if L < 1e-12:
                continue
            
            cx, cy = dx / L, dy / L
            props = self.section_properties(r)
            A, I_val = props['A'], props['I']
            
            # Transform to local frame
            ui_local = np.array([cx*u[i,0]+cy*u[i,1], -cy*u[i,0]+cx*u[i,1], u[i,2]])
            uj_local = np.array([cx*u[j,0]+cy*u[j,1], -cy*u[j,0]+cx*u[j,1], u[j,2]])
            
            v_i, th_i = ui_local[1], ui_local[2]
            v_j, th_j = uj_local[1], uj_local[2]
            
            # Axial strain and stress
            eps_axial = (uj_local[0] - ui_local[0]) / L
            if axial_eigenstrain is not None:
                eps_axial = eps_axial - axial_eigenstrain[e]
            sigma_axial[idx] = E * eps_axial
            
            # Rotational DOFs are the transverse slopes in the local plane.
            d_trans = np.array([v_i, th_i, v_j, th_j])
            curvature = self._hermite_endpoint_curvatures(L, d_trans)
            M_i, M_j = -E * I_val * curvature

            moments[idx] = [M_i, M_j]
            
            # Bending stress at outer fiber
            c = r
            sigma_b_i = abs(M_i) * c / I_val
            sigma_b_j = abs(M_j) * c / I_val
            sigma_bending[idx] = max(sigma_b_i, sigma_b_j)
            
            # Axial force and shear
            N = E * A * eps_axial
            # Shear from V = dM/dx ≈ (M_j - M_i) / L
            V = (M_j - M_i) / L
            edge_forces[idx] = [N, V, (M_i + M_j) / 2]
        
        sigma_total = np.abs(sigma_axial) + sigma_bending
        return sigma_axial, sigma_bending, sigma_total, moments, edge_forces
    
    def solve_2d(self, edge_index, node_pos, radii,
                 forces=None, fixed_nodes=None,
                 prescribed_disp=None,
                 damping=0.0, deduplicate=False, *, edge_materials=None):
        """Solve 2D beam frame with force and/or displacement BCs.

        edge_forces columns are [axial_N, shear_V, mean_bending_moment];
        the third is (M_i + M_j) / 2, not a force or endpoint moment.
        beam_resultant_contract describes their quantity kinds and availability.
        beam_energy snapshots the full physical quadratic strain energy,
        including bending and excluding the numerical regularization diagonal.
        It does not change the converted SimResult.energy axial proxy.

        forces: None (zero loads), or an exact (n_nodes, 2) array [Fx, Fy].
        Applied nodal moments are unsupported; extra columns raise ValueError.
        The default damping=0 uses physical stiffness; explicit positive damping
        gives artificial diagonal stiffness for raw research diagnostics only.

        edge_materials: optional Material sequence in original input edge-row
        order, before deduplication. Overrides constructor E/nu for this solve.
        Only isotropic linear elasticity is consumed; no density, strengths,
        thermal or interface law. Coordinates/radii and moduli must use a
        consistent unit system supplied by the caller. No conversion is done.
        
        Returns dict with:
            u: (n_nodes, 3) [ux, uy, theta]
            sigma_axial, sigma_bending, sigma_total: per-edge stresses
            moments: (n_edges, 2) bending moments at ends
            node_stress: (n_nodes,) max stress at each node
            reactions: (n_nodes, 3) reaction forces/moments
        """
        # A tensor can only exist after its owner has imported Torch.
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.numpy()
        if torch is not None and isinstance(node_pos, torch.Tensor):
            node_pos = node_pos.numpy()
        if torch is not None and isinstance(radii, torch.Tensor):
            radii = radii.numpy()
        if torch is not None and isinstance(forces, torch.Tensor):
            forces = forces.numpy()
        
        node_pos = _beam_positions(node_pos, 2)
        edge_index = _beam_edges(edge_index, len(node_pos), 2)
        radii = _beam_radii(radii, edge_index.shape[1])
        if fixed_nodes is None:
            fixed_nodes = []
        if prescribed_disp is None:
            prescribed_disp = {}
        if forces is None:
            forces = np.zeros((node_pos.shape[0], 2))

        validate_prepared_rows(forces, node_pos)
        self._validate_force_shape(forces, node_pos.shape[0], 2)
        forces = _beam_float_array(forces, 'forces')
        self._validate_nodes(node_pos.shape[0], fixed_nodes, prescribed_disp)
        prescribed_rows = _beam_prescribed_rows(prescribed_disp, 2)
        
        materials = self._snapshot_edge_materials(edge_materials, edge_index.shape[1])
        material_kwargs = {} if materials is None else {'edge_materials': materials}
        K, edge_list = self.build_stiffness_2d(
            edge_index, node_pos, radii, deduplicate, **material_kwargs)
        n_nodes = node_pos.shape[0]
        n_dof = 3 * n_nodes
        
        f_global = np.zeros(n_dof)
        f_global[0::3] = forces[:, 0]
        f_global[1::3] = forces[:, 1]
        
        fixed_dofs = set()
        prescribed_dof_values = {}
        
        for node in fixed_nodes:
            for k in range(3):
                dof = 3 * int(node) + k
                fixed_dofs.add(dof)
                prescribed_dof_values[dof] = 0.0
        
        for node, (ux, uy) in prescribed_rows:
            dof_x = 3 * int(node)
            dof_y = 3 * int(node) + 1
            fixed_dofs.add(dof_x)
            fixed_dofs.add(dof_y)
            prescribed_dof_values[dof_x] = ux
            prescribed_dof_values[dof_y] = uy
        
        fixed_dofs = np.array(sorted(fixed_dofs), dtype=np.intp)
        free_dofs = np.setdiff1d(np.arange(n_dof), fixed_dofs)
        _require_supported_frame(node_pos, edge_index, edge_list, fixed_dofs)
        u_full = _solve_verified_linear(K, f_global, prescribed_dof_values,
                                        fixed_dofs, free_dofs, damping, ndof=3)
        
        u = u_full.reshape(n_nodes, 3)
        
        # Compute stresses with corrected formula
        sigma_axial, sigma_bending, sigma_total, moments, edge_forces = \
            self._compute_element_stress_2d(
                node_pos, u, edge_index, edge_list, radii, **material_kwargs)
        
        # Per-node max stress
        node_stress = np.zeros(n_nodes)
        node_moment = np.zeros(n_nodes)
        for idx, e in enumerate(edge_list):
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            node_stress[i] = max(node_stress[i], sigma_total[idx])
            node_stress[j] = max(node_stress[j], sigma_total[idx])
            node_moment[i] = max(node_moment[i], abs(moments[idx, 0]))
            node_moment[j] = max(node_moment[j], abs(moments[idx, 1]))
        
        # Reactions
        reactions = (K @ u_full - f_global).reshape(n_nodes, 3)
        if not all(np.isfinite(field).all() for field in
                   (sigma_axial, sigma_bending, sigma_total, moments, edge_forces, reactions)):
            raise ValueError('nonfinite physical frame quantities')
        
        return {
            'u': u, 'sigma_axial': sigma_axial, 'sigma_bending': sigma_bending,
            'sigma_total': sigma_total, 'moments': moments,
            'edge_forces': edge_forces, 'node_stress': node_stress,
            'beam_resultant_contract': _beam_resultant_contract(2),
            'node_moment': node_moment, 'reactions': reactions,
            'edge_list': edge_list, 'K': K,
            'n_nodes': n_nodes, 'n_edges': len(edge_list),
            'reference_geometry_digest': reference_digest(node_pos, np.asarray(edge_index)[:, edge_list].T),
            'beam_energy': self._linear_beam_energy(K, u_full, 2),
            **self._edge_material_record(materials, edge_list),
            'numerical_diagnostics': self._linear_numerical_diagnostics(
                reactions, free_dofs, damping),
        }
    
    def solve_2d_nonlinear(self, edge_index, node_pos, radii,
                           prescribed_disp, fixed_nodes=None,
                           forces=None, n_steps=10, tol=1e-6, max_iter=20,
                           damping=1e-6, deduplicate=False, *, allow_unverified=False):
        """Incremental updated-geometry linear solves (equilibrium unverified).

        Final stress/resultant recovery is a linear-reference approximation.
        Final K, reactions and node_moment are unavailable, not physical zeros.
        
        For each increment:
          1. Apply fraction of total prescribed displacement
          2. Solve linear system at current configuration
          3. Update node positions
          4. Repeat
        """
        if allow_unverified is not True:
            raise NotImplementedError(
                "legacy incremental FEM has unverified nonlinear equilibrium; "
                "allow_unverified=True permits raw research diagnostics only")
        warnings.warn("Legacy incremental FEM equilibrium is unverified; "
                      "not for physical reaction, ranking or training results.",
                      UserWarning, stacklevel=2)
        for name, value in (('n_steps', n_steps), ('max_iter', max_iter)):
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or value <= 0):
                raise ValueError(f"{name} must be a positive integer (not bool)")
        if (isinstance(tol, (bool, np.bool_))
                or not isinstance(tol, (int, float, np.integer, np.floating))
                or not np.isfinite(tol) or tol < 0):
            raise ValueError("tol must be a finite nonnegative real number (not bool)")

        torch = sys.modules.get("torch")
        if torch is not None and isinstance(node_pos, torch.Tensor):
            node_pos = node_pos.numpy()
        if torch is not None and isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.numpy()
        if torch is not None and isinstance(radii, torch.Tensor):
            radii = radii.numpy()
        if torch is not None and isinstance(forces, torch.Tensor):
            forces = forces.numpy()
        node_pos = _beam_positions(node_pos, 2)
        edge_index_np = _beam_edges(edge_index, len(node_pos), 2)
        radii = _beam_radii(radii, edge_index_np.shape[1])
        if fixed_nodes is None:
            fixed_nodes = []

        n_nodes = node_pos.shape[0]
        self._validate_nodes(n_nodes, fixed_nodes, prescribed_disp)
        prescribed_rows = _beam_prescribed_rows(prescribed_disp, 2)
        validate_prepared_rows(forces, node_pos)
        if forces is not None:
            self._validate_force_shape(forces, n_nodes, 2)
            forces = _beam_float_array(forces, 'forces')
        current_pos = node_pos.copy()
        total_u = np.zeros((n_nodes, 3))
        
        step_disp = {}
        for node, (ux, uy) in prescribed_rows:
            step_disp[node] = (ux / n_steps, uy / n_steps)
        
        history = []
        
        for step in range(n_steps):
            step_prescribed = {}
            for node, (dux, duy) in step_disp.items():
                step_prescribed[node] = (dux, duy)
            
            for iteration in range(max_iter):
                result = self.solve_2d(
                    edge_index_np, current_pos, radii,
                    forces=forces, fixed_nodes=fixed_nodes,
                    prescribed_disp=step_prescribed,
                    damping=damping, deduplicate=deduplicate
                )
                
                u_step = result['u']
                du_norm = np.linalg.norm(u_step[:, :2])
                
                # Update positions
                current_pos[:, 0] += u_step[:, 0]
                current_pos[:, 1] += u_step[:, 1]
                total_u[:, 0] += u_step[:, 0]
                total_u[:, 1] += u_step[:, 1]
                total_u[:, 2] += u_step[:, 2]
                
                update_threshold = tol * (1.0 + np.linalg.norm(total_u[:, :2]))
                update_criterion_met = bool(du_norm < update_threshold)
                if update_criterion_met:
                    break
                
                step_prescribed = {}
            
            max_disp = np.max(np.linalg.norm(total_u[:, :2], axis=1))
            max_stress = np.max(result['sigma_total']) if result['sigma_total'] is not None else 0
            
            history.append({
                'step': step, 'max_disp': float(max_disp),
                'max_stress': float(max_stress), 'iterations': iteration + 1,
                'update_norm': float(du_norm),
                'update_threshold': float(update_threshold),
                'update_criterion_met': update_criterion_met,
                'iteration_limit_reached': bool(
                    not update_criterion_met and iteration + 1 == max_iter),
            })
        
        # Final stress computation from total displacement on original geometry
        sigma_axial, sigma_bending, sigma_total, moments, edge_forces = \
            self._compute_element_stress_2d(
                node_pos, total_u, edge_index_np,
                result['edge_list'], radii
            )
        
        node_stress = np.zeros(n_nodes)
        for idx, e in enumerate(result['edge_list']):
            i, j = int(edge_index_np[0, e]), int(edge_index_np[1, e])
            node_stress[i] = max(node_stress[i], sigma_total[idx])
            node_stress[j] = max(node_stress[j], sigma_total[idx])
        
        result['reference_geometry_digest'] = reference_digest(node_pos, np.asarray(edge_index_np)[:, result['edge_list']].T)
        result['u'] = total_u
        result['u_total'] = total_u
        result['deformed_pos'] = current_pos
        result['sigma_axial'] = sigma_axial
        result['sigma_bending'] = sigma_bending
        result['sigma_total'] = sigma_total
        result['moments'] = moments
        result['edge_forces'] = edge_forces
        result['node_stress'] = node_stress
        result['history'] = history

        # The last inner solve describes an increment on updated geometry, not
        # the total state above. Do not expose its diagnostics as final fields.
        model = 'incremental_updated_geometry_linear_solves'
        result['beam_energy'] = {
            'schema_version': 1, 'model': model, 'dimension': 2,
            'status': 'unavailable', 'strain_energy': None,
            'reason': 'final_nonlinear_energy_not_recovered',
            'unit_system': 'not_declared',
        }
        result['numerical_diagnostics'] = {
            'schema_version': 1, 'model': model,
            'regularization': {
                **result['numerical_diagnostics']['regularization'],
                'scope': 'inner_linear_solves',
            },
            'physical_free_residual': {
                'status': 'unavailable',
                'definition': 'K_physical_u_minus_applied_load',
                'reason': 'final_nonlinear_equilibrium_residual_not_recovered',
                'values': None,
            },
            'physical_equilibrium': 'not_evaluated',
            'load_compatibility': 'not_evaluated',
            'solution_uniqueness': 'not_evaluated',
        }
        result['field_status'] = {}
        for field, reason in (
            ('K', 'final_nonlinear_stiffness_not_recovered'),
            ('reactions', 'final_nonlinear_equilibrium_reactions_not_recovered'),
            ('node_moment', 'final_total_nodal_moments_not_recovered'),
        ):
            result[field] = None
            result['field_status'][field] = {
                'status': 'not_supported', 'reason': reason, 'model': model,
            }
        for field in ('sigma_axial', 'sigma_bending', 'sigma_total',
                      'moments', 'edge_forces', 'node_stress'):
            result['field_status'][field] = {
                'status': 'approximate',
                'approximation': 'original_geometry_total_displacement_linear_reference',
                'model': model,
            }
        result['beam_resultant_contract'] = _beam_resultant_contract(
            2, result['field_status']['edge_forces']['status'])
        result['solver_status'] = {
            'model': model,
            'equilibrium': 'unverified',
            'history_field_scope': {
                'max_disp': 'accumulated_total_translation',
                'max_stress': 'last_inner_linear_increment',
            },
            'update_criterion': 'translation_increment_norm',
            'update_criterion_is_equilibrium_check': False,
            'max_iter': max_iter,
            'steps': [{key: entry[key] for key in (
                'step', 'iterations', 'update_norm', 'update_threshold',
                'update_criterion_met', 'iteration_limit_reached')}
                for entry in history],
        }

        return result
    
    def _assemble_3d_physical_stiffness(self, edge_index, node_pos, radii,
                                        materials, edge_list, n_dof):
        """Assemble the physical 3-D operator, in the caller's retained edge order."""
        from array import array
        rows, cols, vals = array("q"), array("q"), array("d")

        for e in edge_list:
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            r = radii[e]
            dx = node_pos[j] - node_pos[i]
            L = np.linalg.norm(dx)
            if not np.isfinite(L):
                raise ValueError('nonfinite 3-D beam length during stiffness assembly')
            if L < 1e-12:
                continue
            e1 = dx / L
            ref = np.array([0, 1.0, 0]) if abs(e1[0]) > 0.9 else np.array([1.0, 0, 0])
            e2 = np.cross(e1, ref); e2 /= np.linalg.norm(e2)
            e3 = np.cross(e1, e2)

            props = self.section_properties(r)
            A, I, J = props['A'], props['I'], props['J']
            E, G = ((self.E, self.G) if materials is None else
                    (materials[e].youngs_modulus, materials[e].shear_modulus))
            L2, L3 = L**2, L**3

            k_local = np.zeros((12, 12))
            k_local[0,0]=k_local[6,6]=E*A/L; k_local[0,6]=k_local[6,0]=-E*A/L
            k_local[3,3]=k_local[9,9]=G*J/L; k_local[3,9]=k_local[9,3]=-G*J/L
            k_local[1,1]=k_local[7,7]=12*E*I/L3; k_local[1,7]=k_local[7,1]=-12*E*I/L3
            k_local[1,5]=k_local[5,1]=6*E*I/L2; k_local[1,11]=k_local[11,1]=6*E*I/L2
            k_local[7,5]=k_local[5,7]=-6*E*I/L2; k_local[7,11]=k_local[11,7]=-6*E*I/L2
            k_local[5,5]=k_local[11,11]=4*E*I/L; k_local[5,11]=k_local[11,5]=2*E*I/L
            k_local[2,2]=k_local[8,8]=12*E*I/L3; k_local[2,8]=k_local[8,2]=-12*E*I/L3
            k_local[2,4]=k_local[4,2]=-6*E*I/L2; k_local[2,10]=k_local[10,2]=-6*E*I/L2
            k_local[8,4]=k_local[4,8]=6*E*I/L2; k_local[8,10]=k_local[10,8]=6*E*I/L2
            k_local[4,4]=k_local[10,10]=4*E*I/L; k_local[4,10]=k_local[10,4]=2*E*I/L
            if not np.isfinite(k_local).all():
                raise ValueError('nonfinite 3-D local beam stiffness; check material and geometry scales')

            R_block = np.array([e1, e2, e3])
            T = np.zeros((12, 12))
            for k in range(4): T[3*k:3*k+3, 3*k:3*k+3] = R_block
            k_global = T.T @ k_local @ T
            if not np.isfinite(k_global).all():
                raise ValueError('nonfinite 3-D transformed beam stiffness; check material and geometry scales')

            dofs = np.array(list(range(6*i, 6*i+6)) + list(range(6*j, 6*j+6)), dtype=np.int64)
            a, b = np.nonzero(k_global)
            rows.frombytes(dofs[a].tobytes()); cols.frombytes(dofs[b].tobytes())
            vals.frombytes(k_global[a, b].tobytes())

        K = sparse.coo_matrix((np.frombuffer(vals, dtype=np.float64),
                              (np.frombuffer(rows, dtype=np.int64),
                               np.frombuffer(cols, dtype=np.int64))), shape=(n_dof, n_dof)).tocsr()
        if not np.isfinite(K.data).all():
            raise ValueError('nonfinite assembled 3-D stiffness; check material and geometry scales')
        return K

    def solve_3d(self, edge_index, node_pos, radii,
                 forces=None, fixed_nodes=None,
                 prescribed_disp=None,
                 damping=0.0, deduplicate=False, *, edge_materials=None,
                 moments=None):
        """Solve 3D beam frame with corrected stress computation.

        edge_forces retains [axial_N, shear_V_y, shear_V_z] for compatibility.
        Only axial_N is recovered; both shear columns are uncomputed zero
        placeholders, not measured zero shear. beam_resultant_contract marks
        these components unavailable. Applied moments do not add per-edge
        moments or torsional stress to this result. No unit system is inferred.

        edge_index: (2, M) input connectivity with two endpoint rows per
        beam. Tetrahedral and other volume-element meshes are not supported.
        forces: None (zero loads), or an exact (n_nodes, 3) array [Fx, Fy, Fz].
        moments: None (zero moments), or an exact (n_nodes, 3) array
        [Mx, My, Mz] about the corresponding node in the global, right-handed frame.
        Moment units are force times length (N·m for SI geometry and forces).
        Keep moments separate; extra columns in forces still raise ValueError.
        Fixed nodes clamp all six degrees of freedom. Reactions use rows
        [Fx, Fy, Fz, Mx, My, Mz] with the same units as the applied loads.
        prescribed_disp maps node rows to a prefix of (ux, uy, uz, rx, ry, rz).
        Omitted components are not prescribed by this entry. More than six
        components for one node raise ValueError before stiffness assembly.
        edge_materials follows solve_2d's original-row, isotropic and unit
        contract. Derived per-edge G also controls torsional stiffness.
        beam_energy includes axial, bending and torsional strain energy from
        the physical stiffness, without numerical regularization energy.
        damping=0 gives the physical stiffness. Positive damping is artificial
        diagonal numerical stiffness, not physical damping; raw diagnostics
        only (not convertible to SimResult).
        """
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(edge_index, torch.Tensor):
            edge_index = edge_index.numpy()
        if torch is not None and isinstance(node_pos, torch.Tensor):
            node_pos = node_pos.numpy()
        if torch is not None and isinstance(radii, torch.Tensor):
            radii = radii.numpy()
        if torch is not None and isinstance(forces, torch.Tensor):
            forces = forces.numpy()
        if torch is not None and isinstance(moments, torch.Tensor):
            moments = moments.numpy()
        
        node_pos = _beam_positions(node_pos, 3)
        edge_index = _beam_edges(edge_index, len(node_pos), 3)
        radii = _beam_radii(radii, edge_index.shape[1])

        if fixed_nodes is None:
            fixed_nodes = []
        if prescribed_disp is None:
            prescribed_disp = {}
        if forces is None:
            forces = np.zeros((node_pos.shape[0], 3))

        validate_prepared_rows(forces, node_pos)
        self._validate_force_shape(forces, node_pos.shape[0], 3)
        forces = _beam_float_array(forces, 'forces')
        if moments is not None:
            moments = _validated_moment_components(moments, (node_pos.shape[0], 3))

        
        self._validate_nodes(node_pos.shape[0], fixed_nodes, prescribed_disp)

        prescribed_rows = _beam_prescribed_rows(prescribed_disp, 3)

        materials = self._snapshot_edge_materials(edge_materials, edge_index.shape[1])
        edge_list = self._deduplicate_edges(edge_index) if deduplicate else np.arange(edge_index.shape[1])
        n_nodes = node_pos.shape[0]
        n_dof = 6 * n_nodes
        K = self._assemble_3d_physical_stiffness(
            edge_index, node_pos, radii, materials, edge_list, n_dof)
        f_global = np.zeros(n_dof)
        f_global[0::6] = forces[:, 0]
        f_global[1::6] = forces[:, 1]
        f_global[2::6] = forces[:, 2]
        if moments is not None:
            f_global.reshape(n_nodes, 6)[:, 3:] = moments
        
        fixed_dofs = set()
        prescribed_dof_values = {}
        for node in fixed_nodes:
            for k in range(6):
                dof = 6*int(node)+k; fixed_dofs.add(dof); prescribed_dof_values[dof] = 0.0
        for node, disp in prescribed_rows:
            for k, val in enumerate(disp):
                dof = 6*int(node)+k; fixed_dofs.add(dof); prescribed_dof_values[dof] = val
        
        fixed_dofs = np.array(sorted(fixed_dofs), dtype=np.intp)
        free_dofs = np.setdiff1d(np.arange(n_dof), fixed_dofs)
        _require_supported_frame(node_pos, edge_index, edge_list, fixed_dofs)
        u_full = _solve_verified_linear(K, f_global, prescribed_dof_values,
                                        fixed_dofs, free_dofs, damping, ndof=6)
        u = u_full.reshape(n_nodes, 6)
        
        # Stresses
        n_edges = len(edge_list)
        sigma_axial = np.zeros(n_edges)
        sigma_bending = np.zeros(n_edges)
        
        for idx, e in enumerate(edge_list):
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            r = radii[e]
            dx = node_pos[j] - node_pos[i]
            L = np.linalg.norm(dx)
            if L < 1e-12: continue
            e1 = dx / L
            props = self.section_properties(r)
            A, I_val = props['A'], props['I']
            
            ui_axial = np.dot(e1, u[i, :3])
            uj_axial = np.dot(e1, u[j, :3])
            eps = (uj_axial - ui_axial) / L
            E = self.E if materials is None else materials[e].youngs_modulus
            sigma_axial[idx] = E * eps
            
            ref = np.array([0, 1.0, 0]) if abs(e1[0]) > 0.9 else np.array([1.0, 0, 0])
            e2 = np.cross(e1, ref); e2 /= np.linalg.norm(e2)
            e3 = np.cross(e1, e2)
            
            vi = np.dot(e2, u[i,:3]); vj = np.dot(e2, u[j,:3])
            wi = np.dot(e3, u[i,:3]); wj = np.dot(e3, u[j,:3])
            th_yi = np.dot(e2, u[i,3:6]); th_yj = np.dot(e2, u[j,3:6])
            th_zi = np.dot(e3, u[i,3:6]); th_zj = np.dot(e3, u[j,3:6])
            
            # In the right-handed local frame, theta x e1 = theta_z*e2
            # - theta_y*e3, so v'=theta_z and w'=-theta_y.
            d_v = np.array([vi, th_zi, vj, th_zj])
            d_w = np.array([wi, -th_yi, wj, -th_yj])
            curvature_v = self._hermite_endpoint_curvatures(L, d_v)
            curvature_w = self._hermite_endpoint_curvatures(L, d_w)

            # Circular-section peak normal stress uses the moment norm at
            # each endpoint, then the maximum; the curvature is linear in x.
            moment_norms = E * I_val * np.hypot(curvature_v, curvature_w)
            sigma_bending[idx] = np.max(moment_norms) * r / I_val

        sigma_total = np.abs(sigma_axial) + sigma_bending
        node_stress = np.zeros(n_nodes)
        for idx, e in enumerate(edge_list):
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            node_stress[i] = max(node_stress[i], sigma_total[idx])
            node_stress[j] = max(node_stress[j], sigma_total[idx])
        
        # Reactions: R = K*u - f
        reactions = (K @ u_full - f_global).reshape(n_nodes, 6)
        
        # Edge forces [axial_N, shear_V_y, shear_V_z]
        edge_forces = np.zeros((len(edge_list), 3))
        for idx, e in enumerate(edge_list):
            i, j = int(edge_index[0, e]), int(edge_index[1, e])
            r = radii[e]
            dx = node_pos[j] - node_pos[i]
            L = np.linalg.norm(dx)
            if L < 1e-12:
                continue
            e1_dir = dx / L
            props = self.section_properties(r)
            A = props['A']
            ui_axial = np.dot(e1_dir, u[i, :3])
            uj_axial = np.dot(e1_dir, u[j, :3])
            E = self.E if materials is None else materials[e].youngs_modulus
            N = E * A * (uj_axial - ui_axial) / L
            edge_forces[idx, 0] = N
        
        if not all(np.isfinite(field).all() for field in
                   (sigma_axial, sigma_bending, sigma_total, edge_forces, reactions)):
            raise ValueError('nonfinite physical frame quantities')
        return {
            'u': u, 'sigma_axial': sigma_axial, 'sigma_bending': sigma_bending,
            'sigma_total': sigma_total, 'node_stress': node_stress,
            'reactions': reactions, 'edge_forces': edge_forces,
            'beam_resultant_contract': _beam_resultant_contract(3),
            'edge_list': edge_list, 'K': K,
            'n_nodes': n_nodes, 'n_edges': len(edge_list),
            'reference_geometry_digest': reference_digest(node_pos, np.asarray(edge_index)[:, edge_list].T),
            'beam_energy': self._linear_beam_energy(K, u_full, 3),
            **self._edge_material_record(materials, edge_list),
            'numerical_diagnostics': self._linear_numerical_diagnostics(
                reactions, free_dofs, damping),
        }

    # ═══════════════════════════════════════════════════════
    # CONVENIENCE METHODS (v4.1.1 additions)
    # ═══════════════════════════════════════════════════════

    @staticmethod
    def graph_to_fem_input(graph, dim=2, pct=0.10):
        """Convert StructureGraph to BeamFrameFEM input arrays.
        
        Parameters
        ----------
        graph : StructureGraph
            Straight members between graph nodes. Nonempty edge-owned
            internal_points are not a curved-beam discretization and reject.
            Every edge radius must be a finite positive real scalar, not a
            boolean, with representable positive circular section properties.
        dim : int
            2 for 2D, 3 for 3D analysis.
        pct : float
            Finite Python/NumPy real scalar in [0, 0.5], excluding bools
            and timedelta64 values.
            Select floor(n_nodes * pct) rows per side, with a minimum of one;
            0 preserves that legacy minimum-one behavior. At least two nodes
            are required. NumPy scalars use their represented numeric value
            without lowering node-count precision; longdouble is retained.
            Ties retain the existing argsort row ordering.
        
        Returns
        -------
        dict with keys:
            edge_index: (2, n_edges) int64
            node_pos: (n_nodes, dim) float64
            radii: (n_edges,) float64
            boundaries: dict with 'left', 'right' (and 'top', 'bottom', etc.)
            x_range: float (for displacement calculation)
        """
        if (isinstance(pct, (bool, np.bool_, np.timedelta64))
                or not isinstance(pct, (int, float, np.integer, np.floating))
                or not 0 <= pct <= 0.5
                or not np.isfinite(pct)):
            raise ValueError(
                'FEM pct must be a finite real scalar in [0, 0.5], '
                'not bool or timedelta64; '
                '0 retains the minimum of one node per side'
            )
        if isinstance(pct, (np.integer, np.floating)):
            # Avoid NumPy narrowing the Python node count to pct's dtype.
            # item() keeps longdouble when Python float would lose precision.
            pct = pct.item()
        if len(graph.nodes) < 2:
            raise ValueError('FEM automatic boundary selection requires at least two nodes')
        curved_edges = [
            edge_id for edge_id, edge in graph.edges.items()
            if edge.internal_points is not None and len(edge.internal_points)
        ]
        if curved_edges:
            raise ValueError(
                'BeamFrameFEM supports straight graph members; nonempty '
                'internal_points would be ignored on edge IDs '
                + repr(tuple(curved_edges))
                + '. Represent the fiber with actual intermediate graph nodes '
                'and straight edges, with separately specified mechanics.'
            )
        # Validate original scalar values before NumPy can turn a mixed
        # bool/float radius sequence into an apparently valid floating array.
        for edge_id, edge in graph.edges.items():
            try:
                BeamFrameFEM.section_properties(edge.radius)
            except ValueError as exc:
                raise ValueError(f'FEM edge {edge_id}: {exc}') from exc
        from fibernet.sim.accelerated import _graph_to_arrays, _get_boundary_indices
        pos, elements, _, _ = _graph_to_arrays(graph)
        edge_index = elements.T.astype(np.int64)
        node_pos = pos[:, :dim] if dim == 2 else pos
        # Extract per-edge radius from StructureGraph.edges (Dict[int, SEdge])
        if hasattr(graph, 'edges') and graph.edges:
            radii = np.array([e.radius for e in graph.edges.values()])
            if len(radii) != edge_index.shape[1]:
                radii = np.full(edge_index.shape[1], radii[0] if len(radii) > 0 else 0.05)
        else:
            radii = np.full(edge_index.shape[1], 0.05)
        
        boundaries = _get_boundary_indices(pos, pct=pct)
        x_range = pos[:, 0].max() - pos[:, 0].min()
        
        return {
            'edge_index': edge_index,
            'node_pos': node_pos,
            'radii': radii,
            'boundaries': boundaries,
            'x_range': x_range,
        }

    def stretch_test(self, graph, target_stretch=None, dim=2, pct=0.10,
                     nonlinear=None, deduplicate=False, *,
                     material_mode='uniform', length_unit=None, grip_node_ids=None):
        """One-liner uniaxial stretch test using beam frame FEM.
        
        Analogous to TaichiEngine.stretch_test() but uses FEM.
        
        Parameters
        ----------
        graph : StructureGraph
        target_stretch : float
            Target x-axis stretch ratio (2.0 = stretch to 2x original length).
            For 3-D, a nonunit ratio requires a nonzero x span. To load
            along another axis, use solve_3d with explicit controls.
        dim : int
            2 for 2D, 3 for 3D.
        pct : float
            Fraction of nodes per side in [0, 0.5], finite and not boolean.
            The default is 0.10; 0 retains at least one node per side.
            Opposite grips use disjoint row sets; at least two nodes are needed.
            Leave at the default when passing explicit grip_node_ids.
        grip_node_ids : dict or None, keyword-only
            Optional {'left': [...], 'right': [...]} of stable graph node IDs.
            Both groups are nonempty and disjoint, with the left group fully
            before the right in x. They may have different sizes. The left
            grip clamps translations and rotations; the right prescribes only
            translations (axial stroke and zero transverse movement). Stroke
            is (target_stretch - 1) times the full reference x span, not the
            distance between the selected grips. Omit for automatic selection;
            if the cutoff splits a coordinate tie, explicit IDs are required.
            Results record actual grip IDs.
        nonlinear : bool or None
            None and False select linear small-deformation analysis.
            True is unsupported. Ratios outside [0.7, 1.3] are rejected; this
            admission bound does not guarantee linear model accuracy within
            the interval. Use a supported finite-deformation solver instead.
        deduplicate : bool
            False preserves independent parallel fibers. True is available
            only for reproducing legacy simple-graph calculations.
        material_mode : {'uniform', 'graph'}, keyword-only
            Default uniform uses constructor E/nu and ignores stored materials.
            Graph uses every edge's isotropic Material instead, with no fallback.
            Requires explicit nonlinear=False and length_unit='m'. Constructor
            E/nu remain unused uniform defaults in graph mode. The easy simulate
            facade rejects combining graph mode with explicit E or nu.
        length_unit : {'m'} or None, keyword-only
            Graph mode requires the caller to declare that coordinates/radii
            are metres and material moduli are pascals. No units are inferred
            or converted. Uniform mode keeps the legacy undeclared-unit path
            and requires None. Different materials share welded graph nodes;
            no interface, slip, failure or anisotropic law is introduced.
        
        Returns
        -------
        dict : FEM result with u, stresses, reactions, etc.
        """
        if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)) or dim not in (2, 3):
            raise ValueError('dim must be 2 or 3')
        if nonlinear is not None and not isinstance(nonlinear, (bool, np.bool_)):
            raise TypeError('nonlinear must be bool or None')
        if nonlinear is not None and bool(nonlinear):
            raise NotImplementedError('beam-frame stretch is linear-only; nonlinear=True is unsupported')
        if target_stretch is None:
            raise ValueError('FEM stretch requires an explicit target_stretch ratio')
        if (isinstance(target_stretch, (bool, np.bool_))
                or not isinstance(target_stretch, (int, float, np.integer, np.floating))
                or not np.isfinite(target_stretch) or target_stretch <= 0):
            raise ValueError('target_stretch must be a finite positive real stretch ratio')
        if not 0.7 <= target_stretch <= 1.3:
            raise NotImplementedError('stretch ratio is outside the supported linear FEM admission range [0.7, 1.3]; use a supported finite-deformation model')
        if not isinstance(material_mode, str) or material_mode not in ('uniform', 'graph'):
            raise ValueError("material_mode must be 'uniform' or 'graph'")
        grip_rows = None
        if grip_node_ids is not None:
            from fibernet.sim.accelerated import _strict_state_ids
            if (not isinstance(pct, (float, np.floating)) or pct != 0.10):
                raise ValueError("choose grip_node_ids or a nondefault pct, not both")
            if not isinstance(grip_node_ids, dict) or set(grip_node_ids) != {'left', 'right'}:
                raise ValueError("grip_node_ids must contain left and right ID lists")
            def ids_for(side):
                ids = grip_node_ids[side]
                if isinstance(ids, (list, tuple)) and any(isinstance(i, np.timedelta64) for i in ids):
                    raise ValueError(f'grip_node_ids {side} must contain strict integer IDs')
                return _strict_state_ids(ids, f'grip_node_ids {side}', nonnegative=True)

            left_ids, right_ids = ids_for('left'), ids_for('right')
            if not left_ids or not right_ids:
                raise ValueError('grip_node_ids groups must be nonempty')
            if set(left_ids).intersection(right_ids):
                raise ValueError('grip_node_ids groups must be disjoint')
            row_by_id = {nid: row for row, nid in enumerate(graph.nodes)}
            if any(nid not in row_by_id for nid in (*left_ids, *right_ids)):
                raise ValueError('grip_node_ids contains an unknown node ID')
            grip_rows = ([row_by_id[nid] for nid in left_ids],
                         [row_by_id[nid] for nid in right_ids])
        material_kwargs = {}
        if material_mode == 'graph':
            if nonlinear is None or bool(nonlinear):
                raise ValueError("graph material mode requires explicit nonlinear=False")
            if not isinstance(length_unit, str) or length_unit != 'm':
                raise ValueError("graph material mode requires length_unit='m'; convert geometry to metres first")
            materials = []
            for edge_id, edge in graph.edges.items():
                try:
                    materials.extend(self._snapshot_edge_materials([edge.material], 1))
                except ValueError as exc:
                    raise ValueError(f'FEM graph edge {edge_id}: {exc}') from exc
            material_kwargs['edge_materials'] = tuple(materials)
        elif length_unit is not None:
            raise ValueError("length_unit is only supported with material_mode='graph'")
        inp = self.graph_to_fem_input(graph, dim=dim, pct=pct)
        if material_mode == 'graph':
            positions = np.asarray([node.position for node in graph.nodes.values()], dtype=float)
            if not np.isfinite(positions).all():
                raise ValueError('graph material mode requires finite node coordinates')
            if dim == 2 and np.any(positions[:, 2] != positions[0, 2]):
                raise ValueError('2-D graph material mode requires nodes in one XY plane')
            vectors = inp['node_pos'][inp['edge_index'][1]] - inp['node_pos'][inp['edge_index'][0]]
            lengths = np.linalg.norm(vectors, axis=1)
            if not np.isfinite(lengths).all() or np.any(lengths < 1e-12):
                raise ValueError('graph material mode requires finite member lengths >= 1e-12 m')
        
        if inp['x_range'] == 0 and target_stretch != 1.0:
            raise ValueError(
                f'{dim}-D FEM x stretch with a nonunit ratio requires a nonzero x span; '
                f'use solve_{dim}d with explicit loads or prescribed displacements for another axis.'
            )
        partial_ties = []
        if grip_rows is None:
            left = inp['boundaries'].get('left', [])
            right = inp['boundaries'].get('right', [])
            from fibernet.sim.accelerated import _partial_boundary_ties
            partial_ties = _partial_boundary_ties(inp['node_pos'],
                                                    {'left': left, 'right': right})
            if partial_ties:
                raise ValueError(
                    'Automatic FEM grips split tied coordinates at '
                    + ', '.join(partial_ties)
                    + '; pass explicit grip_node_ids for reproducible boundary controls.')
        else:
            left, right = grip_rows
            x = inp['node_pos'][:, 0]
            if not np.isfinite(x).all() or not np.max(x[left]) < np.min(x[right]):
                raise ValueError('grip_node_ids left group must lie before right in finite x coordinates')
        target_disp = inp['x_range'] * (target_stretch - 1.0)
        
        if dim == 2:
            prescribed = {ni: (target_disp, 0.0) for ni in right}
            result = self.solve_2d(
                inp['edge_index'], inp['node_pos'], inp['radii'],
                fixed_nodes=left, prescribed_disp=prescribed,
                deduplicate=deduplicate, **material_kwargs
            )
        else:
            prescribed = {ni: (target_disp, 0.0, 0.0) for ni in right}
            result = self.solve_3d(
                inp['edge_index'], inp['node_pos'], inp['radii'],
                fixed_nodes=left, prescribed_disp=prescribed,
                deduplicate=deduplicate, **material_kwargs
            )
        if material_mode == 'graph':
            result['material_contract'].update(source='graph', unit_system='SI')
            result['beam_energy']['unit_system'] = 'SI'
        result['left_nodes'] = [int(i) for i in left]
        result['right_nodes'] = [int(i) for i in right]
        ids = list(graph.nodes)
        result['stretch_protocol'] = {
            'grip_selection': 'automatic' if grip_rows is None else 'explicit',
            'grip_node_ids': {side: [int(ids[i]) for i in rows]
                              for side, rows in (('left', left), ('right', right))},
            'partial_boundary_ties': partial_ties,
        }
        displacement = np.asarray(result['u'])[:, :dim]
        result['max_displacement'] = float(np.linalg.norm(displacement, axis=1).max())
        return result

    def to_sim_result(self, fem_result, graph=None, *, node_ids=None, edge_ids=None):
        """Convert FEM dict result to SimResult for backend compatibility.

        ``edge_forces`` contains signed axial forces. The solver's full
        three-column force/resultant array is retained as the distinct
        ``metadata['beam_resultants']`` value, including in summary exports.
        ``beam_resultant_contract`` describes dimension, quantity kinds and
        availability. N denotes the axial-force symbol, not an asserted newton
        unit. In 3-D only axial N is recovered; the retained shear slots are
        legacy placeholders, not measured zero forces. No unit system is inferred.
        Present numerical diagnostics are independently copied; input-row
        residual records become stable-node-ID records only with a graph map.
        An explicit beam_energy producer record is validated and copied into
        metadata, including in summary exports. No energy is inferred for old
        dictionaries without it. This detached snapshot includes linear beam
        bending/torsion; the legacy energy attribute remains an axial proxy.
        
        Parameters
        ----------
        fem_result : dict
            Result from solve_2d, solve_3d, or stretch_test.
        graph : StructureGraph, optional
            Original graph for geometry and metadata. Without explicit maps,
            raw rows retain the legacy graph_to_fem_input / _graph_to_arrays
            insertion-order assumption. New solver results bind the actual
            ordered geometry and selected connectivity with a lightweight
            fingerprint. Without graph, ID maps and absolute coordinates are
            omitted; compute_detailed can resolve these using the matching
            reference graph and row maps if needed.
        node_ids, edge_ids : ordered iterable of int, optional, keyword-only
            IDs in exact input row order, before deduplication. Sets and
            frozensets are not accepted. Supply both maps and graph together;
            each map must cover its graph entities exactly. Output edge IDs are
            edge_ids[fem_result['edge_list']]. For graph.to_numpy() inputs use
            sorted(graph.nodes) and list(graph.edges), respectively (and apply
            any input-row permutations to the maps too).
            For new solver results the reference fingerprint detects row
            geometry/connectivity mismatches. A supplied graph also receives
            a separate specimen fingerprint (coordinates, selected members,
            material records, boundary flags and declared units). This binds
            the conversion snapshot, not a claim that an external solver used
            every graph material field. Non-JSON custom materials lack that
            full fingerprint; graph-free raw conversions bind geometry only.
        
        Returns
        -------
        SimResult
        """
        from fibernet.sim.accelerated import SimResult, _graph_to_arrays
        if fem_result.get('solver_status', {}).get('equilibrium') == 'unverified':
            raise ValueError('unverified nonlinear research diagnostics cannot be converted to SimResult')
        diagnostic = fem_result.get('numerical_diagnostics')
        if isinstance(diagnostic, dict):
            if diagnostic.get('model') == 'incremental_updated_geometry_linear_solves':
                raise ValueError('unverified nonlinear research diagnostics cannot be converted to SimResult')
            regularization = diagnostic.get('regularization')
            if (isinstance(regularization, dict) and
                    regularization.get('status') == 'available' and
                    isinstance(regularization.get('coefficient'), (int, float, np.integer, np.floating)) and
                    regularization['coefficient'] > 0.0):
                raise ValueError('artificially regularized research diagnostics cannot be converted to SimResult')
        
        u = fem_result['u']
        n_nodes = fem_result['n_nodes']
        explicit_ids = node_ids is not None or edge_ids is not None
        if explicit_ids and (graph is None or node_ids is None or edge_ids is None):
            raise ValueError("Explicit node_ids and edge_ids require both maps and graph")

        def validate_ids(values, expected, name):
            if isinstance(values, (set, frozenset)):
                raise ValueError(f"{name} must follow raw input row order, not a set")
            try:
                values = list(values)
            except TypeError as exc:
                raise ValueError(f"{name} must be a sequence of integer IDs") from exc
            if any(isinstance(v, (bool, np.bool_)) or
                   not isinstance(v, (int, np.integer)) or v < 0 for v in values):
                raise ValueError(f"{name} must contain nonnegative integer IDs, not bools")
            values = [int(v) for v in values]
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique IDs")
            if set(values) != set(expected):
                raise ValueError(f"{name} must have exact graph coverage")
            return values

        edge_list = fem_result.get('edge_list', np.array([]))
        identity = {}
        if graph is not None:
            if explicit_ids:
                node_ids = validate_ids(node_ids, graph.nodes, 'node_ids')
                graph_edge_ids = validate_ids(edge_ids, graph.edges, 'edge_ids')
                if (np.ndim(u) != 2 or len(node_ids) != u.shape[0]
                        or len(node_ids) != n_nodes):
                    raise ValueError("node_ids length must match raw u rows and n_nodes")
            else:
                node_ids = list(graph.nodes)
                graph_edge_ids = list(graph.edges)
            # Validate before any retained-row indexing or geometric calculation.
            # Check Python values first so mixed bool/int lists cannot coerce bools.
            try:
                selected = np.asarray(edge_list)
            except (TypeError, ValueError) as exc:
                raise ValueError("FEM edge_list must contain unique valid input edge row indices") from exc
            if (selected.ndim != 1 or selected.dtype.kind not in 'iu'
                    or any(isinstance(v, (bool, np.bool_)) for v in edge_list)
                    or np.any(selected < 0) or np.any(selected >= len(graph_edge_ids))
                    or len(set(selected.tolist())) != len(selected)):
                raise ValueError("FEM edge_list must contain unique valid input edge row indices")
            if explicit_ids:
                pos = np.array([graph.nodes[nid].position for nid in node_ids])
                node_rows = {nid: i for i, nid in enumerate(node_ids)}
                edge_vals = [graph.edges[eid] for eid in graph_edge_ids]
                elements = np.array([[node_rows[e.node_i], node_rows[e.node_j]]
                                     for e in edge_vals], dtype=int).reshape(-1, 2)
            else:
                pos, elements, _, _ = _graph_to_arrays(graph)
                edge_vals = list(graph.edges.values())
            identity = {'node_ids': list(node_ids),
                        'edge_ids': [graph_edge_ids[int(i)] for i in selected]}
            specimen = graph_reference_digest(graph, identity['node_ids'], identity['edge_ids'],
                                              pos, elements[selected])
            if specimen is not None:
                identity['reference_graph_digest'] = specimen

        numerical = {}
        if 'numerical_diagnostics' in fem_result:
            if np.ndim(u) != 2 or u.shape[0] != n_nodes or u.shape[1] not in (3, 6):
                raise ValueError('numerical_diagnostics requires matching raw u rows and n_nodes')
            numerical['numerical_diagnostics'] = self._copy_numerical_diagnostics(
                fem_result['numerical_diagnostics'], n_nodes, u.shape[1],
                node_ids if graph is not None else None)
        if 'beam_energy' in fem_result:
            if np.ndim(u) != 2 or u.shape[0] != n_nodes or u.shape[1] not in (3, 6):
                raise ValueError('beam_energy requires matching raw u rows and n_nodes')
            numerical['beam_energy'] = self._copy_beam_energy(
                fem_result['beam_energy'], 2 if u.shape[1] == 3 else 3)

        material_metadata = {}
        effective_moduli = None
        if 'material_contract' in fem_result:
            material_record = self._copy_material_record(fem_result['material_contract'], edge_list)
            effective_moduli = material_record['youngs_modulus']
            if len(effective_moduli) != len(fem_result.get('sigma_axial', [])):
                raise ValueError('material_contract must match axial stress rows')
            if graph is not None:
                material_record['edge_ids'] = identity['edge_ids'].copy()
            material_metadata['material_contract'] = material_record

        # Displacement magnitude
        if u.shape[1] == 3 and fem_result.get('edge_list') is not None:
            # 2D: u is (n, 3) = [ux, uy, theta]
            disp_3d = np.column_stack([u[:, :2], np.zeros(n_nodes)])
        elif u.shape[1] == 6:
            # 3D: u is (n, 6) = [ux, uy, uz, thx, thy, thz]
            disp_3d = u[:, :3].copy()
        else:
            disp_3d = np.array(u, copy=True)
        
        max_disp = float(np.max(np.linalg.norm(disp_3d, axis=1)))
        
        # Deformed positions
        if graph is not None:
            deformed = pos + np.column_stack([disp_3d, np.zeros(pos.shape[1] - disp_3d.shape[1])]) if pos.shape[1] > disp_3d.shape[1] else pos + disp_3d
        else:
            deformed = None
            identity['coordinate_status'] = 'reference_required'
            if 'reference_geometry_digest' in fem_result:
                identity['reference_geometry_digest'] = fem_result['reference_geometry_digest']
        
        if graph is not None and 'reference_geometry_digest' in fem_result:
            dim = 2 if u.shape[1] == 3 else 3
            if reference_digest(pos[:, :dim], elements[np.asarray(edge_list, dtype=int)]) != fem_result['reference_geometry_digest']:
                raise ValueError('FEM reference geometry/edge rows disagree with graph; supply correct node_ids and edge_ids')

        # Energy (axial-stress proxy over the assembled beam elements)
        sigma_axial = fem_result.get('sigma_axial', np.array([]))
        sigma_bending = fem_result.get('sigma_bending', np.array([]))
        beam_forces = np.asarray(fem_result.get('edge_forces', np.empty((0, 3))))
        axial_forces = (beam_forces[:, 0].copy()
                        if beam_forces.ndim == 2 and beam_forces.shape[1] >= 1
                        else np.zeros(0))
        resultant_contract = {}
        if (np.ndim(u) == 2 and u.shape[1] in (3, 6) and
                beam_forces.ndim == 2 and beam_forces.shape[1] == 3):
            dimension = 2 if u.shape[1] == 3 else 3
            # Preserve producer qualifications, especially nonlinear approximations.
            status = fem_result.get('field_status', {}).get('edge_forces', {}).get('status', 'available')
            resultant_contract['beam_resultant_contract'] = _beam_resultant_contract(dimension, status)
        edge_stretches = np.zeros(0)
        
        # Approximate energy from stresses
        energy = 0.0
        if graph is not None and len(sigma_axial) > 0:
            selected = elements[np.asarray(edge_list, dtype=int)]
            lengths = np.linalg.norm(pos[selected[:, 1]] - pos[selected[:, 0]], axis=1)
            final_lengths = np.linalg.norm(deformed[selected[:, 1]] -
                                           deformed[selected[:, 0]], axis=1)
            edge_stretches = final_lengths / np.maximum(lengths, 1e-12)
            for idx, e in enumerate(edge_list):
                i, j = int(elements[e, 0]), int(elements[e, 1])
                L = np.linalg.norm(pos[i] - pos[j])
                r = 0.05
                try:
                    if 0 <= e < len(edge_vals):
                        r = edge_vals[e].radius
                except Exception:
                    pass
                # Use the same binary64 radius as the assembled circular section.
                A = np.pi * float(r)**2
                E = self.E if effective_moduli is None else effective_moduli[idx]
                strain = sigma_axial[idx] / E if E > 0 else 0
                energy += 0.5 * E * strain**2 * A * L
        
        # Do not invent validity for legacy/linear dictionaries. Only nonlinear
        # producers currently emit this availability contract.
        from copy import deepcopy
        availability = {key: deepcopy(fem_result[key]) for key in
                        ('field_status', 'solver_status', 'stretch_protocol')
                        if key in fem_result}
        if 'field_status' in fem_result:
            availability['field_status'] = deepcopy(fem_result['field_status'])
            if 'edge_forces' in fem_result['field_status']:
                availability['field_status']['beam_resultants'] = deepcopy(
                    fem_result['field_status']['edge_forces'])
            for key in ('K', 'node_moment'):
                if key in fem_result['field_status'] and fem_result.get(key) is None:
                    availability[key] = None

        return SimResult(
            displacements=disp_3d,
            deformed_positions=deformed,
            energy=energy,
            edge_forces=axial_forces,
            edge_stretches=edge_stretches,
            max_displacement=max_disp,
            max_force=float(np.max(np.abs(axial_forces))) if axial_forces.size else 0.0,
            max_stretch=float(edge_stretches.max()) if edge_stretches.size else 1.0,
            mean_stretch=float(edge_stretches.mean()) if edge_stretches.size else 1.0,
            std_stretch=float(edge_stretches.std()) if edge_stretches.size else 0.0,
            n_nodes=n_nodes,
            n_edges=fem_result.get('n_edges', 0),
            mode='fem_beam_frame',
            metadata={
                **identity,
                **availability,
                **numerical,
                **resultant_contract,
                **material_metadata,
                'sigma_axial': np.array(sigma_axial, copy=True),
                'sigma_bending': np.array(sigma_bending, copy=True),
                'sigma_total': np.array(fem_result.get('sigma_total', np.array([])), copy=True),
                'reactions': (None if fem_result.get('reactions') is None else
                              np.array(fem_result['reactions'], copy=True)),
                'beam_resultants': (None if fem_result.get('edge_forces') is None else
                                    beam_forces.copy()),
                'energy_kind': 'axial_stress_proxy',
            },
        )

