# SPDX-License-Identifier: MIT
"""Sphere/fiber contact dynamics on a 3D fiber network."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from numbers import Integral
from typing import Optional

import numpy as np

from ..core.structure_graph import StructureGraph
from ._roundoff import _SubnormalRoundoffError, _require_gradual_underflow
from .affine_sphere_contact import ContactRefusal, _id, _number, _vector
from .affine_sphere_contact_numpy import DEFAULT_FALLBACK_EDGES, NumpyAffineSphereContact
from .cohesive_broadphase import BroadphaseCohesiveInterface
from ._cohesive_junction import BilinearPointJunction, PointJunctions

MAX_NODES = 2000
MAX_EDGES = 2500
MAX_STEPS = 12000
MAX_STEP_EDGES = 15_000_000
MAX_SAVED_POSITION_VALUES = 6_000_000
MAX_RELATIVE_ENERGY_DRIFT = 1e-3
MAX_RELATIVE_CONTACT_DRIFT = .2
MAX_SEAM_REFERENCE_EDGES_PER_STATE = 32


@dataclass(frozen=True)
class FiberSphereAdhesionResult:
    """Saved fiber frames plus a per-step sphere, gap, and energy trace in SI.

    Contact evaluation counts are sorted (route, count) pairs, including the
    initial state. Routes are diagnostics, not physics or contact-edge counts.
    The optional minimum_coated_surface_gap_m trace uses only edges with
    positive work of adhesion. It is None when no edges are coated.
    """

    node_ids: tuple
    edge_ids: tuple
    saved_steps: np.ndarray
    fiber_positions_m: np.ndarray
    sphere_centers_m: np.ndarray
    sphere_velocities_m_per_s: np.ndarray
    sphere_contact_force_N: np.ndarray
    minimum_surface_gap_m: np.ndarray
    energy_J: np.ndarray
    time_step_s: float
    fiber_dissipation_J: Optional[np.ndarray] = None
    contact_evaluation_counts: tuple = ()
    junction_pairs: tuple = ()
    junction_failure_steps: Optional[np.ndarray] = None
    junction_energy_J: Optional[np.ndarray] = None
    body_seam_stencils: tuple = ()
    body_seam_failure_steps: Optional[np.ndarray] = None
    body_seam_energy_J: Optional[np.ndarray] = None
    minimum_coated_surface_gap_m: Optional[np.ndarray] = None
    sphere_cohesive_force_N: Optional[np.ndarray] = None
    junction_fracture_status: str = "not_applicable"
    junction_fracture_detail: Optional[str] = None

    @property
    def verified_junction_failure_mask(self) -> np.ndarray:
        """Two-grid checked failure/nonfailure labels, not event timing.

        Raw junction_failure_steps remain available as numerical diagnostics.
        Unverified or disagreeing classifications are refused here.
        """
        if self.junction_fracture_status != "two_grid_agreement":
            raise ValueError("point-junction fracture classification is not verified; "
                             "use verify_junction_fracture=True and refine if unresolved")
        return _sealed(self.junction_failure_steps >= 0)

    @property
    def energy_ledger_J(self) -> np.ndarray:
        """Read-only conservation ledger at every step, including the initial state.

        The legacy mechanical subtotal is `energy_J[:, 3]` (kinetic, axial,
        and sphere contact energy). This ledger adds, in order, cumulative
        fiber losses, stored junction energy and cumulative rupture work,
        and stored strand-seam energy and cumulative fracture work.
        It is computed on access and does not establish permanent capture.
        """
        subtotal = self.energy_J[:, 3]
        terms = tuple(pair for pair in (self.fiber_dissipation_J, self.junction_energy_J,
                                        self.body_seam_energy_J) if pair is not None)

        def ledger_rows():
            # Mirror the integrator's succession of compensated sums.
            # A single sum over all columns can round differently.
            for index, value in enumerate(subtotal):
                for pair in terms:
                    value = math.fsum((value, *pair[index]))
                yield value

        return _sealed(np.fromiter(ledger_rows(), dtype=float, count=len(subtotal)))


def _keys(mapping, keys, name):
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a stable-ID mapping")
    if {_id(k, name) for k in mapping} != set(keys):
        raise ValueError(f"{name} must exactly cover graph node IDs")
    return mapping


def _count(value, name, limit):
    if not isinstance(value, Integral) or isinstance(value, bool) or not 1 <= value <= limit:
        raise ValueError(f"{name} must be an integer between 1 and {limit}")
    return int(value)


def _sealed(a):
    # A bytes-backed array cannot be made writeable by callers.
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def simulate_fiber_sphere_adhesion(
    graph, *, nodal_masses_kg, fixed_node_ids, axial_EA_N,
    sphere_center_m, sphere_velocity_m_per_s, sphere_mass_kg,
    sphere_radius_m, contact_kappa_N_per_m2, work_per_length_J_per_m,
    interaction_range_m, time_step_s, steps, save_every=10,
    nodal_velocities_m_per_s=None,
    fiber_drag_rate_per_s=0., fiber_axial_eta_A_N_s=0.,
    contact_integration="reference", edge_work_overrides_J_per_m=None,
    junction_pairs=None, junction_material=None,
    body_seam_stencils=None, body_seam_material=None, body_seam_shear_weight=.38,
    body_seam_compression_ratio=1., record_cohesive_force=False,
    verify_junction_fracture=False,
):
    """Advance axial fibers and a free sphere under soft contact.

    Graph coordinates and radii are metres. Fibers are straight axial springs
    with tensile/compressive force, no bending, and rest lengths taken from the
    input graph. Zero work per length disables attraction, not repulsion.
    Fiber anchors do no work. Optional mass-proportional fiber drag (s⁻¹)
    and axial Kelvin–Voigt viscosity ηA (N·s) act only on the fibers.
    The dashpot coefficient on each edge is ηA divided by its rest length.
    Both coefficients default to zero; neither damps the sphere directly.
    There is no gravity, friction, or fiber–fiber contact. Optional strand
    seams allow fracture at preselected sites, not arbitrary fiber-body
    fracture.
    Optional point junctions connect distinct stable graph nodes initially at
    the same position. Each obeys a shared BilinearPointJunction material. The
    same input graph is never mutated. Junctions irreversibly lose force as
    the pair separates and do not reattach. Junction traces contain stored
    energy and cumulative fracture work, and failure steps use -1 if intact.
    The existing energy columns still describe the same three terms. Both
    junction columns must be included separately in the full energy ledger.
    Energy columns remain kinetic, axial, contact, and their mechanical sum.
    The two cumulative fiber_dissipation_J columns are drag and axial loss
    per step. Use the result's energy_ledger_J for the full numerical ledger,
    including optional junction and strand-seam energy and work.
    The solver refuses residuals above 0.1% of the initial absolute energy
    components and overly coarse dissipative substeps. For a free system
    with point junctions and no external fiber drag, the check uses the
    initial center-of-mass velocity frame; output energies stay in the lab
    frame. Each point junction also has a separate cumulative absolute
    trapezoidal work defect bound of 0.1% of its fracture work.
    These numerical guards do not certify fracture timing or classification.
    Raw junction_failure_steps are numerical events, not verified labels.
    For point junctions without strand seams, set verify_junction_fracture=True
    to repeat the same duration at half the step size. If failure masks differ,
    or the refined integration is refused, junction_fracture_status is
    "unresolved"; the checked label property refuses access. Agreement on two
    grids is not proof of full time convergence or event timing accuracy.
    Relative sphere/fiber movement per drift is bounded by 20% of the
    smallest contact scale (the effective radius, or the shorter cohesive
    range when active). This is not continuous collision detection; refine
    the time step for grazing events and convergence.
    The default contact integration is the reference. Set contact_integration
    to "checked_gauss" to try paired fixed-order Gauss rules on well-resolved
    adhesive segments, with reference fallback. Rule agreement is a numerical
    diagnostic, not a rigorous error bound. An optional mapping
    edge_work_overrides_J_per_m overrides attraction by stable edge ID.
    Missing edges use work_per_length_J_per_m; zero on an edge only
    disables attraction. The optional quadrature respects each edge coating.
    For a dry run with strand seams, a single state may use extra reference
    evaluations, while the sum across the trajectory is bounded. Exceeding
    either budget refuses the run rather than dropping contact forces.
    Set record_cohesive_force=True for the signed force on the sphere due
    to the cohesive potential alone. The combined force stays available
    in sphere_contact_force_N. This is not a capture metric.
    """
    if not isinstance(verify_junction_fracture, bool):
        raise TypeError("verify_junction_fracture must be a boolean")
    if verify_junction_fracture and (junction_pairs is None or junction_material is None
                                    or body_seam_stencils is not None or body_seam_material is not None):
        raise ValueError("point-junction fracture verification requires junctions without strand seams")
    if not isinstance(record_cohesive_force,bool):
        raise TypeError("record_cohesive_force must be a boolean")
    if not isinstance(contact_integration,str) or contact_integration not in ("reference","checked_gauss"):
        raise ValueError("contact_integration must be 'reference' or 'checked_gauss'")
    if not isinstance(graph, StructureGraph) or graph.dimension != 3:
        raise TypeError("expected a three-dimensional StructureGraph")
    n = len(graph.nodes)
    e = len(graph.edges)
    if not 2 <= n <= MAX_NODES or not 1 <= e <= MAX_EDGES:
        raise ValueError("fiber/sphere dynamics graph size exceeds the supported range")
    steps = _count(steps, "steps", MAX_STEPS)
    save_every = _count(save_every, "save_every", MAX_STEPS)
    if e * steps > MAX_STEP_EDGES or (2 + steps // save_every) * n * 3 > MAX_SAVED_POSITION_VALUES:
        raise ValueError("requested work or saved positions exceed the supported budget")
    h = _number(time_step_s, "time_step_s", lower=1e-9, upper=1e-3)
    ea = _number(axial_EA_N, "axial_EA_N", lower=1e-9, upper=1e3)
    radius = _number(sphere_radius_m, "sphere_radius_m", lower=1e-9, upper=.01)
    ms = _number(sphere_mass_kg, "sphere_mass_kg", lower=1e-12, upper=1.)
    w = _number(work_per_length_J_per_m, "work_per_length_J_per_m", lower=0, upper=1.)
    ell = _number(interaction_range_m, "interaction_range_m", lower=1e-9, upper=.01)
    drag = _number(fiber_drag_rate_per_s, "fiber_drag_rate_per_s", lower=0., upper=1e6)
    eta_A = _number(fiber_axial_eta_A_N_s, "fiber_axial_eta_A_N_s", lower=0., upper=1.)
    ids = tuple(graph.nodes)
    edge_ids = tuple(graph.edges)
    material_work = None
    if edge_work_overrides_J_per_m is not None:
        if not isinstance(edge_work_overrides_J_per_m, Mapping):
            raise TypeError("edge_work_overrides_J_per_m must be a mapping")
        recognized = set(edge_ids)
        explicit = {}
        for key, raw in edge_work_overrides_J_per_m.items():
            edge = _id(key, "adhesion edge ID")
            if edge not in recognized or edge in explicit:
                raise ValueError("edge adhesion override refers to an invalid edge ID")
            explicit[edge] = _number(raw, "edge work of adhesion", lower=0., upper=1.)
        field = {edge: explicit.get(edge,w) for edge in edge_ids}
        values = set(field.values())
        if len(values) == 1:
            w = next(iter(values))
        else:
            material_work = field
    masses = _keys(nodal_masses_kg, ids, "nodal_masses_kg")
    mass = np.array([_number(masses[i], "node mass", lower=1e-14, upper=1.) for i in ids]+[ms])
    if nodal_velocities_m_per_s is None:
        v = np.zeros((n+1, 3))
    else:
        init = _keys(nodal_velocities_m_per_s, ids, "nodal_velocities_m_per_s")
        v = np.asarray([_vector(init[i], "initial fiber velocity") for i in ids]+[(0., 0., 0.)])
    v[-1] = _vector(sphere_velocity_m_per_s, "initial sphere velocity")
    x = np.asarray([_vector(graph.nodes[i].position, "fiber position") for i in ids]+[
                   _vector(sphere_center_m, "sphere center")])
    row = {k:i for i,k in enumerate(ids)}
    junctions = None
    if junction_pairs is not None or junction_material is not None:
        junctions = PointJunctions(junction_pairs, row, x, junction_material)
        if (e + len(junctions.ids))*steps > MAX_STEP_EDGES:
            raise ValueError("requested edge and junction work exceeds the supported budget")
    body_seams = None
    if body_seam_stencils is not None or body_seam_material is not None:
        from ._cohesive_strand import BodySeams
        body_seams = BodySeams(body_seam_stencils, row, x, body_seam_material,
                               body_seam_shear_weight, body_seam_compression_ratio, graph,
                               () if junctions is None else junctions.ids)
        if (e + (0 if junctions is None else len(junctions.ids)) + len(body_seams.ids))*steps > MAX_STEP_EDGES:
            raise ValueError("combined fracture work budget exceeded")
    fixed = tuple(_id(k, "fixed node ID") for k in fixed_node_ids)
    if not set(fixed).issubset(row) or len(set(fixed)) != len(fixed):
        raise ValueError("fixed_node_ids must contain distinct graph node IDs")
    anchored = np.asarray([row[k] for k in fixed], dtype=int)
    if np.any(v[anchored] != 0.):
        raise ValueError("fixed nodes must have zero initial velocity")
    support = x[anchored].copy()
    # Only a free system with no lab-frame drag has this Galilean symmetry.
    # Anchored systems or externally dissipative motion retain lab energy.
    relative_energy = junctions is not None and not len(anchored) and not drag
    center_velocity = (np.sum(mass[:,None]*v, axis=0)/float(mass.sum())
                       if relative_energy else None)
    edges = [graph.edges[i] for i in edge_ids]
    a,b = np.array([(row[e.node_i],row[e.node_j]) for e in edges],dtype=int).T
    rest = np.linalg.norm(x[b]-x[a],axis=1)
    common = dict(sphere_radius=radius,kappa=contact_kappa_N_per_m2,units="SI",
                  reference_lengths=dict(zip(edge_ids,rest)))
    if np.any(rest < 1e-9):
        raise ValueError("fiber reference length is below the supported minimum")
    try:
        _require_gradual_underflow()
    except _SubnormalRoundoffError as exc:
        raise ValueError(
            "fiber adhesion requires gradual binary64 underflow; "
            "run in a fresh Python process if another native backend changed it"
        ) from exc
    # A strand-fracture run can encounter several shallow contacts at one node.
    # Allow exact evaluation of the cluster while preserving the original
    # total reference-work budget of the dry dynamics calculation.
    seam_reference_budget = ((steps + 1) * DEFAULT_FALLBACK_EDGES
                             if body_seams is not None and not w and material_work is None
                             else None)
    seam_reference_work = 0
    if material_work is not None:
        from ._edge_adhesion_material import MaterialBroadphaseContact
        model = MaterialBroadphaseContact(
            graph, work_per_length=w, interaction_range=ell,
            edge_work_overrides=material_work, **common,
        )
    elif w:
        model = BroadphaseCohesiveInterface(graph,work_per_length=w,interaction_range=ell,**common)
    else:
        model = NumpyAffineSphereContact(
            graph, **common,
            max_reference_edges=(MAX_SEAM_REFERENCE_EDGES_PER_STATE
                                 if seam_reference_budget is not None else DEFAULT_FALLBACK_EDGES),
        )
    radii = np.asarray([float(e.radius) for e in edges])
    guarded = None
    if contact_integration == "checked_gauss" and (w > 0. or material_work is not None):
        from ._guarded_sphere_contact import GuardedContact

        edge_work = None if material_work is None else np.array(
            [material_work[i] for i in edge_ids])
        guarded = GuardedContact(model, ids, a, b, radii, rest, radius,
                                 model.reference.kappa, w, ell, edge_work=edge_work,
                                 record_cohesive_force=record_cohesive_force)

    contact_scale = radius + float(np.min(radii))
    if w or material_work is not None:
        contact_scale = min(contact_scale, ell)
    maximum_drift = MAX_RELATIVE_CONTACT_DRIFT * contact_scale
    incidence = np.bincount(a,weights=ea/rest,minlength=n)+np.bincount(b,weights=ea/rest,minlength=n)
    if junctions is not None:
        incidence += junctions.incidence(n)
    if body_seams is not None:
        incidence += body_seams.stiffness(n)
    if h * math.sqrt(float(np.max(2*incidence/mass[:-1]))) > .35:
        raise ValueError("time step exceeds the axial stiffness/inertia preflight bound")

    damping = None
    if drag or eta_A:
        from ._fiber_dissipation import FiberDissipation

        damping = FiberDissipation(a, b, rest, mass, anchored, h, drag, eta_A)

    coated = None if material_work is None else np.array(
        [material_work[i] > 0. for i in edge_ids], dtype=bool)
    coated_gap = None if coated is None else np.empty(steps + 1)
    # Only bypass the guarded evaluator's native fallback outside all
    # attractive supports. The ordinary guarded domain remains unchanged.
    repulsive_only = None
    if guarded is not None and not guarded.static and coated is not None and not w:
        repulsive_only = NumpyAffineSphereContact(graph, **common)
    cohesive_force = np.zeros((steps + 1,3)) if record_cohesive_force else None

    def evaluate(points, step):
        nonlocal seam_reference_work
        delta=points[b]-points[a]
        span=np.linalg.norm(delta,axis=1)
        if not np.isfinite(points).all() or np.any(span < .5*rest):
            raise ValueError("contact dynamics left the bounded geometry domain")
        inc=span-rest
        f0=delta*(ea*inc/(rest*span))[:,None]
        f=np.stack([np.bincount(a,weights=f0[:,k],minlength=n+1)
                    -np.bincount(b,weights=f0[:,k],minlength=n+1) for k in range(3)],axis=1)
        q=np.clip(np.sum((points[-1]-points[a])*delta,axis=1)/(span**2),0.,1.)
        surface_gaps = np.linalg.norm(points[-1]-points[a]-q[:,None]*delta,axis=1)-radius-radii
        gap = float(np.min(surface_gaps))
        coated_distance = (None if coated is None else
                           float(np.min(surface_gaps, where=coated, initial=np.inf)))
        # The closest point on the finite segment bounds every other point.
        # Keep a margin at the support boundary for binary64 geometry in SI.
        repulsion = None
        if repulsive_only is not None and coated_distance > ell + 1e-12:
            try:
                repulsion = repulsive_only.evaluate_summary_array(
                    points[:-1], node_ids=ids, center=points[-1])
            except ContactRefusal:
                # The vector kernel has a narrower numerical work budget.
                # Retain the admitted native path when it declines a step.
                pass
        if repulsion is not None:
            route = "repulsive_outside_coating"
            guarded.routes[route] = guarded.routes.get(route, 0) + 1
            energy, sphere_force, nodal = repulsion.energy, repulsion.sphere_force, repulsion.node_forces
        elif not w and material_work is None:
            contact = model.evaluate_summary_array(points[:-1], node_ids=ids, center=points[-1])
            if seam_reference_budget is not None:
                seam_reference_work += contact.coverage.reference
                if seam_reference_work > seam_reference_budget:
                    raise ContactRefusal("cumulative fracture contact reference budget exceeded; no partial trajectory")
            energy, sphere_force, nodal = contact.energy, contact.sphere_force, contact.node_forces
        elif guarded is None:
            contact=model.evaluate(dict(zip(ids,points[:-1])),points[-1])
            energy, sphere_force = contact.energy, contact.sphere_force
            nodal = np.asarray([contact.node_forces[i] for i in ids])
            if cohesive_force is not None and (w > 0. or material_work is not None):
                cohesive_force[step] = contact.cohesive_sphere_force
        else:
            energy, sphere_force, nodal = guarded.evaluate(points[:-1],points[-1])
            if cohesive_force is not None:
                cohesive_force[step] = guarded.last_cohesive_force
        f[-1]=sphere_force
        f[:-1]+=nodal
        joint_elastic = 0. if junctions is None else junctions.accept(points, f, step)
        body_elastic = 0. if body_seams is None else body_seams.accept(points,f,step)
        f[anchored]=0.
        if coated_gap is not None:
            coated_gap[step] = coated_distance
        return f/mass[:,None], .5*ea*float(np.dot(inc,inc/rest)), energy, sphere_force, gap, joint_elastic, body_elastic

    steps_saved=sorted({*range(0,steps+1,save_every),steps})
    saved=np.empty((len(steps_saved),n,3))
    centers,velocities,contact_force=(np.empty((steps+1,3)) for _ in range(3))
    gap,energies=np.empty(steps+1),np.empty((steps+1,4))
    losses = np.zeros((steps + 1, 2))
    joint_energy = None if junctions is None else np.empty((steps+1,2))
    body_energy = None if body_seams is None else np.empty((steps+1,2))
    accel,elastic,contact,f,d,joint_elastic,body_elastic=evaluate(x,0)
    j=0
    begin=0
    if (guarded is not None and material_work is None and damping is None and
            junctions is None and body_seams is None and
            guarded.routes == {"proven-zero": 1} and not np.any(v[:-1]) and
            not np.any(accel) and not elastic and not contact and
            np.linalg.norm(h*v[-1]) <= maximum_drift):
        step=h*v[-1]
        begin=guarded._resting_prefix_steps(x[:-1],x[-1],step,steps,d)
        if begin:
            path=np.empty((begin+1,3))
            path[0]=x[-1]
            path[1:]=step
            np.add.accumulate(path,axis=0,out=path)
            centers[:begin]=path[:-1]
            velocities[:begin]=v[-1]
            contact_force[:begin]=0.
            kinetic=.5*float(np.sum(mass[:,None]*v*v))
            initial_total=kinetic
            budget=MAX_RELATIVE_ENERGY_DRIFT*kinetic
            energies[:begin]=(kinetic,0.,0.,kinetic)
            delta=x[b]-x[a]
            span=np.linalg.norm(delta,axis=1)
            for k in range(begin):
                p0=path[k]-x[a]
                q0=np.clip(np.sum(p0*delta,axis=1)/(span**2),0.,1.)
                gap[k]=float(np.min(np.linalg.norm(p0-q0[:,None]*delta,axis=1)-radius-radii))
            j=int(np.searchsorted(steps_saved,begin))
            saved[:j]=x[:-1]
            # Count skipped states explicitly instead of attributing them
            # to per-state quadrature; the resumed state uses evaluate.
            guarded.routes["certified-free-flight"]=begin-1
            x[-1]=path[-1]
            accel,elastic,contact,f,d,joint_elastic,body_elastic=evaluate(x,begin)
    for k in range(begin,steps+1):
        if k==steps_saved[j]:
            saved[j]=x[:-1];j+=1
        centers[k],velocities[k],contact_force[k],gap[k]=x[-1],v[-1],f,d
        kinetic=.5*float(np.sum(mass[:,None]*v*v))
        total=math.fsum((kinetic,elastic,contact))
        ledger = total
        if damping is not None:
            losses[k] = damping.drag_work, damping.axial_work
            ledger = math.fsum((total, damping.drag_work, damping.axial_work))
        if junctions is not None:
            joint_energy[k] = joint_elastic,junctions.spent
            ledger = math.fsum((ledger,joint_elastic,junctions.spent))
        if body_seams is not None:
            body_energy[k] = body_elastic,body_seams.spent
            ledger = math.fsum((ledger,body_elastic,body_seams.spent))
        check_kinetic = kinetic
        check_ledger = ledger
        if relative_energy:
            # Compute directly in this frame, not by subtracting two large
            # kinetic totals; the latter erases the weak internal energy.
            relative_velocity = v - center_velocity
            check_kinetic = .5*float(np.sum(mass[:,None]*relative_velocity**2))
            check_ledger = math.fsum((check_kinetic, elastic, contact))
            if damping is not None:
                check_ledger = math.fsum((check_ledger, damping.drag_work, damping.axial_work))
            check_ledger = math.fsum((check_ledger, joint_elastic, junctions.spent))
            if body_seams is not None:
                check_ledger = math.fsum((check_ledger, body_elastic, body_seams.spent))
        if k==0:
            initial_total=check_ledger
            budget=MAX_RELATIVE_ENERGY_DRIFT*math.fsum((check_kinetic,abs(elastic),abs(contact),
                                                        joint_elastic,body_elastic))
        elif not math.isfinite(check_ledger) or abs(check_ledger-initial_total)>budget:
            raise ValueError("contact energy drift exceeds the integration budget; reduce time_step_s")
        energies[k]=(kinetic,elastic,contact,total)
        if k==steps:
            break
        if damping is not None:
            damping.apply(x, v)
        half=v+.5*h*accel
        shift=h*half
        check_shift = shift-h*center_velocity if relative_energy else shift
        endpoint_limit=float(np.max(np.linalg.norm(check_shift[:-1],axis=1)))
        sphere_limit=float(np.linalg.norm(check_shift[-1]))
        if not math.isfinite(endpoint_limit+sphere_limit) or endpoint_limit+sphere_limit>maximum_drift:
            raise ValueError("relative contact movement exceeds the timestep budget; reduce time_step_s")
        if body_seams is not None:
            body_seams.check_drift(x,shift)
        x=x+shift
        x[anchored]=support
        accel,elastic,contact,f,d,joint_elastic,body_elastic=evaluate(x,k+1)
        v=half+.5*h*accel
        v[anchored]=0.
        if damping is not None:
            damping.apply(x, v, reverse=True)
    if not all(np.isfinite(a).all() for a in (centers,velocities,contact_force,gap,energies,saved)):
        raise ValueError("contact dynamics returned nonfinite results")
    sealed_gap = _sealed(gap)
    arrays = map(_sealed, (np.asarray(steps_saved), saved, centers, velocities, contact_force))
    counts = (("reference", steps + 1),) if guarded is None else tuple(sorted(guarded.routes.items()))
    extras = {}
    if cohesive_force is not None:
        if not np.isfinite(cohesive_force).all():
            raise ValueError("contact dynamics returned a nonfinite cohesive force")
        extras["sphere_cohesive_force_N"] = _sealed(cohesive_force)
    if coated_gap is not None:
        if not np.isfinite(coated_gap).all():
            raise ValueError("contact dynamics returned a nonfinite coated gap trace")
        extras["minimum_coated_surface_gap_m"] = _sealed(coated_gap)
    elif w > 0.:
        extras["minimum_coated_surface_gap_m"] = sealed_gap
    if junctions is not None:
        extras.update(junction_pairs=junctions.ids,
                      junction_failure_steps=_sealed(junctions.failure_step),
                      junction_energy_J=_sealed(joint_energy),
                      junction_fracture_status="unverified")
    if body_seams is not None:
        extras.update(body_seam_stencils=body_seams.stencils,
                      body_seam_failure_steps=_sealed(body_seams.steps),
                      body_seam_energy_J=_sealed(body_energy))
    result = FiberSphereAdhesionResult(ids, edge_ids, *arrays, sealed_gap, _sealed(energies),
                                      h, _sealed(losses), counts, **extras)
    if not verify_junction_fracture:
        return result
    # The refined run has the same duration, geometry, loads and material.
    # Existing per-run size, stability, contact and energy guards still apply.
    try:
        fine = simulate_fiber_sphere_adhesion(
            graph, nodal_masses_kg=nodal_masses_kg, fixed_node_ids=fixed,
            axial_EA_N=axial_EA_N, sphere_center_m=sphere_center_m,
            sphere_velocity_m_per_s=sphere_velocity_m_per_s,
            sphere_mass_kg=sphere_mass_kg, sphere_radius_m=sphere_radius_m,
            contact_kappa_N_per_m2=contact_kappa_N_per_m2,
            work_per_length_J_per_m=work_per_length_J_per_m,
            interaction_range_m=interaction_range_m, time_step_s=h/2,
            steps=2*steps, save_every=min(2*save_every, MAX_STEPS),
            nodal_velocities_m_per_s=nodal_velocities_m_per_s,
            fiber_drag_rate_per_s=fiber_drag_rate_per_s,
            fiber_axial_eta_A_N_s=fiber_axial_eta_A_N_s,
            contact_integration=contact_integration,
            edge_work_overrides_J_per_m=edge_work_overrides_J_per_m,
            junction_pairs=junctions.ids, junction_material=junction_material,
            record_cohesive_force=record_cohesive_force,
            verify_junction_fracture=False)
    except (ValueError, ContactRefusal) as exc:
        return replace(result, junction_fracture_status="unresolved",
                       junction_fracture_detail=f"half-step integration refused: {exc}")
    if (fine.junction_pairs != result.junction_pairs or
            not np.array_equal(fine.junction_failure_steps >= 0,
                               result.junction_failure_steps >= 0)):
        return replace(result, junction_fracture_status="unresolved",
                       junction_fracture_detail="failure masks disagree at half the step size")
    return replace(result, junction_fracture_status="two_grid_agreement",
                   junction_fracture_detail="failure/nonfailure masks agree on two time grids; timing not certified")
