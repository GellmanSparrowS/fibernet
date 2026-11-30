"""Per-edge work of adhesion for fiber–sphere contact."""
from collections.abc import Mapping
from types import MappingProxyType

from .affine_sphere_contact import _id, _require
from .cohesive_broadphase import BroadphaseCohesiveInterface
from .cohesive_interface import ConservativeCohesiveInterface, _parameters


class MaterialContact(ConservativeCohesiveInterface):
    """Select the interface work by stable edge ID in the scalar evaluator."""

    def __init__(self, graph, *, sphere_radius, kappa, reference_lengths, units,
                 work_per_length, interaction_range, edge_work_overrides):
        super().__init__(graph, sphere_radius=sphere_radius, kappa=kappa,
                         reference_lengths=reference_lengths, units=units,
                         work_per_length=work_per_length, interaction_range=interaction_range)
        edge_ids = {edge.edge_id for edge in self.reference.physical_edges}
        _require(isinstance(edge_work_overrides, Mapping), "edge work must be an edge-ID mapping")
        values = {}
        for key, val in edge_work_overrides.items():
            edge_id = _id(key, "adhesion edge ID")
            _require(edge_id in edge_ids and edge_id not in values, "adhesion edge ID is invalid")
            values[edge_id] = _parameters(val, self.interaction_range)[0]
        self.by_edge = MappingProxyType(values)
        self._active = any(values.get(i, self.work_per_length) > 0. for i in edge_ids)

    def _has_adhesion(self):
        return self._active

    def _work_for_edge(self, edge_id):
        return self.by_edge.get(edge_id, self.work_per_length)

class MaterialBroadphaseContact(BroadphaseCohesiveInterface):
    """Reuse conservative support culling with an immutable edge work field."""

    def __init__(self, *args, **kwargs):
        self._initialize(MaterialContact(*args, **kwargs))
