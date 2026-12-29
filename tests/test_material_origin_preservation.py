"""Runtime material origin is preserved in detached edits."""
import pytest
import fibernet as fn

def test_material_edit_preserves_known_and_unknown_runtime_origin():
    mat=fn.Material(youngs_modulus=1e9,poissons_ratio=.25)
    graph=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.],[2.,0.]],[[0,1],[1,2]])
    for edge in graph.edges.values():edge.material=mat.copy()
    for derived in (graph.with_edge_materials(density=1500.),
                    graph.with_edge_materials(mat),
                    graph.with_edge_materials(mat,density=1500.)):
        for edge in derived.edges.values():
            edge.material.youngs_modulus=2e9
            assert edge.material.shear_modulus==8e8
    # Numeric archived G remains unknown; nonelastic editing cannot invent source.
    restored=fn.StructureGraph.from_dict(graph.to_dict()).with_edge_materials(density=1500.)
    with pytest.warns(UserWarning,match='unknown provenance'):
        restored.edges[0].material.youngs_modulus=2e9
    assert restored.edges[0].material.shear_modulus==4e8
    # Explicit G edits are still explicit, even if numerically equal to derived.
    explicit=graph.with_edge_materials(shear_modulus=4e8)
    explicit.edges[0].material.youngs_modulus=2e9
    assert explicit.edges[0].material.shear_modulus==4e8


def test_known_derived_float32_material_uses_normalized_elastic_constants():
    import numpy as np
    template=fn.Material(youngs_modulus=np.float32(4e6),poissons_ratio=np.float32(.3))
    g=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.]],[[0,1]])
    h=g.with_edge_materials(template,density=1300.)
    material=h.edges[0].material
    expected=float(template.youngs_modulus)/(2*(1+float(template.poissons_ratio)))
    assert material.shear_modulus==expected
    lam,mu=material.get_lame_parameters()
    assert lam+2*mu/3==pytest.approx(material.bulk_modulus,rel=1e-14)
