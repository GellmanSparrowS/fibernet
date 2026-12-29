import copy
import pytest
import fibernet as fn

def test_derived_material_edits_and_numeric_roundtrip_keep_physical_relation():
    m=fn.Material(youngs_modulus=1e9,poissons_ratio=.25,extra={'labels':[1]})
    for material in (m,m.copy(),copy.deepcopy(m)):
        material.youngs_modulus=2e9
        lam,mu=material.get_lame_parameters()
        assert mu==8e8 and lam+2*mu/3==pytest.approx(material.bulk_modulus)
        material.poissons_ratio=.3
        assert material.shear_modulus==pytest.approx(2e9/2.6)
        exported=material.to_dict()
        exported['extra']['labels'].append(2)
        assert material.extra['labels']==[1]
        r=fn.Material.from_dict(material.to_dict())
        assert r.get_lame_parameters()==material.get_lame_parameters()
        # Numerical archived G has no reliable derived-vs-explicit provenance.
        with pytest.warns(UserWarning,match='unknown provenance'):
            r.youngs_modulus *= 2
        assert r.shear_modulus==material.shear_modulus
        with pytest.raises(ValueError,match='consistent'):
            r.get_lame_parameters()

def test_explicit_shear_never_silently_rederived():
    m=fn.Material(youngs_modulus=1e9,poissons_ratio=.25,shear_modulus=4e8)
    m.youngs_modulus=2e9
    assert m.shear_modulus==4e8
    with pytest.raises(ValueError,match='consistent'):m.get_lame_parameters()
    m.shear_modulus=8e8
    assert m.get_lame_parameters()[1]==8e8

def test_checked_graph_material_edit_and_builtin_preset():
    from fibernet.core.material import get_material
    m=get_material('steel')
    e=m.youngs_modulus;g0=m.shear_modulus
    m.youngs_modulus=e*2
    assert m.shear_modulus==pytest.approx(g0*2)
    graph=fn.StructureGraph.from_numpy([[0.,0.],[1.,0.]],[[0,1]])
    graph.edges[0].material=m
    g=fn.StructureGraph.from_dict(graph.to_dict())
    variant=g.with_edge_materials(youngs_modulus=e)
    assert variant.edges[0].material.shear_modulus==pytest.approx(g0)
    assert g.edges[0].material.shear_modulus==pytest.approx(g0*2)
