import math
from importlib import import_module

import pytest

from fibernet.examples import tet4_solid_to_pore_flow as example


def test_open_pressure_refinement_is_opt_in(capsys):
    with pytest.raises(SystemExit) as exit:
        example.main(['--refined'])
    assert exit.value.code == 2
    assert '--refined requires --open-pressure' in capsys.readouterr().err


def test_real_open_pressure_equal_grip_reaction():
    try:
        import_module('ngsolve')
        import_module('pyamg')
    except (ImportError, OSError):
        pytest.skip('optional NGSolve and PyAMG runtimes required')
    response = example.compare_open_pressure()
    assert response['solid_tetrahedra'] == 84
    assert response['pore_tetrahedra'] == 2268
    assert response['pressure_drop_Pa'] == .0035
    a, b = response['cases']
    assert [a['young_modulus_Pa'], b['young_modulus_Pa']] == [1e9, 2e9]
    assert math.isclose(a['grip_stroke_m'], 2*b['grip_stroke_m'], rel_tol=5e-10)
    assert a['relative_flow_change'] < b['relative_flow_change'] < 0.
    for case in (response['baseline'], a, b):
        assert case['cap_outward_flow_m3_s'][0] < 0 < case['cap_outward_flow_m3_s'][1]
        assert case['cap_mass_relative_error'] < 1e-8
        assert case['pressure_work_relative_error'] < 1e-8
    for case in (a,b):
        assert math.isclose(case['grip_reaction_N'], .6, rel_tol=2e-10)
        assert math.isclose(case['relative_flow_change'],
                            case['flow_m3_s']/response['baseline']['flow_m3_s']-1)
