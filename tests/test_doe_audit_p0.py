"""Numerical regressions for FN-AUD-135/136."""
import json
import numpy as np
import pytest
from fibernet import gen
from fibernet.doe import DesignOfExperiments as DOE

BASE = dict(num_fibers=20, box_size=50., fiber_length=5., ensure_connected=False)
PARAMS = {'num_fibers': [20,22,24,26,28], 'radius': [.1,.2]}

def centerlines(g):
    return np.stack([f.centerline for f in g.fibers])

@pytest.mark.parametrize('mode', ['partial','all','nan','inf','typo'])
def test_135_invalid_observations_not_zero(mode):
    def response(g):
        omit = g.fibers[0].radius > .15
        if mode == 'all' or (mode == 'partial' and omit):
            return {}
        if mode == 'typo':
            return {'lenght':g.total_length}
        if omit and mode=='nan':
            return {'length':np.nan}
        if omit and mode=='inf':
            return {'length':np.inf}
        return {'length':g.total_length}
    doe=DOE(gen.random_straight_2d, BASE, response)
    result=doe.grid_search(PARAMS,seed=5)
    with pytest.raises(ValueError, match=r'row \d+: .*length'):
        doe.sensitivity_analysis(result,'length')

def test_135_real_zeros_and_actual_variation():
    doe=DOE(gen.random_straight_2d, BASE, lambda g:{'length':g.total_length-100})
    result=doe.grid_search(PARAMS,seed=5)
    assert result.results[0].outputs['length']==pytest.approx(0)
    assert doe.sensitivity_analysis(result,'length')==pytest.approx({'num_fibers':1.,'radius':0.},abs=1e-12)
    constant=doe.grid_search({'radius':[.1]},seed=5)
    with pytest.raises(ValueError,match='undefined'):
        doe.sensitivity_analysis(constant,'length')
    doe=DOE(gen.random_straight_2d,BASE,lambda g:{'length':g.total_length})
    constant_factor=doe.grid_search({'num_fibers':[20,22], 'radius':[.1]},seed=5)
    with pytest.raises(ValueError,match='radius.*undefined'):
        doe.sensitivity_analysis(constant_factor,'length')

@pytest.mark.parametrize('method',['grid_search','random_search','latin_hypercube'])
def test_136_seed_conflict_rejected(method):
    ranges={'seed':[10,17]} if method=='grid_search' else {'seed':(10.,17.)}
    doe=DOE(gen.random_straight_2d,BASE)
    with pytest.raises(ValueError,match='seed conflicts'):
        getattr(doe,method)(ranges,seed=123)

@pytest.mark.parametrize('method',['latin_hypercube','random_search'])
def test_136_exact_geometry_replay(method):
    doe=DOE(gen.random_straight_2d,BASE)
    state=np.random.get_state()
    sweep=getattr(doe,method)({'num_fibers':(20.,21.)},num_samples=12,seed=42)
    newstate=np.random.get_state()
    np.testing.assert_array_equal(state[1],newstate[1])
    assert state[2:]==newstate[2:]
    saved=json.loads(json.dumps(sweep.to_dict()))
    for i, row in enumerate(saved['results']):
        assert row['row_index']==i
        effective=row['effective_parameters']
        assert isinstance(effective['num_fibers'],int)
        assert effective['seed']==42+i
        np.testing.assert_array_equal(centerlines(gen.random_straight_2d(**effective)),centerlines(sweep.results[i].network))

def test_136_grid_replay_and_common_random_numbers():
    doe=DOE(gen.random_straight_2d,BASE)
    for sweep in (doe.grid_search({'seed':list(range(10,18))}),
                  doe.grid_search({'radius':[.1,.2]},seed=23),
                  doe.grid_search({'radius':[.1,.2]})):
        for row in sweep.results:
            np.testing.assert_array_equal(centerlines(gen.random_straight_2d(**row.effective_parameters)),centerlines(row.network))
    shared=doe.grid_search({'radius':[.1,.2]},seed=23)
    np.testing.assert_array_equal(centerlines(shared.results[0].network),centerlines(shared.results[1].network))

def test_136_failure_record_and_output_collision():
    doe=DOE(gen.random_straight_2d,BASE,lambda g:{'radius':0.})
    with pytest.warns(UserWarning):
        s=doe.grid_search({'radius':[.1,-1.]},seed=5)
    assert len(s.results)==len(s.failures)==1
    assert s.failures[0]['row_index']==1 and s.failures[0]['effective_parameters']['radius']==-1.
    with pytest.raises(ValueError,match='failed rows'):
        doe.sensitivity_analysis(s,'radius')
    pytest.importorskip('pandas')
    with pytest.raises(ValueError,match='collision'):
        s.to_dataframe()

def test_136_typed_effective_json_roundtrip():
    from fibernet import Material
    from fibernet.core.fiber import CrossSection
    from fibernet.doe import decode_effective_parameters
    def generator(num_fibers=np.int64(20), material=Material(youngs_modulus=2e9),
                  box_size=np.array([50.,60.], dtype=np.float32),
                  section=CrossSection.CIRCULAR, extra=(1,2), seed=None):
        assert type(material) is Material
        assert type(num_fibers) is np.int64
        assert box_size.dtype == np.float32
        assert section is CrossSection.CIRCULAR
        assert type(extra) is tuple
        return gen.random_straight_2d(num_fibers=num_fibers, material=material,
                box_size=box_size, seed=seed, ensure_connected=False)
    s=DOE(generator,{}).grid_search({},seed=23)
    record=json.loads(json.dumps(s.to_dict(),allow_nan=False))['results'][0]
    p=decode_effective_parameters(record['effective_parameters'])
    np.testing.assert_array_equal(centerlines(generator(**p)), centerlines(s.results[0].network))
    assert p['material'].youngs_modulus==2e9
    assert p['box_size'].dtype==np.float32
    assert p['num_fibers'].dtype==np.int64

def test_136_unknown_effective_parameter_raises_contextual_error():
    def generator(opaque=object(), seed=None):
        return gen.random_straight_2d(num_fibers=20,seed=seed)
    s=DOE(generator,{}).grid_search({},seed=23)
    assert len(s.results)==1
    with pytest.raises(TypeError,match=r'row 0: effective_parameters.opaque'):
        s.to_dict()

def test_136_unsupported_seed_callable_preserves_failure_and_serializes():
    from fibernet.core.fiber import CrossSection
    from fibernet.doe import decode_effective_parameters
    def generator(x, section=CrossSection.CIRCULAR):
        return gen.random_straight_2d(num_fibers=20,seed=x)
    with pytest.warns(UserWarning,match='unexpected keyword'):
        s=DOE(generator,{}).grid_search({'x':[3]},seed=42)
    assert len(s.results)==0
    failure=json.loads(json.dumps(s.to_dict(),allow_nan=False))['failures'][0]
    effective=decode_effective_parameters(failure['effective_parameters'])
    assert effective['seed']==42 and effective['section'] is CrossSection.CIRCULAR
    with pytest.raises(ValueError,match='unsupported effective parameter type'):
        decode_effective_parameters({'x':{'__fibernet_doe_type__':'arbitrary.module'}})

def test_136_anisotropic_material_preserves_tensor_dtype_and_extra():
    from fibernet import Material
    from fibernet.doe import decode_effective_parameters
    from fibernet.doe import ExperimentResult
    tensor=np.eye(6,dtype=np.float32)
    mat=Material(stiffness_tensor=tensor, extra={'tag':np.uint64(2**63)})
    record=ExperimentResult(effective_parameters={'material':mat},row_index=1)
    recovered=decode_effective_parameters(json.loads(json.dumps(record.to_dict()))['effective_parameters'])['material']
    np.testing.assert_array_equal(recovered.stiffness_tensor,tensor)
    assert recovered.stiffness_tensor.dtype==np.float32
    assert type(recovered.extra['tag']) is np.uint64
    assert recovered.extra['tag']==2**63
    bad=ExperimentResult(effective_parameters={'box_size':np.ma.array([1.,2.],mask=[0,1])},row_index=3)
    with pytest.raises(TypeError,match=r'row 3: effective_parameters.box_size'):
        bad.to_dict()


def test_136_original_design_and_executed_integer_both_recoverable():
    """Designed continuous points are not silently rewritten as executed integers."""
    from fibernet.doe import decode_effective_parameters
    doe=DOE(gen.random_straight_2d,BASE, lambda g:{'actual_count':len(g.fibers)})
    run=doe.latin_hypercube({'num_fibers':(20.,21.)},num_samples=12,seed=42)
    saved=json.loads(json.dumps(run.to_dict(),allow_nan=False))
    for i, row in enumerate(saved['results']):
        original=row['parameters']['num_fibers']
        assert original == run.design.design_points[i,0]
        assert type(original) is float and 20<original<21
        effective=decode_effective_parameters(row['effective_parameters'])
        assert type(effective['num_fibers']) is int
        assert effective['num_fibers']==round(original)==row['outputs']['actual_count']
        np.testing.assert_array_equal(centerlines(gen.random_straight_2d(**effective)),centerlines(run.results[i].network))
    assert len({r['parameters']['num_fibers'] for r in saved['results']})==12
    assert {decode_effective_parameters(r['effective_parameters'])['num_fibers'] for r in saved['results']}=={20,21}
