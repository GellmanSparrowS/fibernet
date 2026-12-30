"""Uniform-radius action changes actual graph and relative axial mechanics."""
import warnings

import numpy as np
import pytest


def test_radius_action_and_force_scale_actual_taichi_cpu():
    pytest.importorskip("gymnasium")
    pytest.importorskip("taichi")
    pytest.importorskip("networkx")
    from fibernet.rl.env import FiberDesignEnv
    from fibernet.sim.accelerated import TaichiEngine
    env=FiberDesignEnv(available_units=["square"],box=(2,2),max_grid=3)
    env.engine=TaichiEngine(arch="cpu",num_threads=1)
    infos=[]
    for radius in (.05,.1,.2):
        env.reset(seed=42)
        action=dict(unit_idx=0,grid_x=0,grid_y=0,radius=np.array([radius],np.float32),n_internal=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",UserWarning)
            _,reward,_,_,info=env.step(action)
        assert "error" not in info, info.get("error")
        graph=info["graph"]
        assert {edge.radius for edge in graph.edges.values()} == {float(action["radius"][0])}
        assert info["axial_force_coefficient"] == pytest.approx(1e5*(radius/.1)**2,rel=1e-7)
        # Same 10% prescribed strain and reference length: controlled force
        # comparison independent of transient stretch dynamics.
        force=env.engine.compute_forces(np.array([[0.,0.],[1.1,0.]]),np.array([1.]),
            np.array([info["axial_force_coefficient"]]),np.array([[0,1]]))
        np.testing.assert_allclose(force[:,0],[.1*info["axial_force_coefficient"],
                                              -.1*info["axial_force_coefficient"]],rtol=1e-7)
        infos.append(info)
    np.testing.assert_array_equal(infos[0]["graph"].node_positions(),infos[2]["graph"].node_positions())
    np.testing.assert_array_equal(infos[0]["graph"].edge_array(),infos[2]["graph"].edge_array())
    # Different stiffness changes dynamics and reward, but a transient
    # maximum force over the network is not expected to scale exactly as EA.
    assert infos[0]["max_force"] < infos[1]["max_force"] < infos[2]["max_force"]


def test_unvalidated_kagome_not_admitted_to_rollout_or_dataset_plan():
    pytest.importorskip("gymnasium")
    from fibernet.rl.env import FiberDesignEnv
    from fibernet.gen import pattern
    from fibernet.ml._generate_contract import validate_plan_geometry
    assert "kagome" not in FiberDesignEnv().available_units
    with pytest.raises(ValueError,match="historical Kagome"):
        FiberDesignEnv(available_units=["kagome"])
    with pytest.raises(ValueError,match="unavailable design unit"):
        FiberDesignEnv(available_units=["not_a_real_unit"])
    for policy in ("reject_internal_points","endpoint_chord"):
        with pytest.raises(ValueError,match="historical Kagome"):
            validate_plan_geometry(pattern,[{"unit":"kagome","n_internal":0}],policy)


def test_radius_ignoring_factory_refuses_before_engine(monkeypatch):
    pytest.importorskip("gymnasium")
    from fibernet import StructureGraph
    from fibernet.rl import env as env_module
    from fibernet.sim._taichi_geometry import GeometryPolicyError
    graph=StructureGraph.from_numpy(np.array([[0.,0,0],[1.,0,0]]),[[0,1]],.1,dimension=2)
    monkeypatch.setattr(env_module,"pattern_2d",lambda **kwargs: graph)
    env=env_module.FiberDesignEnv(available_units=["square"],max_grid=3)
    env.reset(seed=42)
    with pytest.raises(GeometryPolicyError,match="requested uniform radius"):
        env.step(dict(unit_idx=0,grid_x=0,grid_y=0,radius=np.array([.2],np.float32),n_internal=0))
    assert env.engine is None and not env._history
