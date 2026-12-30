import pytest
import fibernet.api as api

@pytest.mark.parametrize("backend", ["numpy","taichi"])
def test_legacy_dynamics_never_constructs_unverified_model(monkeypatch, backend):
    def forbidden(*args, **kwargs):
        pytest.fail("unverified model reached")
    monkeypatch.setattr(api, "_build_mass_spring_system", forbidden)
    monkeypatch.setattr(api, "_numpy_dynamics", forbidden)
    with pytest.raises(NotImplementedError, match="crosslink-topology"):
        api.simulate_dynamics(None, backend=backend)
