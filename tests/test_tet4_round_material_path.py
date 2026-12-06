"""Input and CLI compatibility for the synthetic two-region material path."""
import json

import pytest

from fibernet.examples import tet4_round_multipath as example


@pytest.mark.parametrize("entries", (
    ["7=-0.03"], ["7=-0.03", "7=0."], ["7=-0.03", "18=0."],
    ["7=nan", "19=0."], ["7=-0.2", "19=0."], ["7:-0.03", "19=0."],
))
def test_bad_material_rates_do_not_mesh(entries, monkeypatch, tmp_path):
    monkeypatch.setattr(example, "run", lambda *a, **k: pytest.fail("invalid CLI reached run"))
    target = tmp_path / "unset"
    args = ["tet4_round_multipath", "--output", str(target)]
    for item in entries:
        args += ["--log-conductivity-rate", item]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit) as exc:
        example.main()
    assert exc.value.code == 2 and not target.exists()


def test_material_path_cli_default_and_explicit(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(example, "run", lambda output, **kw: kw)
    args = ["tet4_round_multipath", "--output", str(tmp_path / "unused")]
    monkeypatch.setattr("sys.argv", args)
    example.main()
    assert json.loads(capsys.readouterr().out)["log_conductivity_rate_by_material"] is None
    args += ["--log-conductivity-rate", "7=-0.0013", "--log-conductivity-rate", "19=0.00043"]
    example.main()
    assert json.loads(capsys.readouterr().out)["log_conductivity_rate_by_material"] == {
        "7": -0.0013, "19": 0.00043,
    }


@pytest.mark.parametrize("rates", ({7: 0.0}, {7: False, 19: 0.0}, {7: 0.0, 19: 1.0}))
def test_bad_python_material_path_is_refused_before_output(rates, tmp_path):
    target = tmp_path / "unset"
    with pytest.raises((ValueError, TypeError)):
        example.run(target, log_conductivity_rate_by_material=rates)
    assert not target.exists()
