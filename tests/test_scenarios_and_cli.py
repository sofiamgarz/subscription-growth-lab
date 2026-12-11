import json
from pathlib import Path

from growthlab.cli import main
from growthlab.scenarios import run_paywall_cuped_scenario, run_srm_trap_scenario


def test_paywall_cuped_scenario_unlocks_significance():
    res = run_paywall_cuped_scenario(n_per_arm=8000, seed=101)
    assert not res.srm.is_mismatch
    assert not res.cuped.raw.significant
    assert res.cuped.cuped.significant
    assert res.cuped.variance_reduction > 0.20


def test_srm_trap_blocks_false_positive():
    res = run_srm_trap_scenario(total_assigned=40000, seed=202)
    assert res.srm.is_mismatch
    assert res.naive_conversion_test.significant
    assert res.naive_conversion_test.relative_lift > 0.0
    assert "BLOCKED" in res.decision_with_srm_guardrail


def test_cli_end_to_end(tmp_path: Path, capsys):
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    rc = main(["run", "--results-dir", str(res_dir), "--figures-dir", str(fig_dir), "--seed", "42"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Subscription Growth & Experimentation Lab" in out

    summary_path = res_dir / "summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(data["channel_economics"]) == 3

    expected_svgs = [
        "01_retention_payback.svg",
        "02_cuped_variance_reduction.svg",
        "03_peeking_vs_sequential.svg",
        "04_pricing_elasticity_ltv.svg",
    ]
    for name in expected_svgs:
        svg = (fig_dir / name).read_text(encoding="utf-8")
        assert svg.startswith("<svg ") and svg.endswith("</svg>")
