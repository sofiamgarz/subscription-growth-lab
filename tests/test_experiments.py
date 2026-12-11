import math
import random
import pytest

from growthlab.experiments import (
    check_srm,
    cuped_analysis,
    obrien_fleming_boundaries,
    sample_size_continuous,
    sample_size_two_proportion,
    simulate_peeking_vs_sequential,
    two_proportion_z_test,
    welch_t_test,
)
from growthlab.stats_core import chi2_sf, normal_cdf, normal_ppf, student_t_two_sided_p


def test_normal_cdf_and_ppf_roundtrip():
    for p in (0.001, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.999):
        z = normal_ppf(p)
        assert normal_cdf(z) == pytest.approx(p, abs=1e-8)
    assert normal_ppf(0.975) == pytest.approx(1.9599639845, abs=1e-7)


def test_chi2_and_student_t_known_values():
    # Chi2(df=1) at 3.8414588 -> p ~ 0.05; Chi2(df=2) at 2*ln(20) -> p = 0.05
    assert chi2_sf(3.84145882, df=1) == pytest.approx(0.05, abs=1e-5)
    assert chi2_sf(2.0 * math.log(20.0), df=2) == pytest.approx(0.05, abs=1e-12)
    assert chi2_sf(7.8147279, df=3) == pytest.approx(0.05, abs=1e-5)
    # Student-t(df=10) at 2.2281389 -> two-sided p = 0.05
    assert student_t_two_sided_p(2.2281389, df=10.0) == pytest.approx(0.05, abs=1e-5)


def test_srm_detects_skew_and_passes_balanced():
    balanced = check_srm([10012, 9988], (0.5, 0.5), alpha=0.001)
    assert not balanced.is_mismatch
    assert balanced.p_value > 0.5

    broken = check_srm([10000, 9400], (0.5, 0.5), alpha=0.001)
    assert broken.is_mismatch
    assert broken.p_value < 1e-4

    # Three-arm uneven split (50/25/25)
    multi = check_srm([5010, 2495, 2495], (0.5, 0.25, 0.25), alpha=0.001)
    assert not multi.is_mismatch
    assert multi.df == 2


def test_two_proportion_z_test():
    res = two_proportion_z_test(500, 10000, 575, 10000, alpha=0.05)
    assert res.absolute_lift == pytest.approx(0.0075)
    assert res.relative_lift == pytest.approx(0.15)
    assert res.significant
    assert res.ci_low > 0.0


def test_welch_t_test_detects_shift():
    rng = random.Random(7)
    ctrl = [rng.gauss(10.0, 2.0) for _ in range(400)]
    trt = [rng.gauss(10.6, 2.5) for _ in range(400)]
    res = welch_t_test(ctrl, trt, alpha=0.05)
    assert res.significant
    assert 0.3 < res.absolute_lift < 0.9


def test_cuped_matches_theoretical_variance_reduction():
    rng = random.Random(123)
    rho_target = 0.8
    noise_sd = math.sqrt(1.0 - rho_target ** 2)
    n = 4000
    xc = [rng.gauss(0.0, 1.0) for _ in range(n)]
    yc = [rho_target * x + rng.gauss(0.0, noise_sd) for x in xc]
    xt = [rng.gauss(0.0, 1.0) for _ in range(n)]
    yt = [0.08 + rho_target * x + rng.gauss(0.0, noise_sd) for x in xt]

    res = cuped_analysis(yc, xc, yt, xt)
    assert res.pre_post_corr == pytest.approx(rho_target, abs=0.03)
    assert res.variance_reduction == pytest.approx(rho_target ** 2, abs=0.04)
    assert res.cuped.standard_error < res.raw.standard_error
    assert res.runtime_speedup > 2.4


def test_sample_size_calculators():
    n_prop = sample_size_two_proportion(0.05, 0.10, alpha=0.05, power=0.80)
    assert 28000 < n_prop < 34000
    n_cont = sample_size_continuous(10.0, 15.0, 0.05, alpha=0.05, power=0.80)
    assert 13000 < n_cont < 15000


def test_obrien_fleming_boundaries_decrease_and_control_fpr():
    bounds = obrien_fleming_boundaries(14, alpha=0.05)
    assert len(bounds) == 14
    assert all(bounds[i] < bounds[i - 1] for i in range(1, len(bounds)))
    assert bounds[0] > 5.0
    assert bounds[-1] > 1.96

    study = simulate_peeking_vs_sequential(n_simulations=1000, looks=14, alpha=0.05, seed=99)
    assert study.naive_final_fpr > 0.18
    assert study.obf_final_fpr <= 0.065
