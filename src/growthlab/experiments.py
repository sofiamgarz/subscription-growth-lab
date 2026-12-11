"""Experimentation engine: SRM diagnostics, hypothesis tests, CUPED, and sequential testing."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from growthlab.stats_core import (
    chi2_sf,
    normal_ppf,
    normal_sf,
    student_t_ppf,
    student_t_two_sided_p,
)


@dataclass(frozen=True)
class SrmResult:
    """Sample Ratio Mismatch (SRM) goodness-of-fit diagnostic result."""

    observed: tuple[int, ...]
    expected: tuple[float, ...]
    chi2_stat: float
    df: int
    p_value: float
    alpha: float
    is_mismatch: bool


@dataclass(frozen=True)
class TestResult:
    """Two-arm frequentist A/B test output."""

    control_mean: float
    treatment_mean: float
    absolute_lift: float
    relative_lift: float
    standard_error: float
    statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    significant: bool
    n_control: int
    n_treatment: int


@dataclass(frozen=True)
class CupedResult:
    """Side-by-side raw Welch test vs. CUPED variance-reduced test."""

    raw: TestResult
    cuped: TestResult
    theta: float
    pre_post_corr: float
    variance_reduction: float
    sample_size_savings: float
    runtime_speedup: float


@dataclass(frozen=True)
class PeekingStudyResult:
    """Monte Carlo false-positive comparison: naive daily peeking vs. O'Brien-Fleming."""

    n_simulations: int
    looks: int
    alpha: float
    naive_fpr_by_look: tuple[float, ...]
    obf_fpr_by_look: tuple[float, ...]
    obf_z_boundaries: tuple[float, ...]
    naive_final_fpr: float
    obf_final_fpr: float


def check_srm(
    observed: list[int] | tuple[int, ...],
    expected_ratios: list[float] | tuple[float, ...] = (0.5, 0.5),
    alpha: float = 0.001,
) -> SrmResult:
    """Detect Sample Ratio Mismatch using Pearson's chi-squared goodness-of-fit test."""
    if len(observed) != len(expected_ratios) or len(observed) < 2:
        raise ValueError("observed and expected_ratios must have matching length >= 2")
    total = sum(observed)
    if total <= 0:
        raise ValueError("total observed users must be positive")
    ratio_sum = sum(expected_ratios)
    if ratio_sum <= 0.0:
        raise ValueError("expected_ratios must sum to a positive value")

    expected = tuple(total * (r / ratio_sum) for r in expected_ratios)
    chi2_stat = sum(((obs - exp) ** 2) / exp for obs, exp in zip(observed, expected))
    df = len(observed) - 1
    p_val = chi2_sf(chi2_stat, df)
    return SrmResult(
        observed=tuple(observed),
        expected=expected,
        chi2_stat=chi2_stat,
        df=df,
        p_value=p_val,
        alpha=alpha,
        is_mismatch=p_val < alpha,
    )


def two_proportion_z_test(
    conv_control: int,
    n_control: int,
    conv_treatment: int,
    n_treatment: int,
    alpha: float = 0.05,
) -> TestResult:
    """Two-sided z-test for conversion rate lift with unpooled Wald confidence interval."""
    if n_control <= 0 or n_treatment <= 0:
        raise ValueError("sample sizes must be positive")
    p_c = conv_control / n_control
    p_t = conv_treatment / n_treatment
    diff = p_t - p_c
    rel = diff / p_c if p_c > 0.0 else math.nan

    p_pool = (conv_control + conv_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(max(1e-18, p_pool * (1.0 - p_pool) * (1.0 / n_control + 1.0 / n_treatment)))
    z_stat = diff / se_pool
    p_val = 2.0 * normal_sf(abs(z_stat))

    se_unpooled = math.sqrt(p_c * (1.0 - p_c) / n_control + p_t * (1.0 - p_t) / n_treatment)
    z_crit = normal_ppf(1.0 - alpha / 2.0)
    return TestResult(
        control_mean=p_c,
        treatment_mean=p_t,
        absolute_lift=diff,
        relative_lift=rel,
        standard_error=se_unpooled,
        statistic=z_stat,
        p_value=p_val,
        ci_low=diff - z_crit * se_unpooled,
        ci_high=diff + z_crit * se_unpooled,
        alpha=alpha,
        significant=p_val < alpha,
        n_control=n_control,
        n_treatment=n_treatment,
    )


def _mean_and_var(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 observations")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, var


def welch_t_test(
    control: list[float],
    treatment: list[float],
    alpha: float = 0.05,
) -> TestResult:
    """Two-sided Welch's t-test for continuous metrics (e.g. ARPU, 90-day net revenue)."""
    n_c, n_t = len(control), len(treatment)
    m_c, v_c = _mean_and_var(control)
    m_t, v_t = _mean_and_var(treatment)
    diff = m_t - m_c
    rel = diff / m_c if m_c != 0.0 else math.nan

    se2 = v_c / n_c + v_t / n_t
    se = math.sqrt(max(1e-18, se2))
    t_stat = diff / se

    # Welch-Satterthwaite degrees of freedom
    num = se2 * se2
    den = (v_c / n_c) ** 2 / (n_c - 1) + (v_t / n_t) ** 2 / (n_t - 1)
    df = num / den if den > 0.0 else float(n_c + n_t - 2)

    p_val = student_t_two_sided_p(t_stat, df)
    t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
    return TestResult(
        control_mean=m_c,
        treatment_mean=m_t,
        absolute_lift=diff,
        relative_lift=rel,
        standard_error=se,
        statistic=t_stat,
        p_value=p_val,
        ci_low=diff - t_crit * se,
        ci_high=diff + t_crit * se,
        alpha=alpha,
        significant=p_val < alpha,
        n_control=n_c,
        n_treatment=n_t,
    )


def cuped_analysis(
    y_control: list[float],
    x_control: list[float],
    y_treatment: list[float],
    x_treatment: list[float],
    alpha: float = 0.05,
) -> CupedResult:
    """Apply CUPED (Deng et al., WSDM 2013) variance reduction using pre-experiment covariate X.

    Uses the pooled sample covariance Cov(Y, X) / Var(X) to form Y_cuped = Y - theta * (X - X_bar).
    Because X is measured strictly before randomization, E[X_t] = E[X_c], so CUPED is unbiased
    while shrinking variance by roughly rho(X, Y)^2.
    """
    if len(y_control) != len(x_control) or len(y_treatment) != len(x_treatment):
        raise ValueError("outcome and covariate vectors must match in length")

    raw = welch_t_test(y_control, y_treatment, alpha=alpha)

    y_all = y_control + y_treatment
    x_all = x_control + x_treatment
    n_all = len(y_all)
    y_bar = sum(y_all) / n_all
    x_bar = sum(x_all) / n_all

    # Within-arm centered covariance avoids inflating theta with treatment shift
    yc_bar = sum(y_control) / len(y_control)
    yt_bar = sum(y_treatment) / len(y_treatment)
    xc_bar = sum(x_control) / len(x_control)
    xt_bar = sum(x_treatment) / len(x_treatment)

    cov_num = sum((y - yc_bar) * (x - xc_bar) for y, x in zip(y_control, x_control)) + sum(
        (y - yt_bar) * (x - xt_bar) for y, x in zip(y_treatment, x_treatment)
    )
    var_x_num = sum((x - xc_bar) ** 2 for x in x_control) + sum(
        (x - xt_bar) ** 2 for x in x_treatment
    )
    var_y_num = sum((y - yc_bar) ** 2 for y in y_control) + sum(
        (y - yt_bar) ** 2 for y in y_treatment
    )

    if var_x_num <= 1e-18:
        theta = 0.0
        corr = 0.0
    else:
        theta = cov_num / var_x_num
        corr = cov_num / math.sqrt(var_x_num * max(1e-18, var_y_num))

    y_c_adj = [y - theta * (x - x_bar) for y, x in zip(y_control, x_control)]
    y_t_adj = [y - theta * (x - x_bar) for y, x in zip(y_treatment, x_treatment)]
    cuped = welch_t_test(y_c_adj, y_t_adj, alpha=alpha)

    raw_se2 = raw.standard_error ** 2
    cuped_se2 = cuped.standard_error ** 2
    var_reduction = max(0.0, 1.0 - cuped_se2 / raw_se2) if raw_se2 > 0 else 0.0
    speedup = raw_se2 / cuped_se2 if cuped_se2 > 0 else 1.0

    # Keep y_bar referenced for clarity of pooled baseline
    _ = y_bar

    return CupedResult(
        raw=raw,
        cuped=cuped,
        theta=theta,
        pre_post_corr=corr,
        variance_reduction=var_reduction,
        sample_size_savings=var_reduction,
        runtime_speedup=speedup,
    )


def sample_size_two_proportion(
    baseline_rate: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required sample size per arm for a two-sided conversion rate experiment."""
    if not (0.0 < baseline_rate < 1.0):
        raise ValueError("baseline_rate must be in (0, 1)")
    p1 = baseline_rate
    p2 = p1 * (1.0 + mde_relative)
    if not (0.0 < p2 < 1.0) or p2 == p1:
        raise ValueError("target conversion rate must lie in (0, 1) and differ from baseline")
    p_bar = 0.5 * (p1 + p2)
    z_a = normal_ppf(1.0 - alpha / 2.0)
    z_b = normal_ppf(power)
    num = (z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))) ** 2
    return math.ceil(num / ((p2 - p1) ** 2))


def sample_size_continuous(
    baseline_mean: float,
    std: float,
    mde_relative: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Required sample size per arm for a continuous metric (e.g. ARPU / LTV)."""
    delta = abs(baseline_mean * mde_relative)
    if delta <= 0.0 or std <= 0.0:
        raise ValueError("std and absolute MDE must be positive")
    z_a = normal_ppf(1.0 - alpha / 2.0)
    z_b = normal_ppf(power)
    return math.ceil(2.0 * ((z_a + z_b) * std / delta) ** 2)


def obrien_fleming_boundaries(looks: int, alpha: float = 0.05) -> list[float]:
    """Lan-DeMets O'Brien-Fleming incremental z-boundaries across equally spaced looks.

    Cumulative alpha spent at information fraction t_k = k / K is:
        alpha*(t_k) = 2 * (1 - Phi(z_{alpha/2} / sqrt(t_k))).
    Converting each incremental alpha_k = alpha*(t_k) - alpha*(t_{k-1}) into a conservative
    per-look z-boundary keeps total Type I error strictly <= alpha under Brownian motion.
    """
    if looks < 1:
        raise ValueError("looks must be >= 1")
    z_final = normal_ppf(1.0 - alpha / 2.0)
    boundaries: list[float] = []
    prev_spent = 0.0
    for k in range(1, looks + 1):
        t_k = k / looks
        spent = 2.0 * normal_sf(z_final / math.sqrt(t_k))
        inc_alpha = max(1e-12, spent - prev_spent)
        prev_spent = spent
        boundaries.append(normal_ppf(1.0 - inc_alpha / 2.0))
    return boundaries


def simulate_peeking_vs_sequential(
    n_simulations: int = 2000,
    looks: int = 14,
    users_per_look_per_arm: int = 250,
    alpha: float = 0.05,
    seed: int = 42,
) -> PeekingStudyResult:
    """Simulate A/A null experiments peeked daily: naive fixed z vs. O'Brien-Fleming spending."""
    rng = random.Random(seed)
    z_naive = normal_ppf(1.0 - alpha / 2.0)
    obf_bounds = obrien_fleming_boundaries(looks, alpha=alpha)

    naive_hits = [0] * looks
    obf_hits = [0] * looks
    step_sd = math.sqrt(2.0 / users_per_look_per_arm)

    for _ in range(n_simulations):
        cum_diff = 0.0
        naive_triggered = False
        obf_triggered = False
        for k in range(looks):
            # Incremental standardized difference of arm means under H0
            cum_diff += rng.gauss(0.0, step_sd)
            n_so_far = (k + 1) * users_per_look_per_arm
            z_k = abs((cum_diff / (k + 1)) / math.sqrt(2.0 / n_so_far))
            if z_k >= z_naive:
                naive_triggered = True
            if z_k >= obf_bounds[k]:
                obf_triggered = True
            if naive_triggered:
                naive_hits[k] += 1
            if obf_triggered:
                obf_hits[k] += 1

    naive_rates = tuple(h / n_simulations for h in naive_hits)
    obf_rates = tuple(h / n_simulations for h in obf_hits)
    return PeekingStudyResult(
        n_simulations=n_simulations,
        looks=looks,
        alpha=alpha,
        naive_fpr_by_look=naive_rates,
        obf_fpr_by_look=obf_rates,
        obf_z_boundaries=tuple(obf_bounds),
        naive_final_fpr=naive_rates[-1],
        obf_final_fpr=obf_rates[-1],
    )
