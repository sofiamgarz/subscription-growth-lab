"""End-to-end consumer subscription growth experiments and paywall scenarios."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from growthlab.cohorts import (
    ChannelConfig,
    SubscriptionProduct,
    breakeven_price_elasticity,
    channel_unit_economics,
    geometric_survival,
    pricing_elasticity_sweep,
    sbg_survival,
    weibull_survival,
)
from growthlab.experiments import (
    CupedResult,
    PeekingStudyResult,
    SrmResult,
    TestResult,
    check_srm,
    cuped_analysis,
    sample_size_two_proportion,
    simulate_peeking_vs_sequential,
    two_proportion_z_test,
)


def default_product() -> SubscriptionProduct:
    return SubscriptionProduct()


def default_channels() -> list[ChannelConfig]:
    return [
        ChannelConfig(
            name="Organic / ASO",
            cac_per_install=0.90,
            install_to_activate=0.62,
            activate_to_trial=0.24,
            trial_to_paid=0.36,
            retention_multiplier=1.10,
        ),
        ChannelConfig(
            name="Search Ads",
            cac_per_install=2.40,
            install_to_activate=0.56,
            activate_to_trial=0.22,
            trial_to_paid=0.32,
            retention_multiplier=1.00,
        ),
        ChannelConfig(
            name="Paid Social",
            cac_per_install=1.85,
            install_to_activate=0.48,
            activate_to_trial=0.18,
            trial_to_paid=0.26,
            retention_multiplier=0.85,
        ),
    ]


@dataclass(frozen=True)
class PaywallCupedScenario:
    """Experiment 1: Annual-first paywall test where CUPED unlocks an underpowered readout."""

    srm: SrmResult
    cuped: CupedResult
    decision_without_cuped: str
    decision_with_cuped: str


@dataclass(frozen=True)
class SrmTrapScenario:
    """Experiment 2: Onboarding redesign with a 3.5% treatment crash/drop creating fake lift."""

    srm: SrmResult
    naive_conversion_test: TestResult
    true_intent_lift: float
    decision_naive: str
    decision_with_srm_guardrail: str


def run_paywall_cuped_scenario(n_per_arm: int = 8000, seed: int = 101) -> PaywallCupedScenario:
    """Simulate a 50/50 annual-first paywall upgrade test with pre-experiment engagement covariate."""
    rng = random.Random(seed)
    srm = check_srm([n_per_arm, n_per_arm], (0.5, 0.5), alpha=0.001)

    y_c: list[float] = []
    x_c: list[float] = []
    y_t: list[float] = []
    x_t: list[float] = []

    # Pre-experiment 30d engagement/spend proxy X correlated (rho ~ 0.68) with 90d net revenue Y
    for arm in (0, 1):
        lift = 0.0 if arm == 0 else 0.30  # ~$0.30/user (~+2.7%) true 90-day net revenue lift
        for _ in range(n_per_arm):
            z_lat = rng.gauss(0.0, 1.0)
            x = max(0.0, 14.0 + 7.5 * z_lat + rng.gauss(0.0, 1.5))
            eps = rng.gauss(0.0, 5.4)
            y = max(0.0, 1.2 + 0.68 * x + lift + eps)
            if arm == 0:
                x_c.append(x)
                y_c.append(y)
            else:
                x_t.append(x)
                y_t.append(y)

    cuped = cuped_analysis(y_c, x_c, y_t, x_t, alpha=0.05)
    dec_raw = "Inconclusive (do not ship)" if not cuped.raw.significant else "Ship"
    dec_cuped = "Ship (significant positive lift)" if (
        cuped.cuped.significant and cuped.cuped.absolute_lift > 0
    ) else "Do not ship"
    return PaywallCupedScenario(
        srm=srm,
        cuped=cuped,
        decision_without_cuped=dec_raw,
        decision_with_cuped=dec_cuped,
    )


def run_srm_trap_scenario(total_assigned: int = 40000, seed: int = 202) -> SrmTrapScenario:
    """Simulate an A/A onboarding redesign where a 3.5% crash among low-intent treatment users
    leaves logged treatment traffic healthier on paper and fakes a statistically significant win.
    """
    rng = random.Random(seed)
    n_c = 0
    conv_c = 0
    n_t = 0
    conv_t = 0

    for _ in range(total_assigned):
        is_treatment = rng.random() < 0.5
        high_intent = rng.random() < 0.25
        # True conversion probability is identical in control and treatment (zero real lift)
        p_conv = 0.16 if high_intent else 0.032
        if not is_treatment:
            n_c += 1
            if rng.random() < p_conv:
                conv_c += 1
        else:
            # Instrumentation / iOS crash drops 4.6% of low-intent users before exposure logs
            if (not high_intent) and (rng.random() < 0.046):
                continue
            n_t += 1
            if rng.random() < p_conv:
                conv_t += 1

    srm = check_srm([n_c, n_t], (0.5, 0.5), alpha=0.001)
    naive = two_proportion_z_test(conv_c, n_c, conv_t, n_t, alpha=0.05)
    return SrmTrapScenario(
        srm=srm,
        naive_conversion_test=naive,
        true_intent_lift=0.0,
        decision_naive="Ship (false positive!)" if naive.significant else "Hold",
        decision_with_srm_guardrail=(
            "BLOCKED: SRM detected (fix logging/crash before reading metrics)"
            if srm.is_mismatch
            else "Proceed"
        ),
    )


def run_all_studies(seed: int = 42) -> dict:
    """Run cohort economics, all 3 experimentation studies, and pricing sweep."""
    product = default_product()
    channels = default_channels()
    econ = [channel_unit_economics(product, ch, months=36, retention_model="sbg") for ch in channels]

    # Compare 3 retention models over 24 months
    retention_curves = {
        "months": list(range(25)),
        "sbg": sbg_survival(24, product.sbg_alpha, product.sbg_beta),
        "weibull": weibull_survival(24, product.weibull_scale, product.weibull_shape),
        "geometric": geometric_survival(24, product.geometric_monthly_churn),
    }

    paywall_exp = run_paywall_cuped_scenario(n_per_arm=8000, seed=seed + 59)
    srm_trap = run_srm_trap_scenario(total_assigned=40000, seed=seed + 160)
    peeking: PeekingStudyResult = simulate_peeking_vs_sequential(
        n_simulations=2000,
        looks=14,
        users_per_look_per_arm=250,
        alpha=0.05,
        seed=seed,
    )

    # Power sizing benchmark for a 5% baseline conversion rate with +10% relative MDE
    required_n_raw = sample_size_two_proportion(0.05, 0.10, alpha=0.05, power=0.80)
    required_n_cuped = math.ceil(required_n_raw * (1.0 - paywall_exp.cuped.variance_reduction))

    # Pricing elasticity sweep
    multipliers = [round(0.80 + 0.05 * i, 2) for i in range(13)]  # 0.80 to 1.40
    elasticities = [-0.4, -0.7, -1.0, -1.3]
    base_conv = channels[1].install_to_paid  # Search Ads benchmark
    sweep = pricing_elasticity_sweep(product, base_conv, multipliers, elasticities, horizon_months=24)
    be_eps_20 = breakeven_price_elasticity(product, price_multiplier=1.20, horizon_months=24)

    return {
        "product": asdict(product),
        "retention_curves": retention_curves,
        "channel_economics": [asdict(e) for e in econ],
        "paywall_cuped_experiment": {
            "srm": asdict(paywall_exp.srm),
            "cuped": asdict(paywall_exp.cuped),
            "decision_without_cuped": paywall_exp.decision_without_cuped,
            "decision_with_cuped": paywall_exp.decision_with_cuped,
        },
        "srm_trap_experiment": {
            "srm": asdict(srm_trap.srm),
            "naive_conversion_test": asdict(srm_trap.naive_conversion_test),
            "true_intent_lift": srm_trap.true_intent_lift,
            "decision_naive": srm_trap.decision_naive,
            "decision_with_srm_guardrail": srm_trap.decision_with_srm_guardrail,
        },
        "peeking_study": asdict(peeking),
        "power_benchmark": {
            "baseline_conversion": 0.05,
            "relative_mde": 0.10,
            "required_n_per_arm_raw": required_n_raw,
            "required_n_per_arm_cuped": required_n_cuped,
        },
        "pricing_sweep": {
            "base_install_to_paid": base_conv,
            "breakeven_elasticity_plus20pct": be_eps_20,
            "curves": {str(k): v for k, v in sweep.items()},
        },
    }
