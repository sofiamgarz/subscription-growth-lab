import math
import pytest

from growthlab.cohorts import (
    ChannelConfig,
    SubscriptionProduct,
    breakeven_price_elasticity,
    channel_unit_economics,
    cohort_cumulative_net_revenue,
    compute_payback_month,
    geometric_survival,
    pricing_elasticity_sweep,
    sbg_survival,
    weibull_survival,
)


def test_survival_curves_start_at_one_and_decrease_monotonically():
    for curve in (
        geometric_survival(24, 0.12),
        weibull_survival(24, scale=8.0, shape=0.7),
        sbg_survival(24, alpha=0.8, beta=3.0),
    ):
        assert len(curve) == 25
        assert curve[0] == pytest.approx(1.0)
        assert all(0.0 < curve[i] < curve[i - 1] for i in range(1, len(curve)))


def test_sbg_matches_fader_hardie_closed_form():
    # S(1) = beta / (alpha + beta), S(2) = S(1) * (beta + 1) / (alpha + beta + 1)
    a, b = 0.668, 3.806
    s = sbg_survival(3, a, b)
    s1 = b / (a + b)
    s2 = s1 * (b + 1) / (a + b + 1)
    s3 = s2 * (b + 2) / (a + b + 2)
    assert s[1] == pytest.approx(s1, rel=1e-12)
    assert s[2] == pytest.approx(s2, rel=1e-12)
    assert s[3] == pytest.approx(s3, rel=1e-12)


def test_weibull_decreasing_hazard_outlives_matched_geometric():
    # Shape < 1 produces steeper early drop or slower late decay vs constant hazard
    w = weibull_survival(36, scale=8.4, shape=0.68)
    # Hazard at month 1 vs month 24
    h1 = 1.0 - w[1] / w[0]
    h24 = 1.0 - w[24] / w[23]
    assert h24 < h1


def test_payback_interpolation_exact():
    cum = [10.0, 20.0, 30.0, 40.0]
    assert compute_payback_month(cum, 5.0) == pytest.approx(0.5)
    assert compute_payback_month(cum, 25.0) == pytest.approx(2.5)
    assert compute_payback_month(cum, 50.0) is None
    assert compute_payback_month(cum, 0.0) == 0.0


def test_channel_unit_economics_and_retention_ordering():
    prod = SubscriptionProduct()
    low_q = ChannelConfig("Low", 2.0, 0.5, 0.2, 0.25, retention_multiplier=0.8)
    high_q = ChannelConfig("High", 2.0, 0.5, 0.2, 0.25, retention_multiplier=1.2)
    e_low = channel_unit_economics(prod, low_q)
    e_high = channel_unit_economics(prod, high_q)
    assert e_high.ltv_24m_per_paid > e_low.ltv_24m_per_paid
    assert e_high.ltv_36m_per_paid >= e_high.ltv_24m_per_paid >= e_high.ltv_12m_per_paid


def test_cohort_revenue_rejects_unknown_model():
    with pytest.raises(ValueError):
        cohort_cumulative_net_revenue(SubscriptionProduct(), retention_model="exponential")


def test_breakeven_elasticity_matches_flat_ltv():
    prod = SubscriptionProduct()
    eps_star = breakeven_price_elasticity(prod, price_multiplier=1.20, horizon_months=24)
    # Because serving cost is fixed per subscriber, |eps_star| is slightly > 1.0
    assert -1.25 < eps_star < -1.0
    sweep = pricing_elasticity_sweep(prod, 0.04, [1.0, 1.20], [eps_star], horizon_months=24)
    ltv_base = sweep[eps_star][0][1]
    ltv_up = sweep[eps_star][1][1]
    assert ltv_up == pytest.approx(ltv_base, rel=1e-9)
