"""Cohort retention models (Geometric, Weibull, shifted Beta-Geometric) and LTV/CAC economics."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SubscriptionProduct:
    """Pricing and monetization structure for a freemium mobile/web subscription app."""

    monthly_price: float = 9.99
    annual_price: float = 59.99
    annual_share: float = 0.35
    store_fee_year1: float = 0.30
    store_fee_year2_plus: float = 0.15
    monthly_variable_cost: float = 0.35
    annual_renewal_rate: float = 0.62
    sbg_alpha: float = 0.72
    sbg_beta: float = 3.20
    weibull_scale: float = 8.4
    weibull_shape: float = 0.68
    geometric_monthly_churn: float = 0.145


@dataclass(frozen=True)
class ChannelConfig:
    """Acquisition funnel and CAC parameters for one growth channel."""

    name: str
    cac_per_install: float
    install_to_activate: float
    activate_to_trial: float
    trial_to_paid: float
    retention_multiplier: float = 1.0

    @property
    def install_to_paid(self) -> float:
        return self.install_to_activate * self.activate_to_trial * self.trial_to_paid

    @property
    def cac_per_paid_subscriber(self) -> float:
        return self.cac_per_install / self.install_to_paid


@dataclass(frozen=True)
class ChannelEconomics:
    """Computed cohort LTV, payback, and efficiency ratios for a channel."""

    channel: str
    install_to_paid: float
    cac_per_install: float
    cac_per_paid: float
    ltv_12m_per_paid: float
    ltv_24m_per_paid: float
    ltv_36m_per_paid: float
    ltv_24m_per_install: float
    ltv_to_cac_24m: float
    payback_months: float | None
    cumulative_net_per_paid: tuple[float, ...]


def geometric_survival(months: int, monthly_churn: float) -> list[float]:
    """Memoryless constant-hazard retention curve S(t) = (1 - h)^t for t = 0..months."""
    if not (0.0 <= monthly_churn < 1.0):
        raise ValueError("monthly_churn must lie in [0, 1)")
    return [(1.0 - monthly_churn) ** t for t in range(months + 1)]


def weibull_survival(months: int, scale: float, shape: float) -> list[float]:
    """Weibull survival S(t) = exp(-(t / scale)^shape); shape < 1 captures decreasing churn."""
    if scale <= 0.0 or shape <= 0.0:
        raise ValueError("scale and shape must be strictly positive")
    return [math.exp(-((t / scale) ** shape)) for t in range(months + 1)]


def sbg_survival(months: int, alpha: float, beta: float) -> list[float]:
    """Shifted Beta-Geometric discrete survival curve (Fader & Hardie, 2007).

    In an sBG cohort, each user draws an individual churn probability theta ~ Beta(alpha, beta).
    The survivor fraction after t renewals is:
        S(0) = 1
        S(t) = S(t - 1) * (beta + t - 1) / (alpha + beta + t - 1)
    """
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha and beta must be strictly positive")
    curve = [1.0]
    for t in range(1, months + 1):
        retention_t = (beta + t - 1.0) / (alpha + beta + t - 1.0)
        curve.append(curve[-1] * retention_t)
    return curve


def _net_margin_rate(month_index: int, product: SubscriptionProduct) -> float:
    fee = product.store_fee_year1 if month_index < 12 else product.store_fee_year2_plus
    return 1.0 - fee


def cohort_cumulative_net_revenue(
    product: SubscriptionProduct,
    months: int = 36,
    retention_model: str = "sbg",
    retention_multiplier: float = 1.0,
) -> list[float]:
    """Cumulative net contribution per paid subscriber (blended monthly + annual plans).

    Month 0 collects the initial monthly bill (monthly mix) and the first annual bill
    (annual mix) upfront, net of App Store / Play Store take rate and variable serving cost.
    """
    if retention_model == "sbg":
        base_s = sbg_survival(months, product.sbg_alpha, product.sbg_beta)
    elif retention_model == "weibull":
        base_s = weibull_survival(months, product.weibull_scale, product.weibull_shape)
    elif retention_model == "geometric":
        base_s = geometric_survival(months, product.geometric_monthly_churn)
    else:
        raise ValueError(f"Unknown retention_model: {retention_model}")

    # Apply channel quality multiplier cleanly in hazard space so survival stays in (0, 1]
    monthly_s = [1.0]
    for t in range(1, months + 1):
        step_surv = base_s[t] / base_s[t - 1]
        adj_surv = min(0.999, max(0.0, step_surv ** (1.0 / retention_multiplier)))
        monthly_s.append(monthly_s[-1] * adj_surv)

    annual_ren = min(0.98, max(0.05, product.annual_renewal_rate ** (1.0 / retention_multiplier)))
    m_share = 1.0 - product.annual_share
    a_share = product.annual_share

    cumulative = []
    running = 0.0
    for t in range(months):
        margin_rate = _net_margin_rate(t, product)
        # Monthly subscribers active at billing month t
        monthly_net = m_share * monthly_s[t] * (
            product.monthly_price * margin_rate - product.monthly_variable_cost
        )
        # Annual subscribers billed at t = 0, 12, 24, ...; serving cost incurred each active month
        year_idx = t // 12
        annual_active = annual_ren ** year_idx
        annual_bill = (
            a_share * annual_active * product.annual_price * margin_rate
            if t % 12 == 0
            else 0.0
        )
        annual_serve = a_share * annual_active * product.monthly_variable_cost
        running += monthly_net + annual_bill - annual_serve
        cumulative.append(running)
    return cumulative


def compute_payback_month(cumulative_net: list[float], cac: float) -> float | None:
    """Return linearly interpolated payback month when cumulative net revenue reaches CAC."""
    if cac <= 0.0:
        return 0.0
    if not cumulative_net:
        return None
    if cumulative_net[0] >= cac:
        return cac / cumulative_net[0]
    for t in range(1, len(cumulative_net)):
        if cumulative_net[t] >= cac:
            prev = cumulative_net[t - 1]
            curr = cumulative_net[t]
            frac = (cac - prev) / (curr - prev) if curr > prev else 0.0
            return (t) + frac
    return None


def channel_unit_economics(
    product: SubscriptionProduct,
    channel: ChannelConfig,
    months: int = 36,
    retention_model: str = "sbg",
) -> ChannelEconomics:
    """Calculate LTV, payback, and LTV/CAC metrics for a single acquisition channel."""
    cum = cohort_cumulative_net_revenue(
        product=product,
        months=months,
        retention_model=retention_model,
        retention_multiplier=channel.retention_multiplier,
    )
    cac_paid = channel.cac_per_paid_subscriber
    payback = compute_payback_month(cum, cac_paid)
    ltv_12 = cum[min(11, months - 1)]
    ltv_24 = cum[min(23, months - 1)]
    ltv_36 = cum[min(35, months - 1)]
    return ChannelEconomics(
        channel=channel.name,
        install_to_paid=channel.install_to_paid,
        cac_per_install=channel.cac_per_install,
        cac_per_paid=cac_paid,
        ltv_12m_per_paid=ltv_12,
        ltv_24m_per_paid=ltv_24,
        ltv_36m_per_paid=ltv_36,
        ltv_24m_per_install=ltv_24 * channel.install_to_paid,
        ltv_to_cac_24m=ltv_24 / cac_paid if cac_paid > 0 else math.inf,
        payback_months=payback,
        cumulative_net_per_paid=tuple(cum),
    )


def pricing_elasticity_sweep(
    product: SubscriptionProduct,
    base_install_to_paid: float,
    price_multipliers: list[float],
    elasticities: list[float],
    horizon_months: int = 24,
) -> dict[float, list[tuple[float, float]]]:
    """Compute 24-month net LTV per installer across price changes and conversion elasticities.

    Under constant elasticity epsilon (< 0), raising price by factor m scales paid conversion by
    m^epsilon (clamped at 0.95). Both monthly and annual prices scale proportionally.
    """
    results: dict[float, list[tuple[float, float]]] = {}
    for eps in elasticities:
        series: list[tuple[float, float]] = []
        for mult in price_multipliers:
            scaled_prod = SubscriptionProduct(
                monthly_price=product.monthly_price * mult,
                annual_price=product.annual_price * mult,
                annual_share=product.annual_share,
                store_fee_year1=product.store_fee_year1,
                store_fee_year2_plus=product.store_fee_year2_plus,
                monthly_variable_cost=product.monthly_variable_cost,
                annual_renewal_rate=product.annual_renewal_rate,
                sbg_alpha=product.sbg_alpha,
                sbg_beta=product.sbg_beta,
                weibull_scale=product.weibull_scale,
                weibull_shape=product.weibull_shape,
                geometric_monthly_churn=product.geometric_monthly_churn,
            )
            cum = cohort_cumulative_net_revenue(scaled_prod, months=horizon_months, retention_model="sbg")
            conv = min(0.95, base_install_to_paid * (mult ** eps))
            ltv_per_install = cum[-1] * conv
            series.append((mult, ltv_per_install))
        results[eps] = series
    return results


def breakeven_price_elasticity(
    product: SubscriptionProduct,
    price_multiplier: float = 1.20,
    horizon_months: int = 24,
) -> float:
    """Exact conversion elasticity epsilon* at which a price change leaves 24m LTV/install flat.

    Solves: LTV_paid(m) * m^(epsilon*) = LTV_paid(1.0)
         => epsilon* = -ln(LTV_paid(m) / LTV_paid(1.0)) / ln(m).
    Because variable serving costs are fixed per user, |epsilon*| exceeds 1.0 slightly.
    """
    if price_multiplier <= 0.0 or price_multiplier == 1.0:
        raise ValueError("price_multiplier must be positive and != 1.0")
    base_ltv = cohort_cumulative_net_revenue(product, months=horizon_months, retention_model="sbg")[-1]
    scaled_prod = SubscriptionProduct(
        monthly_price=product.monthly_price * price_multiplier,
        annual_price=product.annual_price * price_multiplier,
        annual_share=product.annual_share,
        store_fee_year1=product.store_fee_year1,
        store_fee_year2_plus=product.store_fee_year2_plus,
        monthly_variable_cost=product.monthly_variable_cost,
        annual_renewal_rate=product.annual_renewal_rate,
        sbg_alpha=product.sbg_alpha,
        sbg_beta=product.sbg_beta,
        weibull_scale=product.weibull_scale,
        weibull_shape=product.weibull_shape,
        geometric_monthly_churn=product.geometric_monthly_churn,
    )
    new_ltv = cohort_cumulative_net_revenue(scaled_prod, months=horizon_months, retention_model="sbg")[-1]
    return -math.log(new_ltv / base_ltv) / math.log(price_multiplier)
