"""Consumer subscription growth modeling and experimentation toolkit."""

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
    sample_size_continuous,
    sample_size_two_proportion,
    simulate_peeking_vs_sequential,
    two_proportion_z_test,
    welch_t_test,
)

__all__ = [
    "ChannelConfig",
    "SubscriptionProduct",
    "breakeven_price_elasticity",
    "channel_unit_economics",
    "geometric_survival",
    "pricing_elasticity_sweep",
    "sbg_survival",
    "weibull_survival",
    "CupedResult",
    "PeekingStudyResult",
    "SrmResult",
    "TestResult",
    "check_srm",
    "cuped_analysis",
    "sample_size_continuous",
    "sample_size_two_proportion",
    "simulate_peeking_vs_sequential",
    "two_proportion_z_test",
    "welch_t_test",
]
