# Subscription Growth & Experimentation Lab

Zero-dependency Python modeling and experimentation suite for a freemium consumer subscription app: cohort retention (shifted Beta-Geometric, Weibull, Geometric), channel LTV/CAC payback, paywall pricing elasticity, Sample Ratio Mismatch (SRM) guardrails, CUPED variance reduction, and sequential testing against the peeking trap.

## What I asked

When scaling a consumer subscription app (e.g., mobile photo or productivity utilities), four recurring mistakes quietly destroy growth velocity and unit economics:

1. **Over- or under-estimating long-tail retention** by assuming constant monthly churn (geometric) instead of heterogeneous user decay.
2. **Killing real product wins (or waiting twice as long)** because revenue metrics are noisy and unadjusted for pre-experiment user engagement.
3. **Shipping false positives** caused by either broken instrumentation/crashes (Sample Ratio Mismatch) or checking A/B test dashboards daily without sequential boundaries.
4. **Misreading paywall price hikes** by looking at short-term conversion drops instead of 24-month net LTV per installer.

## What I built

A reproducible, pure-Python library (`src/growthlab/`, zero third-party runtime dependencies) with automated tests, pure-SVG figure generation, Docker support, and GitHub Actions CI:

- **Cohort & Unit Economics (`cohorts.py`):**
  - Exact shifted Beta-Geometric (sBG, Fader & Hardie 2007), Weibull (decreasing hazard), and Geometric survival curves.
  - Blended monthly/annual billing model accounting for Year-1 (30%) vs. Year-2+ (15%) app-store take rates, variable serving costs, and channel-specific funnels (`Organic / ASO`, `Search Ads`, `Paid Social`).
  - Linearly interpolated CAC payback months and exact analytical breakeven price elasticity $\varepsilon^*$.
- **Experimentation Engine (`experiments.py`, `stats_core.py`):**
  - From-scratch normal CDF/inverse-CDF (Acklam rational approximation, $< 1.15 \times 10^{-9}$ error), regularized incomplete gamma ($\chi^2$ p-values), and regularized incomplete beta (exact Student-$t$ p-values).
  - **SRM detector:** Pearson $\chi^2$ goodness-of-fit guardrail (`alpha = 0.001`).
  - **CUPED (Deng et al., WSDM 2013):** Within-arm pooled covariate adjustment $Y_{\text{cuped}} = Y - \theta(X - \bar{X})$ with empirical variance reduction and sample-size/runtime speedup reporting.
  - **Sequential testing:** Lan-DeMets O'Brien-Fleming alpha-spending boundaries benchmarked against naive daily peeking across 2,000 A/A null simulations.
- **Scenarios & Figures (`scenarios.py`, `figures.py`, `cli.py`):**
  - Reproducible CLI (`growthlab run`) exporting `results/summary.json` and 4 standalone SVG charts in `docs/figures/`.

## What I found

Running `growthlab run` (deterministic seed `42`) yields:

### 1. Channel unit economics & payback (sBG retention, 24-month horizon)

| Channel | Install -> Paid | CAC / Paid | 24m Net LTV / Paid | 24m LTV / CAC | Payback |
|---|---:|---:|---:|---:|---:|
| **Organic / ASO** | 5.36% | $16.8 | $72.0 | **4.28x** | **0.9 mo** |
| **Search Ads** | 3.94% | $60.9 | $67.9 | **1.12x** | **17.9 mo** |
| **Paid Social** | 2.25% | $82.4 | $61.1 | **0.74x** | **>36 mo** |

![Cohort Retention Models and Channel CAC Payback](docs/figures/01_retention_payback.svg)

Under a constant-churn geometric model, late-cohort survival decays too fast; heterogeneous sBG and Weibull curves capture the sticky subscriber core that drives Year-2+ margin (when store fees drop from 30% to 15%). Meanwhile, `Paid Social` is structurally underwater (`0.74x` LTV/CAC) unless activation or paywall conversion improves before scaling spend.

### 2. Experiment A: Annual-first paywall test (CUPED vs. Raw Welch)

| Method | Observed 90d Net Lift | 95% CI | p-value | Decision |
|---|---:|---:|---:|---|
| **Raw Welch** | +$0.206 (+1.87%) | [-$0.011, +$0.423] | 0.0625 | Inconclusive (do not ship) |
| **CUPED** | +$0.189 (+1.71%) | [+$0.031, +$0.347] | **0.0193** | **Ship (significant win)** |

Using pre-experiment engagement ($\rho = 0.684$), CUPED cuts estimator variance by **46.9%** (**1.88x** faster readout, shrinking required sample size for a standard 5% -> 5.5% conversion test from 31,234 to 16,600 users per arm).

![CUPED Variance Reduction](docs/figures/02_cuped_variance_reduction.svg)

### 3. Experiment B: Onboarding redesign (the SRM guardrail trap)

- **Setup:** True treatment lift is **0.0%**, but an iOS crash drops 4.6% of low-intent treatment users before exposure logging (`20,053` control vs. `19,259` treatment logged).
- **Naive conversion test:** Reports a **+9.83% relative lift (`p = 0.0160`)** — a classic survivor-bias false positive.
- **SRM guardrail:** Fires immediately (**`p = 6.21e-5`**, well below `0.001`) and blocks launch before metric readout.

### 4. The peeking trap vs. O'Brien-Fleming sequential spending

Across **2,000 simulated A/A null experiments** checked daily for 14 days (`alpha = 0.05`):
- **Naive daily peeking (`|z| >= 1.96`):** **22.05%** cumulative false-positive rate (more than 4x nominal error).
- **O'Brien-Fleming alpha-spending:** **1.50%** cumulative false-positive rate (strictly controlled below 5%).

![Naive Peeking vs O'Brien-Fleming Sequential Spending](docs/figures/03_peeking_vs_sequential.svg)

### 5. Paywall pricing elasticity (+20% price increase)

The exact analytical breakeven conversion elasticity for a **+20% price increase** (at 24-month net LTV per installer) is **$\varepsilon^* = -1.061$**. Because per-user variable serving cost is fixed, $|\varepsilon^*|$ exceeds 1.0 slightly: any segment with elasticity flatter than `-1.061` (for example `-0.7`) grows 24-month net LTV per installer even while short-term conversion falls.

![Pricing Elasticity vs 24-Month Net LTV](docs/figures/04_pricing_elasticity_ltv.svg)

## Where it breaks

- **Novelty and primacy effects:** The experimentation simulator assumes stationary treatment effects across the test window; real paywall and UI changes often spike early and decay over weeks 2-4.
- **Independent users (SUTVA):** Assumes no network interference or referral spillovers between control and treatment arms.
- **Constant elasticity across price jumps:** Power-law elasticity ($m^\varepsilon$) is reliable for local price changes ($\pm 10\text{--}25\%$), not large tier restructurings or psychological price thresholds ($9.99 -> $10.01).
- **Conservative O'Brien-Fleming spending:** Incremental per-look alpha conversion guarantees family-wise error $\le \alpha$ without multivariate normal integration, which makes the final empirical FPR conservative (`1.50%` vs. exact `5.0%` multivariate spending) at the cost of slightly lower early-stopping power.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
growthlab run
```

Or via Docker:

```bash
docker build -t subscription-growth-lab .
docker run --rm subscription-growth-lab
```

## References

- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*. WSDM.
- Fader, P. S., & Hardie, B. G. S. (2007). *How to Project Customer Retention*. Journal of Interactive Marketing.
- Fabijan, A., Gupchup, J., Gupta, S., Omhover, J., Qin, W., Vermeer, L., & Dmitriev, P. (2019). *Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*. KDD.
- Lan, K. K. G., & DeMets, D. L. (1983). *Discrete Sequential Boundaries for Clinical Trials*. Biometrika.
