# MarginBound: funding, collateral and counterparty failure in a synthetic leveraged fund

Technical report on methods and results.

Contents: purpose and scope; the synthetic fund; the simulated day and failure; funding, margin and collateral; market model and calibration; dealer default; decision policies; study design; results; precision and what was not computed; corrections after the run; limitations; data sources and notices; reproduction; evidence index.

## Purpose and scope

MarginBound simulates one synthetic leveraged fund, with a net asset value (NAV) of USD 100m and balance-sheet leverage of 1.4x in the reference configuration, over 30 business days. The fund holds Treasury notes and equities, finances part of its Treasuries by repo, and has short equity forwards and pay-fixed overnight index swaps with two dealers. The study asks when the fund fails to meet a contractual cash payment or collateral delivery, how that boundary relates to solvency, and which levers move it: market moves, lender behaviour, contract terms, a dealer default, or the fund's own funding and collateral decisions.

Every result is conditional on the synthetic institution and its assumptions, and on a named configuration, funding regime, covariance regime and decision policy. Funding regimes carry no probability, so no unconditional failure probability is stated, and no result is an estimate for any actual fund. Zero observed failures are reported as "no failure observed" with a one-sided 95% upper bound, never as impossibility: the short forwards' margin obligation is unbounded as equities rise, so failure from market moves alone is possible in every configuration. Amounts are in USD millions unless stated.

## The synthetic fund and its contracts

| Opening item (31 December 2025) | Value |
|---|---:|
| Free cash | 10.00 |
| Treasury notes maturing 2027-12-31 / 2031-01-15 / 2035-11-15 | 30.00 / 40.00 / 20.00 |
| Equity portfolio (total-return index, level 100) | 40.00 |
| Total assets | 140.00 |
| Repo borrowing | 40.00 |
| NAV | 100.00 |

Day 1 is 2 January 2026 and day 30 is 13 February 2026, on the US government securities calendar. Of the Treasuries, 45.00 are in the repo pool, 6.00 are posted as independent amount at segregated custodians and 39.00 are unencumbered.

**Derivatives.** Each dealer has one netting set. Dealer A holds a short equity-index forward of notional 20 and a five-year pay-fixed SOFR swap of notional 30; Dealer B a short forward of 10 and the same swap. All values are zero at inception and no derivative cash flow falls inside the horizon. Variation margin is in cash, called at 10:00 on the day after valuation and settled at the 18:45 cash deadline (threshold 0, minimum transfer 0.25). The fund posts a one-way independent amount of 3.60 to Dealer A and 2.10 to Dealer B in Treasuries, tested daily with a call threshold of 0.10.

**Secured funding.** The repo lender provides an uncommitted overnight tranche of 16, rolled at a fraction notified each morning with no advance notice, and committed term tranches of 12 maturing on day 10 and day 20, renewable at the lender's choice with two business days' notice. All share one Treasury pool at a 5% haircut, tested daily on prior-close marks. The lender also offers uncommitted incremental borrowing up to 20 above opening repo principal, scaled by a daily availability fraction, and a committed standby facility of 5 (haircuts 7% on Treasuries and 25% on equities), which ends permanently if NAV falls below 70% of opening NAV or any obligation is overdue. Sales settle T+1 at costs that rise with funding stress, with equity sales limited to half the opening position a day under stress. Every term is a configurable synthetic assumption.

**Configurations.** Leverage 1.4x (reference), 2.4x, 4.4x and 6.4x at a cash buffer of 10, built by adding repo-financed Treasuries hedged by additional pay-fixed swaps (so hedge ratio also changes with leverage); and cash buffers of 5 and 20 at 1.4x, with NAV unchanged.

## How a day is simulated and what failure means

Each business day follows a fixed order: open and accruals; dealer default; scheduled flows; notifications at 10:00 (margin calls, coverage tests, the day's overnight rollover and uncommitted availability, renewal notices, haircut changes for the next day); one decision at 10:30; the securities window at 11:00 (sale and unwind proceeds, coupons and draws arrive, then secured-funding payments and securities deliveries are due); the 15:15 securities deadline; the 16:00 close, at which sales execute and instruments are revalued; the 18:45 cash deadline (cash parts of coverage deficits, variation margin, close-out amounts, collateral interest, fees, then receipts); and reconciliation.

An obligation can be met only from resources settled at a strictly earlier position, so a sale decided after a margin call settles too late to meet it. At each deadline obligations are paid in full in settlement order until the first that cannot be. That obligation is the **liquidity failure**; its unmet amount is its amount less the free cash, or post-haircut value of free eligible inventory, available at that point. Nothing is part-paid except that unwind proceeds reduce an amount due to the lender. After a failure nothing further settles on the path. Insolvency (NAV at or below zero at a close) is recorded independently and does not stop the path. A missing input, invalid action or solver error gives a computational status, never a financial failure. After every state change the engine checks that assets less liabilities equal NAV, the free-cash identity over disjoint flow categories, non-negative balances and inventory conservation.

A failure with an unmet amount below 1e-6 (about one dollar) is **numerical-scale**; any other is **economically significant**, a label meaning only "not below that threshold". The contractual definition is unchanged and the two are counted apart in every failure count.

## Funding, margin and collateral mechanics

A coverage deficit (repo pool, standby pool or independent amount) is one obligation due by the cash deadline; the fund may elect at the decision to meet part of it in securities, judged in the securities window, and the rest is due in cash. Excess collateral is released on request and is free the next business day. A pledged Treasury may be unwound for T+1 settlement if pool coverage holds without it; proceeds go first to amounts due to the lender, then to prepay overnight repo, then to free cash. New borrowing is always fully collateralised.

Funding stress starts on day 5 through six coordinates: overnight rollover on that day (1, 0.5, 0.25 or 0), repo haircut from the next day (5%, 7% or 10%, with liquidation costs to match), uncommitted availability (1 or 0), term renewal (yes or no), independent-amount multiplier (1 or 1.5) and standby limit (0 or 5): a lattice of 192 points. Three named points are the stochastic funding regimes:

| Regime | Overnight rollover on day 5 | Haircut | Uncommitted availability | Term renewal | Independent-amount multiplier |
|---|---:|---:|---:|---|---:|
| Normal | 1 | 5% | 1 | yes | 1.0 |
| Tightened | 0.5 | 7% | 0 | yes | 1.0 |
| Severe | 0.25 | 10% | 0 | no | 1.5 |

A fourth named point, complete withdrawal of overnight funding, is used only for flat-market outcomes and reverse stress.

## Market model, data and calibration

The state is the Treasury zero curve at eight nodes (3 months to 10 years) and an equity total-return index. Daily innovations of the eight node changes and the equity log return are independent across days, with mean zero and the covariance of a regime window; rates have no drift or floor, and the index drifts at the overnight rate so the forwards do not drift on a flat market. The law is a multivariate Student-t with one mixing variable shared by all nine components (truncated at its 1e-7 quantile and rescaled so the covariance is exact); Gaussian innovations on the same normal draws are the alternative law. The overnight rate is held at 3.685%. Instruments are revalued deterministically from the state; swaps are discounted on the Treasury curve plus a synthetic spread. Random numbers come from counter-based Philox streams keyed by seed, source and path, so results do not depend on path count, chunking or worker count; principal path identifiers are disjoint from all other paths.

Calibration uses daily data from 3 April 2018 to 31 December 2025 (1,933 changes): the Federal Reserve Board's fitted zero curve, H.15 bill yields, the daily US market return from the Kenneth R. French Data Library, and SOFR for the overnight rate. Dates enter only when every series is present; closures are merged into the next observation, with no interpolation or forward-fill. A likelihood-ratio test rejects the Gaussian (statistic about 9,594 against 2.706). The degrees of freedom, 3.81 (95% likelihood interval 3.56 to 4.11), are fitted to the two series through which the market reaches the fund (the reference book's daily margin outflow and the daily value change of its repo pool) and used in every regime; none of sixteen coverage tests rejects them after Holm adjustment. Regimes: the full sample; an equity-stressed window (4 February 2020 to 2 February 2021); and a rate-stressed window, of largest variance of the repo pool's value change (5 May 2022 to 5 May 2023). Three rate factors (83.8%, 9.1% and 4.5% of variance) define stress shocks only.

## Counterparty default and close-out

Each dealer's default intensity is a(t) exp(beta Z(t−1)), with Z a market-distress index from the cumulative equity sell-off, normal with variance t/30 under either law, and beta the dependence parameter. The scale a(t) is solved day by day on at least 4,000,000 calibration paths to match a target marginal default curve, then frozen; nine further calibration sets measure calibration uncertainty. At a default, margin stops and unsettled calls are void; collateral last settled two days earlier stands; the close-out value is fixed ten business days later; the settlement amount is replacement cost with unpaid interest, less margin held, plus margin posted. The fund pays a negative amount in full the next day; a positive amount is an unsecured claim with 40% recovery and no recovery cash inside the horizon. Terminated hedges are not replaced. Exposure profiles come from an exposure-only engine on 200,000 paths; expected credit loss (undiscounted, real-world; not CVA) and the default-exposure dependence measure from a stored 1,000,000-path record.

## Decision policies

Every policy sees only the 10:30 information: prior-close marks, balances, inventory, notified obligations and terms in force. Each proposed action is checked against contract terms and jointly against cash and inventory; a rejected action is recorded and omitted. Only amounts the lender does not roll are repaid, and excess collateral above 2% of a requirement is released.

- **Never sells.** Meets deficits in free securities where possible and funds cash needs from free cash, then uncommitted borrowing, then the standby facility.
- **Waterfall.** As never sells, and also looks one day ahead: a projected shortfall is raised by selling free Treasuries shortest first, then unwinding pool collateral the day before the lender is due, then selling equities within the daily limit.
- **Buffer.** As the waterfall, and also restores free cash to its opening level by selling, borrowing only what sales cannot cover in time.
- **Borrowed buffer.** As the buffer, but the restoration borrows first and sells only what borrowing cannot cover.
- **Rolling-horizon optimising policy.** At each decision a linear program over five planning days, the decision day included, is solved and only day 0 executed. Its lexicographic objective, by sequential cold solves, minimises weighted unmet amounts day by day, then maximises a terminal liquidity buffer, then minimises funding, fee and liquidation cost. Day-ahead margin is forecast as the 95% Gaussian quantile of first-order margin flow under the full-sample covariance. Actions carry a 1e-5 cushion and are rounded towards feasibility; every solution (HiGHS, single thread) passes an independent check of every constraint. Failure is decided by the event engine, never by the solver.

No policy knows the covariance regime, and funding terms not yet notified are assumed unchanged. The rule policies' projections do not count known coupons or cash released earlier as inflows; the rolling-horizon policy's forecast inputs count them. This is disclosed with every comparison that includes it.

## Study design

Cells, path counts, sampling strata, estimators and the reverse-stress method were fixed before the principal run, and the run manifest carries a checksum of the design. Trial figures from paths outside the principal identifiers were known when the four cells with larger samples were chosen. Departures after the run are listed under "Corrections made after the run".

**Principal cells.** Four cells with Student-t innovations, standby limit 5 and 8,000 paths each (seed blocks of 4,000, 2,000 and 2,000):

| Cell | Configuration | Funding | Covariance |
|---|---|---|---|
| Tightened reference | reference fund (leverage 1.4x, cash buffer 10) | tightened | rate-stressed |
| Severe reference | reference fund | severe | rate-stressed |
| Tightened 6.4x | leverage 6.4x, cash buffer 10 | tightened | rate-stressed |
| Tightened reference, full covariance | reference fund | tightened | full sample |

**Designs.**

- *Flat-market outcomes:* every configuration at all 192 lattice points under every policy, on an unmoving market; exact. A cell failing there is a flat-path failure, called deterministic only if every simulated path fails.
- *Resilience:* 22 configuration-regime cells, each under the four rule policies on identical paths (88 cells): the reference under three funding and three covariance regimes; 6.4x under three funding regimes (rate-stressed) and under tightened funding with the full-sample and equity-stressed covariances; 2.4x, 4.4x, cash 5 and cash 20 under tightened and severe funding (rate-stressed). Paths: 8,000 in principal cells, 4,000 in the cash-20 tightened cell, 2,000 elsewhere.
- *Contract terms:* twelve one-at-a-time variants (renewal notice 0 and 1 day; received margin restricted; same-cutoff netting; independent amount held by the dealer; standby limit 0 and 10; one-day grace period; no unwinds; all repo overnight; all repo term; NAV-decline termination), under waterfall and buffer, paired with the reference.
- *Tail law:* Gaussian innovations on the same paths and normal draws.
- *Dealer default:* on the reference fund, covariance (full-sample, rate-stressed) by funding (normal, tightened) by default (none, forced default of Dealer A), under waterfall and buffer, with beta at 0 and 1, 2,000 weighted paths per arm.
- *Optimising policy:* against the rule policies on identical paths in the tightened reference, severe reference and tightened 6.4x cells by targeted sampling, and on 300 random paths under normal funding with the full-sample covariance.
- *Sizing comparison:* a first-order model of daily cash and collateral demands, used to size the study, set beside the engine on the same market numbers.

**Estimation.** Incidence carries an exact two-sided 95% Clopper-Pearson interval; with no event, the one-sided 95% upper bound (about 0.15% at 2,000 paths, 0.075% at 4,000, 0.037% at 8,000). Paired binary differences on every path use the exact McNemar test and the Newcombe score interval; on targeted samples, an exact design-weighted sign-flip test and a normal interval with the variance stated below; the dealer-default contrasts on weighted paths, a batched jackknife normal interval. Continuous outcomes use a paired bootstrap. The precision target for a paired difference is a half-width of at most the larger of 0.5 percentage points and 10% of the difference. Intervals are marginal and not jointly valid across contrasts reported together; Holm-adjusted exact p-values are published beside them. Paths with a computational status are excluded and bounded both ways; a cell with more than 0.1% of them is not reported as a finding. Convergence compares halves and seed blocks; no claim is made with fewer than 100 events.

**Targeted paired sampling.** Where a comparison arm need not run on every path, it runs on a certainty stratum (every path on which the reference arm fails, plus the 500 of lowest minimum headroom, capped and subsampled where larger) and a random stratum drawn without replacement from the rest. Estimates are Horvitz-Thompson with inverse-probability weights; the variance is the stratified variance with finite-population correction plus the simulation variance of the full-cell value. For contract terms only, a variant under which any random-stratum path changes outcome is run on every path.

**Reverse-stress search.** A shock is a total move in the three rate factors and equity, ramped over one or five business days from day 5 and then held. Severity is its Mahalanobis distance under the ramp length times the full-sample covariance; the domain is the ball of radius 8 in whitened coordinates; funding is not folded into severity, so results form a frontier over lattice points. Directions are 256 scrambled Sobol directions plus 8 axes and 16 diagonals (1,024 at the reference fund's named points for the three selling policies with the five-day ramp). Under probe and bisect, each direction is evaluated at the current best radius, and a failing one is bisected on the 0.25 grid and then to 0.01; a compass search refines the best candidate (at most 100 evaluations) and a cone of 64 points at 0.98 of its radius verifies it, with up to five replacements before the search is flagged unconverged. Failures are replayed through the full engine. Flat-market failures have severity zero and are not searched.

Probe and bisect matches a full radial scan only if failure is monotone along each direction. Each search audits 8 random directions, evaluated at every grid point up to the best radius found by the probe; a search with a violation is repeated with the full scan, which evaluates radii 0.25 to 8 over all directions and stops after the first radius at which any direction fails. The angular resolution is about 0.38 radians for 256 directions and 0.25 for 1,024, implying a possible overstatement of the least severity found of up to about 7.5% and 3.2% for a locally flat boundary. This bound assumes monotone failure along directions; it is not a bound on failures missed because that assumption fails, and a failure interval narrower than 0.25 along a direction can be missed.

## Results

### Scale of the run

The principal run took 2 h 03 min on 8 worker processes (30 November 2026, 17:44:06 to 19:46:59, UTC−05:00), with 612,462 path runs and 638 reverse-stress searches. Later sessions computed four cells again (3 min) and repeated 40 searches with the full scan (about 24 min, derived from machine time; no session record). In total: 631,462 path runs and about 70,619 machine seconds. The published set holds 985 files. The claim register has 29,105 entries: 28,314 reported, 725 not computed (371 of them by design), 64 not applicable and 2 unconverged. Over the 602,382 stored per-path records, the stored-record check finds 0 paths breaking the cash and collateral reconciliation and 0 with a computational status.

### Failure incidence by policy

Failures and paths, Student-t innovations, rate-stressed covariance unless stated. "Percentage points" is abbreviated pp below.

| Cell | Never sells | Waterfall | Buffer | Borrowed buffer |
|---|---|---|---|---|
| Tightened reference | 110/8000 (1.375%) | 23/8000 (0.2875%) | 2/8000 (0.025%) | 2/8000 (0.025%) |
| Severe reference | 8000/8000 (deterministic: the flat-market path fails) | 1705/8000 (21.31%; 1,698 economically significant, 7 numerical-scale) | 9/8000 (0.11%) | 73/8000 (0.91%) |
| Tightened 6.4x | 7119/8000 (88.99%) | 7107/8000 (88.84%) | 719/8000 (8.99%) | 2431/8000 (30.39%) |
| Tightened reference, full covariance | 16/8000 (0.20%) | 2/8000 (0.025%) | 0/8000 | 0/8000 |

- Under normal funding, the reference fund with the rate-stressed covariance had no failure observed in 2,000 paths under each of the four rule policies (one-sided 95% upper bound 0.15%).
- In the severe reference cell, borrowed buffer minus buffer is +0.80 pp, 95% interval about [+0.62, +1.02] pp: restoring the buffer by borrowing fails more often than restoring it by selling.
- In the tightened 6.4x cell, never sells minus waterfall is −0.15 pp, interval about [−0.52, +0.22] pp: not distinguishable.
- Over all 88 resilience cells, 280,000 paths contain 64,892 contractual failures: 64,868 economically significant and 24 numerical-scale. This pooled count is not a failure rate, since every figure is conditional on configuration, funding regime, covariance regime and policy.

### Solvency at failure

In all 96 cells with failures, every failing path had positive NAV at failure, and the median NAV at failure lies between 0.99 and 1.06 of opening NAV across those cells. In every cell with failures, the contractual-failure boundary was reached while the fund was solvent.

### Leverage and cash buffer

Rate-stressed covariance, failures/paths. Under severe funding never sells fails on every path in every configuration.

| Configuration | Severe: waterfall | Severe: buffer | Severe: borrowed buffer |
|---|---|---|---|
| Cash 20 | 52/2000 | 0/2000 | 0/2000 |
| Cash 10 (reference) | 1705/8000 | 9/8000 | 73/8000 |
| Cash 5 | 1995/2000 | 1976/2000 | 1978/2000 |
| Leverage 2.4x | 823/2000 | 9/2000 | 94/2000 |
| Leverage 4.4x | 1400/2000 | 52/2000 | 380/2000 |
| Leverage 6.4x | 1994/2000 | 1622/2000 | 1683/2000 |

| Configuration | Tightened: never sells | Waterfall | Buffer | Borrowed buffer |
|---|---|---|---|---|
| Cash 20 | 0/4000 | 0/4000 | 0/4000 | 0/4000 |
| Cash 5 | 630/2000 | 121/2000 | 13/2000 | 78/2000 |
| Leverage 2.4x | 134/2000 | 32/2000 | 0/2000 | 1/2000 |
| Leverage 4.4x | 530/2000 | 325/2000 | 5/2000 | 42/2000 |

Where counts are large enough to be told apart, incidence rises with leverage and falls with the cash buffer under every policy that sells. In every row of these tables the buffer policy has the fewest failures (tied at zero in some rows), and the borrowed buffer has at least as many as the buffer. Low-leverage and large-buffer cells with no or few failures in 2,000 paths cannot be told apart from the reference on incidence below about 0.15%. These gradients are measured only under stressed funding with the rate-stressed covariance; the corresponding cells under normal funding or other covariances were not computed (see "Precision, convergence and what was not computed").

### Rolling-horizon optimising policy

The policy was estimated on targeted paired samples with inverse-probability weights, 1,100 of 8,000 paths per cell. In the tightened reference cell the sample is a certainty stratum of 500 paths plus 600 of the other 7,500 at inclusion probability 0.08; in the severe reference and tightened 6.4x cells both strata are sampled, as stated in each record. It was not run in the full-covariance tightened cell. A fourth cell (reference fund, normal funding, full-sample covariance; 300 of 2,000 paths) had no failure under any policy.

| Cell | Optimising incidence [95% interval] | Minus waterfall | Minus buffer | Minus borrowed buffer |
|---|---|---|---|---|
| Tightened reference | 0.38% [0.13, 0.87] | about [−0.22, +0.41] pp, not distinguishable | about [+0.03, +0.68] pp (Holm p about 0.0002) | not stated here |
| Severe reference | 2.86% [2.21, 3.63] | about [−19.5, −17.4] pp | about [+2.1, +3.5] pp | about [+1.4, +2.6] pp |
| Tightened 6.4x | 32.9% [29.0, 36.9] | about [−60.4, −52.5] pp | about [+21.1, +28.6] pp | about [+0.2, +9.4] pp, Holm p 0.25 (not significant after adjustment) |

The optimising policy fails less often than the waterfall in the two cells where the waterfall fails often, and more often than the buffer policy in all three cells. Precision targets for the failure difference are not met in 4 of the 9 policy contrasts (buffer and borrowed buffer in the severe reference and tightened 6.4x cells) and in all 4 sensitivity contrasts.

Terminal free cash, design-weighted mean over sampled pairs in which both arms survive to day 30. "Net" deducts uncommitted borrowing and standby draws newly accepted on the last day.

| Cell and comparison | Gross | Net |
|---|---|---|
| Tightened reference: waterfall vs optimising | 4.53 vs 7.66 (+3.14) | 4.52 vs 2.97 (−1.54) |
| Tightened reference: buffer vs optimising | 14.50 vs 7.66 | 14.50 vs 2.97 |
| Severe reference: waterfall vs optimising | 1.12 vs 5.26 | 1.08 vs 3.24 (+2.16) |
| Tightened 6.4x: optimising minus waterfall | not stated here | +1.69 |

Against buffer and borrowed buffer the optimising policy ends with less free cash on both bases in all three cells. Gross figures flatter the optimising policy: in the tightened reference cell its difference from the waterfall changes sign once financing newly taken on the last day is deducted.

Forecast sensitivities were run on 200 paired paths of the certainty stratum of the tightened reference cell, so each change is that of those paths, not of the cell. A margin-forecast quantile of 0.5 instead of 0.95 raises failure from 3.0% to 17.5% (difference interval about [+9.9, +20.0] pp). A forecast that assumes no uncommitted rollover beyond today lowers it to 0 (about [−6.4, −0.5] pp, Holm p 0.25). A quantile of 0.99 and the scenario's own covariance in the forecast give no distinguishable change.

Disclosure carried by every comparison above: the rolling-horizon policy's forecast inputs count known coupons and cash released earlier as inflows; the rule policies' projections do not.

Over 7,572 optimising-policy path runs there were 0 actions rejected by the engine at execution, 2 rejections by the common action checker on 2 paths, 0 reconciliation violations and 1,415 failures, none with an unmet amount below 1e-5.

### Contract terms

Contrasts run on every one of 8,000 paired paths, waterfall and buffer, rate-stressed covariance; the reference standby limit is 5.

| Change | Cell | Waterfall | Buffer |
|---|---|---|---|
| Standby 5 to 0 | severe reference | 21.3% to 99.9% | 0.11% to 98.55% |
| Standby 5 to 10 | severe reference | 21.3% to 0.53% (0.45% economically significant) | to 0 |
| All repo overnight | tightened reference | 0.29% to 99.96% | 0.03% to 99.96% |
| All repo overnight | severe reference | to 100% | to 100% |
| All repo term | severe reference | 21.3% to 4.05% (2.75% economically significant) | to 0 |
| Renewal notice 0 days | severe reference | to 100% | 0.11% to 5.58% |
| Grace period 1 day | severe reference | 21.3% to 16.99% (16.51% economically significant) | to 0 |
| Received margin restricted | severe reference | 21.3% to 18.3% (about [−3.46, −2.57] pp) | unchanged |
| Standby 5 to 0 | tightened reference | 23 to 862 of 8,000 (10.78%) | 2 to 38 (0.48%) |
| Standby 5 to 0 | tightened 6.4x | 88.8% to 93.2% | 9.0% to 13.1% |
| Standby 5 to 0 | tightened reference, full covariance | 2 to 272 (3.40%) | 0 to 13 |

The near-100% figures under all-overnight repo and without the standby facility are mostly deterministic consequences of the term (the flat-market path itself fails), not tail estimates. The three changes of the buffer policy from 0.11% to 0 rest on 9 paths against 0 and are not significant after Holm adjustment (adjusted p 0.125). Restricting the use of received margin lowers waterfall failure in the severe reference cell. The other contract-term contrasts are targeted samples of 1,500 or 2,000 pairs.

### Tail law

Gaussian against Student-t innovations, paired on the first 2,000 or 4,000 paths of each cell.

| Cell and policy | Paths | Student-t | Gaussian | Gaussian minus Student-t [95% interval] |
|---|---:|---:|---:|---|
| Severe reference, waterfall | 4,000 | 21.5% | 25.2% | +3.67 pp [+2.49, +4.86] |
| Tightened 6.4x, buffer | 4,000 | 8.5% | 6.58% | −1.92 pp [−2.80, −1.06] |

After Holm adjustment only these two of the 12 tail-law contrasts remain, and they have opposite signs, so no single direction of the tail-law effect can be claimed. Four waterfall-against-buffer contrasts under Gaussian innovations are also reported: −25.2 pp in the severe reference cell, −83.1 pp in the tightened 6.4x cell, and no failure under either policy on 2,000 paths in the tightened reference and full-covariance tightened cells.

### Dealer default

A forced default of one dealer was studied in 16 contrasts of 2,000 weighted paths on the reference fund under waterfall and buffer. No increase in the fund's failure incidence was observed in any contrast: at most 5 failures in an arm, none in either arm in 12 of 16, and none significant after adjustment. The default raises mean minimum headroom in 12 contrasts (by +0.05 to +0.35) and lowers it in the four buffer contrasts under tightened funding (by −0.024 to −0.038, intervals excluding zero). Close-out settles inside the horizon on about 72% of paths with the dependence parameter at 0 and 70% at 1. Close-out figures state apart the paths they are taken over, the paths on which the quantity is not defined (the fund's own failure came first, or the close-out valuation fell after the horizon) and computational paths.

The dependence measure (1,000,000 paths) and exposure profiles (200,000 paths) are published in separate records. Under this model, dependence of default on the margined exposure the fund carries is weak: with daily cash margin, exposure at default is the market move during the close-out period, and an intensity driven by the past market is not related to that later move when daily innovations are independent.

### Reverse stress

Results below are least-severe failures found by the search within the stated domain, direction set and resolution. None is a minimum, a global minimum or a guarantee, and "no failure found" never means "cannot fail".

Of 638 searches, 121 found a failure, 163 are flat-path failures (no search made) and 354 found no failure in the domain; 15 fell back to the full scan after an audit violation; 2 current results are unconverged and carry no least-severe statement.

| Frontier, reference fund, five-day ramp, 192 funding points | Failure found | Flat-path failure | No failure found |
|---|---:|---:|---:|
| Waterfall | 78 | 36 | 78 |
| Buffer | 0 | 36 | 156 |

Of the 78 waterfall points with a failure found, 54 have an economically significant failure. Over the 53 of them that converged, the least-severe shock found has median 5.83, smallest 0.83 and largest 6.96 (severity units); the unconverged one last found a failure at 0.76. The other 24 points state a least-severe failure found of numerical scale and no least-severe economically significant failure. Those 24 are full-scan results: a full scan stops at the first radius at which any direction fails, so no economically significant failure further out was searched for. This is a limitation of those 24 results, not a statement that no economically significant failure exists inside the domain; other published records show economically significant failures further out at 12 of the 24.

Audit of the monotonicity assumption. Over 475 audited searches and 3,800 audited directions there were 22 violations in 15 searches: a pooled one-sided 95% upper bound on the violation rate of 0.83%. All violations lie in one family (reference fund, waterfall, five-day ramp), where the bound is 2.59%. The pooled bound is therefore lower than the bound in the family where the violations occur.

Forty searches in the lattice-point classes where violations occurred (zero overnight rollover with full uncommitted availability; no term renewal with no standby facility) were repeated with the full scan, keeping the earlier results as superseded. For any failure, the full scan found a less severe failure in 16, a failure where none had been found in 10, an equal result in 8, and none by either method in 6. For economically significant failures: smaller in 9, equal in 8, found only by the full scan in 4, found only by the earlier method in 7, none by either in 12. The two methods therefore disagree in both directions on these points, and neither dominates.

"No failure found" rests on the monotonicity assumption in 348 of the 354 cases. The resolution bounds stated in the study design do not cover failures missed because failure is not monotone along a direction. This analysis of non-monotonicity was made after results were seen and is exploratory.

### Flat-market outcomes

Lattice points (of 192) at which each policy fails on a market that does not move. Exact.

| Configuration | Never sells | Waterfall | Buffer | Borrowed buffer | Optimising |
|---|---:|---:|---:|---:|---:|
| Reference | 66 | 36 | 36 | 36 | 36 |
| Cash 20 | 42 | 0 | 0 | 0 | 0 |
| Cash 5 | 78 | 60 | 60 | 60 | 60 |
| Leverage 2.4x | 114 | 36 | 36 | 36 | 40 |
| Leverage 4.4x | 116 | 36 | 36 | 36 | 66 |
| Leverage 6.4x | 166 | 108 | 80 | 80 | 60 |

At 2.4x and 4.4x the optimising policy fails on the flat market at more lattice points than the rule policies that sell; at 6.4x at fewer.

### First-order sizing against the engine

The first-order sizing model, used only to size the study, is replaced by engine results in 45 figures and withdrawn in 27. On the 36 replaced figures that carry both counts on the same 144,000 paths, the sizing model gives 15,628 failures and the engine 14,797; the sizing model has more in 9 figures, fewer in 2 and the same in 25.

## Precision, convergence and what was not computed

Precision targets were met for 933 figures and not met for 123: policy differences 76, declared sensitivities 36 of 36, tail law 10 and expected credit loss 1. For exposure profiles, 2,511 profile-days met their target and 9 did not.

Of 52 convergence checks, 30 were eligible and all passed; 22 make no claim (20 with fewer than 100 events, 2 with a zero or undefined standard error).

Not computed, each entered in the claim register with its reason: 32 of 54 resilience cells of an earlier, larger grid (normal funding and the full-sample and equity-stressed covariances for 2.4x, 4.4x, cash 5 and cash 20, and four cells of 6.4x); lattice-wide reverse-stress frontiers other than waterfall and buffer on the reference fund with the five-day ramp (other policies, ramps and configurations are searched at the named points only); cell-level quantities of the sampled optimising arm; and the 27 withdrawn sizing figures.

## Corrections made after the run

All are recorded in the published records.

1. A bookkeeping defect under the one-day grace variant gave 9 paths of one cell a computational status (0.11%, above the 0.1% limit). It was corrected and the four cells of that variant were computed again; that cell's failures changed from 1,350 to 1,359 of 8,000. Earlier records are kept as superseded.
2. Forty reverse-stress searches were repeated with the full scan, as described above.
3. The optimising arm was kept on its declared sample; the escalation to every path applies to contract terms only.
4. Exposure profiles were computed by the exposure-only engine on 200,000 paths, because the stored counterparty record holds none.
5. Labels and counts in the published records were corrected without changing any estimate: paths on which a quantity is not defined are stated apart from computational paths, and the sampling of paired contrasts is stated. Record versions: headline 2, calibration 2, register 4.
6. The reverse-stress worker pool starts its processes by spawn on every platform, because a fork-based pool could deadlock on Linux. The study ran on macOS and is not affected.

## Limitations

- The fund, contracts, funding terms, liquidation costs, swap spread and credit parameters are synthetic, and funding regimes carry no probabilities; only conditional incidences for this institution are stated.
- Daily innovations are independent, with no volatility clustering inside the 30 days; heavy tails are extrapolated through one mixing variable shared by rates and equity. The overnight rate is constant beside a moving discount curve, and rates have no floor.
- Leverage and cash gradients are measured only under stressed funding with the rate-stressed covariance; other funding and covariance cells of these configurations were not computed. Cells of 2,000 paths without failure are bounded at about 0.15% and cannot be ranked below that.
- Contract-term effects are measured on two policies under two funding regimes, at the reference fund, except the removal of the standby facility, which is also measured at leverage 6.4x and with the full-sample covariance.
- The optimising policy is compared in three cells by targeted sampling with inverse-probability weights; in each, a sampled path of the random stratum changed outcome, so no bound on the unsampled remainder applies and each estimate is the design-weighted change over the sample. Its forecast inputs differ from the rule policies' as disclosed.
- Failures are rare at the reference under normal and tightened funding, so the dealer-default comparisons rest mostly on minimum headroom, and the tail-law contrasts in those cells observe few or no failures. Default dependence on margined exposure is weak by construction of the intensity model. Terminated hedges are not replaced.
- Reverse-stress results depend on an audited but violated monotonicity assumption, concentrated in one family; resolution bounds do not cover misses from non-monotonicity; at 24 waterfall frontier points no least-severe economically significant failure is stated.
- Reproduction is sample-based (see "Reproducing the results").

## Data sources and notices

| Source | Use | Redistribution |
|---|---|---|
| Board of Governors of the Federal Reserve System, fitted Treasury zero curve (feds200628) | zero rates 1 to 10 years | processed extract committed |
| Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates | 3- and 6-month bill yields; 5-year constant-maturity yield as a cross-check | processed extract committed |
| Federal Reserve Bank of New York, SOFR | overnight rate; short end of the swap spread | processed extract committed with notices |
| Kenneth R. French Data Library, Fama/French 3 Factors [Daily] | daily market return | raw file not redistributed; derived parameters published |

Citations, as recorded in the data manifest:

- Gurkaynak, R. S., Sack, B. and Wright, J. H. (2007), The U.S. Treasury yield curve: 1961 to the present, Journal of Monetary Economics 54(8), 2291-2304. Data: Board of Governors of the Federal Reserve System, feds200628.
- Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates, Data Download Program. Treasury constant-maturity yields: U.S. Department of the Treasury.
- Kenneth R. French Data Library, Fama/French 3 Factors [Daily], https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html; Fama, E. F. and French, K. R. (1993), Common risk factors in the returns on stocks and bonds, Journal of Financial Economics 33(1), 3-56.
- © 2026 Federal Reserve Bank of New York. Content from the New York Fed subject to the Terms of Use at newyorkfed.org.

Notices, reproduced verbatim from the data manifest:

> Fitted Treasury zero curve: Not an official Federal Reserve statistical release; staff research data subject to delay, revision or methodological change without notice.

> H.15: Source: U.S. Department of the Treasury, via the Federal Reserve H.15 release.

> Kenneth R. French Data Library: Copyright Eugene F. Fama and Kenneth R. French. Raw values are not redistributed; obtain the file from the provider.

> SOFR: The Secured Overnight Financing Rate (SOFR) data is subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of the SOFR data by MarginBound, does not sanction or endorse any particular republication, and has no liability for your use. The Secured Overnight Financing Rate (SOFR) Data and Broad General Collateral Rate (BGCR) Data are calculated using data provided under a license granted to the New York Fed by DTCC Solutions LLC (“Solutions”), an affiliate of The Depository Trust & Clearing Corporation. Solutions, its affiliates, and third parties from which they obtained data have no liability for the content of this material. MarginBound is not affiliated with the New York Fed. The New York Fed does not sanction, endorse, or recommend any products or services offered by MarginBound. Modified content: the published rate is converted from percent to decimal and only the effective date and rate are retained; the modification is not attributable to the New York Fed.

The equity parameters are estimated from the file F-F_Research_Data_Factors_daily_CSV.zip, downloaded on 28 November 2026 (SHA-256 96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89). Only derived statistics are published; the source data are not redistributed. The swap spread, funding terms, credit parameters and liquidation costs are synthetic assumptions.

## Reproducing the results

Three levels of checking are distinguished.

1. **Rebuilding every published result from the published per-path records** (`verify published`). The published set is checked against its manifest, the packed per-path records are restored into a separate folder, every result, comparison and the claim register are rebuilt from them alone, and each of the 284 published result files is compared byte for byte with its rebuilt copy. Nothing is simulated; this checks the derivation of every reported figure from the records.
2. **Sample-based verification** (`verify reproduction`). A sample of 96 paths, 24 deterministic scenarios and 3 reverse-stress searches, declared before the principal run by a seeded draw, is simulated again and compared with the published records, together with the rebuild of step 1. Agreement is required bit for bit on the platform that generated the records, macOS on Apple silicon (Darwin/arm64), and within a stated numerical tolerance elsewhere, where floating-point results may differ in their last digits.
3. **Complete independent computational reproduction** of the study, with every path and search simulated again, was not performed. Sample-based verification is not a substitute for it.

Commands, from a clean checkout:

```
uv sync --frozen
uv run marginbound verify published
uv run marginbound verify reproduction --published data/study
uv run marginbound verify release
```

The last command checks the tree against the release manifest (`release/manifest.json`): the size and SHA-256 checksum of every tracked file, the lock file checksum, the source digest and the checksum of the published set's manifest.

The reconciliation check over all stored paths (`uv run marginbound verify invariants`) needs the local study store and cannot run from a clean checkout. The rate calibration can be regenerated from the committed extracts; the equity calibration needs the French library file of the same vintage (checksum above).

## Evidence index

Paths are relative to the repository root. Fields are those of each file's `payload`.

| Statement or table | File | Field |
|---|---|---|
| Run duration, workers, path runs, searches, later sessions, machine seconds | data/study/run_sessions/summary.json | payload.first_run, payload.later_sessions, payload.totals |
| Design checksum carried by the run | data/study/run_manifest/a1bae5d161c99ec6.json | payload (design checksum) |
| Published files (985) | data/study/publication/manifest.json | payload.files, payload.listing |
| Claim register counts (29,105; 28,314; 725; 371; 64; 2) | data/study/claim_register/register.json; data/study/headline/headline.json | payload.coverage; payload.register.by_status, payload.register.not_computed_by_reason |
| Stored per-path records, reconciliation and computational status (602,382; 0; 0) | output of `marginbound verify invariants` on the local store; data/study/headline/headline.json | payload.computational_paths |
| Failure incidence in the four principal cells; normal-funding cell; pooled 88-cell counts | data/study/headline/headline.json | payload.resilience[] (counts, failure_incidence, economic_failures, numerical_failures) |
| Buffer vs borrowed buffer (+0.80 pp); never sells vs waterfall (−0.15 pp) | data/study/headline/headline.json | payload.headline_policy_differences[] |
| Numerical-scale definition; conditioning statement | data/study/headline/headline.json | payload.numerical_scale, payload.conditioning |
| Solvency at failure (96 cells; 0.99 to 1.06) | data/study/claim_register/solvency_at_failure.json | payload.claims |
| Leverage and cash tables | data/study/headline/headline.json | payload.resilience[] |
| Optimising policy incidence, contrasts, Holm p-values, sample design, terminal free cash gross and net, sensitivities, disclosure | data/study/headline/headline.json; data/study/claim_register/failure_incidence.json | payload.optimised_policy[] (failure, p_value_holm, design, terminal_liquidity_gross, terminal_liquidity_net, sensitivity, disclosure) |
| Precision targets not met in optimising-policy contrasts | data/study/headline/headline.json | payload.precision_targets.by_quantity |
| Optimising-policy path runs, rejections, failures (7,572; 0; 2; 0; 1,415) | data/study/optimiser/properties.json | payload.total, payload.statement |
| Contract-term table and adjusted p 0.125 | data/study/contrast/*.json (factor "contract_term"); data/study/headline/headline.json | payload.contract_terms.contrasts |
| Grace-variant recomputation (1,350 to 1,359) | data/study/headline/headline.json; data/study/study_results/summary.json | payload.contract_terms.cells_computed_again; payload.cells_computed_again |
| Tail-law contrasts and Gaussian waterfall-vs-buffer contrasts | data/study/contrast/*.json (factor "law"); data/study/headline/headline.json | payload.tail_law[] |
| Dealer-default contrasts, headroom changes, close-out inside horizon, close-out counts | data/study/contrast/*.json (factor "default"); data/study/headline/headline.json; data/study/interaction/*.json | payload.interaction.default_effects, payload.interaction.close_out_counts, payload.interaction.decompositions |
| Exposure profiles and dependence measure | data/study/exposure/exposure-eb435292d7e37f7b.json; data/study/dependence/dependence-eef8544a0bf7623f.json | payload; sample, books |
| Reverse-stress outcomes (638; 121; 163; 354; 15; 2) | data/study/headline/headline.json | payload.least_severe_shock.outcomes, .fell_back, .unconverged |
| Frontier counts and least-severe statistics (78/36/78; 54; 53; 5.83, 0.83, 6.96; 0.76; 24; 12 of 24) | data/study/headline/headline.json; data/study/reverse/*.json | payload.least_severe_shock.frontiers |
| Angular resolution and implied overstatement | data/study/headline/headline.json; data/study/reverse/*.json | payload.least_severe_shock.named_points[] (angular_resolution) |
| Monotonicity audit (475; 3,800; 22; 15; 0.83%; 2.59%) | data/study/reverse_audit/pooled.json; data/study/headline/headline.json | payload.audit, payload.concentration; payload.least_severe_shock.pooled_audit |
| Forty repeated searches and their comparison; 348 of 354 | data/study/reverse_audit/pooled.json; data/study/headline/headline.json | payload.repetition; payload.least_severe_shock.non_monotonicity, .repeated_with_full_scan |
| Flat-market outcome table | data/study/headline/headline.json | payload.flat_path_failures.by_configuration_and_policy |
| Sizing comparison (45; 27; 36; 144,000; 15,628; 14,797; 9/2/25) | data/study/headline/headline.json; data/study/sizing/comparison.json | payload.sizing; payload.cells |
| Precision targets (933; 123; 76; 36; 10; 1; 2,511; 9) | data/study/headline/headline.json | payload.precision_targets |
| Convergence (52; 30; 22; 20; 2) | data/study/headline/headline.json; data/study/convergence/headline.json | payload.convergence; payload.records |
| Reproduction sample (96 paths, 24 scenarios, 3 searches; platform) | data/study/reproduction_sample/sample.json | payload.paths, payload.scenarios, payload.searches, payload.platform |
| Calibration figures (tail parameter, likelihood-ratio statistic, windows, explained variance, overnight rate) | data/calibration/parameters.json | distribution, regimes, factors, as_of.overnight |
| Source citations and notices | data/manifest.json; data/calibration/parameters.json | sources[].citation, sources[].notice |
