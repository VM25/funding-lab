# MarginBound

**Institutional Funding, Collateral & Counterparty Risk**

[Explore MarginBound](https://marginbound.netlify.app) · [Technical report](report/technical-report.md)

A quantitative finance project examining how market movements, borrowing constraints, collateral requirements and counterparty defaults affect the ability of a leveraged investment fund to meet its financial obligations.

A fund can hold assets worth considerably more than its liabilities and still fail to make a payment. MarginBound explores why that happens, which financial constraints matter most, and whether better funding and collateral decisions can reduce the risk of failure.

![MarginBound overview: a solvent fund with USD 3.70 million in cash misses a USD 12.02 million repo repayment under severe lending conditions](.github/marginbound.png)

## The reference fund

MarginBound follows a synthetic investment fund over 30 business days. The fund holds Treasury securities and equities, borrows against its securities through repurchase agreements (repo), and maintains equity forwards and interest-rate swaps with two derivative dealers.

| Opening balance sheet | USD millions |
|---|---:|
| Cash | 10 |
| Treasury securities | 90 |
| Equities | 40 |
| **Total assets** | **140** |
| Repo borrowing | 40 |
| **Net asset value (NAV)** | **100** |

Opening balance-sheet leverage is 1.4×. Alternative configurations vary leverage, cash reserves, financing arrangements and collateral requirements.

**Liquidity failure** occurs when a contractual cash payment or collateral delivery cannot be met by its deadline. **Insolvency** occurs when NAV reaches zero or below. MarginBound measures these outcomes separately.

## What MarginBound models

| Area | Financial mechanism |
|---|---|
| **Funding liquidity** | Repo repayment, refinancing, borrowing limits, cash availability and asset-sale settlement. A valuable asset cannot satisfy an immediate obligation if its proceeds settle too late. |
| **Collateral management** | Asset eligibility, haircuts (reductions in recognised collateral value), margin calls and restrictions on assets already pledged. |
| **Counterparty credit risk** | Future derivative exposure, contractual netting, default, collateral and recovery. Expected Exposure (EE) measures average positive exposure; Potential Future Exposure (PFE) measures an upper quantile of that exposure. |
| **Wrong-way risk** | The possibility that counterparty exposure increases precisely when the counterparty becomes more likely to default. |
| **Collateral and funding optimisation** | Comparison of conventional decision rules with a five-day rolling-horizon linear optimisation approach that prioritises meeting obligations, preserving liquidity and controlling costs. |
| **Reverse stress testing** | Search for combinations of interest-rate and equity shocks that cause payment failure under specified financing conditions, rather than merely calculating losses from a given shock. |

Market paths are simulated using correlated interest-rate changes and equity returns, calibrated to daily market data from April 2018 through December 2025. A heavy-tailed multivariate Student-t distribution captures unusually large market moves, with a Gaussian alternative for comparison. Positions, collateral values and financial obligations are updated as each path progresses. Decisions use only information available at the time.

## How funding policies compare

Four conventional policies range from never selling assets to proactively maintaining a cash buffer. A fifth policy uses mathematical optimisation to allocate collateral, arrange funding and manage asset sales across a rolling planning horizon.

The following figures represent the percentage of 8,000 simulated paths in which the fund missed a contractual obligation within 30 business days. Each comparison uses the same market paths under rate-stressed covariance conditions.

| Funding conditions | Never sells | Waterfall¹ | Cash buffer² | Borrowed buffer³ |
|---|---:|---:|---:|---:|
| Reference fund · tightened lending | 1.38% | 0.29% | 0.025% | 0.025% |
| Reference fund · severe lending | 100% | 21.31% | 0.11% | 0.91% |
| 6.4× leverage · tightened lending | 88.99% | 88.84% | 8.99% | 30.39% |

¹ Sells or unwinds assets to cover projected shortfalls. ² Restores the cash buffer primarily through asset sales. ³ Restores the cash buffer primarily through borrowing.

## Key findings

- **Positive NAV does not guarantee survival.** Every observed contractual failure across the 96 conditions with failures occurred while the fund was solvent.
- **Funding terms can matter more than market losses.** Under severe lending, removing a USD 5 million standby financing facility increased failure incidence from 21.3% to 99.9% under the waterfall policy and from 0.11% to 98.55% under the cash-buffer policy.
- **More sophisticated optimisation is not necessarily better.** Rolling-horizon optimisation reduced failure incidence relative to the waterfall in the two conditions where the waterfall frequently failed, but performed worse than the cash-buffer rule in all three conditions compared. These estimates use targeted, weighted samples and different forecast inputs.
- **A forced dealer default did not increase observed funding failures** in any of the 16 comparisons. Wrong-way risk was weak in the daily-margined exposure model: default depends on past market distress, while residual exposure depends largely on subsequent market moves. This is not evidence that counterparty risk is unimportant.
- **Funding constraints alone can cause failure.** Across 192 combinations of financing terms, the reference fund under the waterfall policy failed without any market shock in 36 combinations. A failure-inducing market shock was found in 78 others; no failure was found within the searched range in the remaining 78.

## Explore the results

The [interactive website](https://marginbound.netlify.app) presents institutional funding, counterparty exposure, collateral availability, stress scenarios and reverse-stress boundaries, with comparisons across fund configurations and decision policies.

The [technical report](report/technical-report.md) provides the complete methodology, numerical results, uncertainty intervals, validation evidence and limitations.

## Data and limitations

Calibration draws on the Federal Reserve's fitted Treasury zero curve and H.15 interest-rate data, the New York Fed's Secured Overnight Financing Rate (SOFR), and derived equity-market parameters from the Kenneth R. French Data Library. The fund, contractual terms, credit assumptions, funding spreads and liquidation costs are synthetic. Full source attributions and data-use notices appear in the [technical report](report/technical-report.md#data-sources-and-notices).

Results are conditional on the modelled institution, market conditions, financing terms and decision policy, not estimates for an actual fund or unconditional failure probabilities. A reverse-stress search identifies the least severe failure found within its search domain and resolution, not a proven global minimum. The absence of an observed or identified failure is not proof that failure is impossible. Verification includes reconstruction of published results from stored records and sample-based numerical reproduction, not an independent rerun of the entire study.
