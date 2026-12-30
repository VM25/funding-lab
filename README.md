# MarginBound

Funding, collateral and counterparty failure in a synthetic leveraged fund, simulated day by day over 30 business days.

**Website:** [marginbound.netlify.app](https://marginbound.netlify.app)

![The MarginBound overview: under severe lending, a solvent fund misses a USD 12.02m repo repayment on day 10 with USD 3.70m of cash on hand](.github/marginbound.png)

Modelled results for a synthetic institution. Not an estimate for any actual fund.

## What is modelled

The fund has a net asset value of USD 100m and balance-sheet leverage of 1.4x in the reference configuration. It holds Treasury notes and equities, finances part of its Treasuries by repo, and has short equity forwards and pay-fixed swaps with two dealers. Each business day runs through repo rollovers and renewals, margin calls, collateral tests, sales that settle the next day, and the 15:15 and 18:45 settlement deadlines.

A **liquidity failure** is the first contractual payment or collateral delivery that cannot be met at its deadline. Insolvency, net asset value at or below zero, is recorded separately. The study varies leverage, the cash buffer, lender behaviour, the market regime, contract terms, a dealer default and five decision policies, and searches for the least severe market shock that causes a failure.

Every result is conditional on the stated fund, lender behaviour, market regime and policy. No unconditional failure probability is stated.

## Main findings

- **The fund runs out of cash while solvent.** In all 96 conditions with failures, every failing trial had positive net asset value at the missed payment; the median net asset value at failure lies between 0.99 and 1.06 times opening.
- **Reference fund, tightened lending, rate-stressed market:** a missed payment in 110 of 8,000 trials when the fund never sells, 23 under the waterfall policy, 2 under the buffer policy and 2 under the borrowed buffer.
- **Severe lending:** the waterfall policy misses a payment in 1,705 of 8,000 trials (21.31%), the buffer policy in 9 and the borrowed buffer in 73; never selling fails in every trial.
- **Leverage 6.4x, tightened lending:** 7,119 of 8,000 trials fail when never selling, 7,107 under the waterfall, 719 under the buffer and 2,431 under the borrowed buffer.
- **Contract terms:** removing the standby facility raises failure under severe lending from 21.3% to 99.9% for the waterfall policy and from 0.11% to 98.55% for the buffer policy.
- **Optimising each day's decisions** fails less often than the waterfall where the waterfall fails often, but more often than the buffer policy in all three conditions compared, and ends day 30 with less free cash than the buffer policies.
- **A dealer default** raised the fund's failure incidence in none of 16 comparisons.
- **Reverse stress,** over 192 combinations of funding terms under the waterfall policy: 36 fail on a market that does not move, 78 fail under some shock in the searched range and 78 show no failure there. Over the 53 converged points with an economically significant failure, the least severe shock found has a median severity of 5.83.

The [technical report](report/technical-report.md) sets out the methods, every result with its interval, what was not computed, and the limitations.

## The website

Seven views: Overview, Funding, Counterparty, Collateral, Stress, Reverse stress and Methodology. Every figure on the site carries the published file and field it comes from; combinations that were not modelled read "Not computed" and cannot be selected as results.

```
cd frontend
npm ci
npm run dev
```

The browser checks (`npm run check`) run against a running site: behaviour, accessibility, layout, wording, and a comparison of every displayed figure with the published results.

## Reproducing the results

From a clean checkout, with [uv](https://docs.astral.sh/uv/) and Python 3.12:

```
uv sync --frozen
uv run marginbound verify published
uv run marginbound verify reproduction --published data/study
uv run marginbound verify release
```

`verify published` rebuilds every published result from the published per-trial records and compares each file byte for byte. `verify reproduction` simulates a sample of 96 trials, 24 scenarios and 3 reverse-stress searches again and compares them with the published records, bit for bit on macOS on Apple silicon and within a stated tolerance elsewhere. `verify release` checks every tracked file against the release manifest. A complete independent recomputation of the whole study was not performed.

## Repository

| Path | Contents |
|---|---|
| `src/marginbound` | Simulation engine, study runner, verification and export (Python) |
| `config` | Fund, funding and study configuration |
| `data` | Processed market data extracts and the published study results |
| `report/technical-report.md` | Methods, results, limitations, data sources and notices |
| `release/manifest.json` | Size and checksum of every file in the frozen release |
| `frontend` | The website (React, TypeScript, Vite) and its browser checks |
| `tests` | Engine, study and reporting tests |

## Data sources and notices

| Source | Use |
|---|---|
| Board of Governors of the Federal Reserve System, fitted Treasury zero curve (feds200628) | Zero rates, 1 to 10 years |
| Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates | 3 and 6 month bill yields |
| Federal Reserve Bank of New York, SOFR | Overnight rate |
| Kenneth R. French Data Library, Fama/French 3 Factors [Daily] | Daily market return; derived parameters only |

The swap spread, funding terms, credit parameters and liquidation costs are synthetic assumptions. Full citations are in the technical report.

> Fitted Treasury zero curve: Not an official Federal Reserve statistical release; staff research data subject to delay, revision or methodological change without notice.

> H.15: Source: U.S. Department of the Treasury, via the Federal Reserve H.15 release.

> Kenneth R. French Data Library: Copyright Eugene F. Fama and Kenneth R. French. Raw values are not redistributed; obtain the file from the provider.

> © 2026 Federal Reserve Bank of New York. Content from the New York Fed subject to the Terms of Use at newyorkfed.org.

> SOFR: The Secured Overnight Financing Rate (SOFR) data is subject to the Terms of Use posted at newyorkfed.org. The New York Fed is not responsible for publication of the SOFR data by MarginBound, does not sanction or endorse any particular republication, and has no liability for your use. The Secured Overnight Financing Rate (SOFR) Data and Broad General Collateral Rate (BGCR) Data are calculated using data provided under a license granted to the New York Fed by DTCC Solutions LLC (“Solutions”), an affiliate of The Depository Trust & Clearing Corporation. Solutions, its affiliates, and third parties from which they obtained data have no liability for the content of this material. MarginBound is not affiliated with the New York Fed. The New York Fed does not sanction, endorse, or recommend any products or services offered by MarginBound. Modified content: the published rate is converted from percent to decimal and only the effective date and rate are retained; the modification is not attributable to the New York Fed.
