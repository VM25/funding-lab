/*
  Copy owned by this view: index labels, short leads and the assumptions table. No figures
  here: every number on the page comes from a dataset.
*/

/** Short labels for the topic index, keyed by the dataset block key. */
export const INDEX_LABEL: Record<string, string> = {
  failure: "Failure and insolvency",
  synthetic_fund: "Synthetic fund",
  day: "Business day",
  funding: "Funding terms",
  market: "Market and default",
  assumptions: "Assumptions",
  policies: "Policies",
  measurement: "Measurement",
  uncertainty: "Uncertainty",
  not_computed: "Not computed",
  limitations: "Limitations",
  corrections: "Corrections",
  checking: "Checking",
  data_sources: "Sources and notices",
};

/** Order of topics on the page. Blocks not listed here follow in dataset order. */
export const TOPIC_ORDER = [
  "synthetic_fund",
  "day",
  "funding",
  "market",
  "assumptions",
  "policies",
  "measurement",
  "not_computed",
  "limitations",
  "corrections",
  "checking",
  "data_sources",
];

/** Short leads for limitation statements, in dataset order. Used only when the count matches. */
export const LIMITATION_LEADS = [
  "Synthetic terms",
  "Market moves",
  "Leverage and cash",
  "Contract terms",
  "Optimising policy",
  "Dealer default",
  "Reverse stress",
];

/** Short leads for correction statements, in dataset order. Used only when the count matches. */
export const CORRECTION_LEADS = [
  "Grace period",
  "Repeated searches",
  "Optimising sample",
  "Exposure profiles",
  "Labels and counts",
  "Record kept",
];

/** What is assumed, and why it matters financially. Plain statements, no figures. */
export const ASSUMPTIONS: { key: string; assumed: string; matters: string }[] = [
  {
    key: "synthetic",
    assumed: "The fund, the contracts, funding lines, liquidation costs and credit terms are synthetic.",
    matters: "Results show how this fund behaves under stated terms. None is an estimate for an actual fund.",
  },
  {
    key: "regimes",
    assumed: "Funding regimes are imposed from the onset day and carry no likelihood.",
    matters: "Each failure rate is conditional on the regime. No unconditional likelihood of a missed payment follows from the regime results.",
  },
  {
    key: "independence",
    assumed: "Daily market moves are independent from one day to the next, with fat tails.",
    matters: "Volatility does not cluster inside the horizon, so runs of large moves that drain cash over several days may be understated.",
  },
  {
    key: "tails",
    assumed: "Heavy tails reach rates and equities through one shared factor.",
    matters: "Extreme days move rate and equity positions together, which shapes how margin calls and collateral values coincide. Other tail patterns are not represented.",
  },
  {
    key: "overnight",
    assumed: "The overnight rate is constant while the Treasury curve moves, and rates have no floor.",
    matters: "Funding cost does not rise with rates, so cost differences between policies leave out that channel.",
  },
  {
    key: "settlement",
    assumed: "A payment is met only from resources settled earlier in the day. Sales settle the next business day.",
    matters: "Timing matters as much as value: a fund with ample assets can still miss a same-day margin call.",
  },
  {
    key: "in-full",
    assumed: "Obligations at a deadline are paid in full and in order. Nothing is paid in part.",
    matters: "Any shortfall at a deadline is a liquidity failure, however small. The unmet amount records the size of the shortfall.",
  },
  {
    key: "information",
    assumed: "Every policy decides once each morning on what is known, without knowing the market regime.",
    matters: "No policy gains from foresight, except that the optimising policy also counts known coupons and released cash.",
  },
  {
    key: "default",
    assumed: "A defaulting dealer's close-out value is fixed after the close-out period, recovery cash arrives after the horizon, and hedges are not replaced.",
    matters: "A dealer default can leave the fund unhedged, with collateral trapped and no recovered cash inside the horizon.",
  },
];

/** The three levels of checking, matched to the dataset paragraphs by position. */
export const CHECK_LEVELS = [
  { key: "rebuild", covers: "Every published figure, from the stored per-trial records", status: "Performed" },
  { key: "sample", covers: "A sample declared in advance, simulated again", status: "Performed" },
  { key: "full", covers: "Every trial and every search, simulated again", status: "Not performed" },
];
