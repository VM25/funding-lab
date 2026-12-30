/*
  Words owned by this view: topic names, short leads and the assumptions tables. No results
  here: every number on the page comes from a published Figure.
*/

export type TopicId =
  | "failure"
  | "policies"
  | "fund"
  | "day"
  | "funding"
  | "market"
  | "assumptions"
  | "uncertainty"
  | "not-computed"
  | "limitations"
  | "corrections"
  | "checking"
  | "sources";

/** Topics in reading order, grouped by the question they answer. */
export const TOPIC_GROUPS: { name: string; topics: { id: TopicId; label: string; block?: string }[] }[] = [
  {
    name: "Terms",
    topics: [
      { id: "failure", label: "Failure and insolvency", block: "failure" },
      { id: "policies", label: "Decision policies", block: "policies" },
    ],
  },
  {
    name: "Stated terms",
    topics: [
      { id: "fund", label: "Synthetic fund", block: "synthetic_fund" },
      { id: "day", label: "Business day", block: "day" },
      { id: "funding", label: "Funding and margin", block: "funding" },
      { id: "market", label: "Market and default", block: "market" },
      { id: "assumptions", label: "Assumptions and effects" },
    ],
  },
  {
    name: "Reliability",
    topics: [
      { id: "uncertainty", label: "Intervals and bounds", block: "measurement" },
      { id: "not-computed", label: "Not computed", block: "not_computed" },
      { id: "limitations", label: "Limitations", block: "limitations" },
      { id: "corrections", label: "Corrections", block: "corrections" },
    ],
  },
  {
    name: "Checking",
    topics: [
      { id: "checking", label: "How to check", block: "checking" },
      { id: "sources", label: "Sources and notices", block: "data_sources" },
    ],
  },
];

export const TOPICS = TOPIC_GROUPS.flatMap((g) => g.topics);

/** Addresses used by the earlier page, so shared links still open the right topic. */
export const TOPIC_ALIAS: Record<string, TopicId> = {
  synthetic_fund: "fund",
  measurement: "uncertainty",
  not_computed: "not-computed",
  data_sources: "sources",
};

/** Short leads for the limitation statements, in published order; used only when the count matches. */
export const LIMITATION_LEADS = [
  "Synthetic terms",
  "Market moves",
  "Leverage and cash",
  "Contract terms",
  "Optimising policy",
  "Dealer default",
  "Reverse stress",
];

/** Where each limitation applies, by position: the view whose results it qualifies. */
export const LIMITATION_VIEW: (string | null)[] = [null, "/stress", "/stress", "/funding", "/stress", "/counterparty", "/reverse-stress"];

/** Short leads for the correction statements, in published order; used only when the count matches. */
export const CORRECTION_LEADS = ["Grace period", "Repeated searches", "Optimising sample", "Exposure profiles", "Labels and counts", "Record kept"];

/** Leads for the market statements, in published order; used only when the count matches. */
export const MARKET_LEADS = ["Daily moves", "Market regimes", "Comparison case", "Dealer default", "Recovery"];

/** Names of the moments of the day that are not deadlines, in time order; used only when the count matches. */
export const DAY_MOMENT_LABELS = ["Notifications", "Decision", "Close"];

/** Short labels for the funding figures, by placeholder name. */
export const FUNDING_FIGURE_LABEL: Record<string, string> = {
  haircut: "Repo haircut on the Treasury pool",
  uncommitted: "Uncommitted borrowing, at most",
  standby: "Committed standby facility",
  floor: "Standby ends below this share of opening net asset value",
  mta: "Minimum margin transfer",
  points: "Funding points in the stress lattice",
};

/** Short labels for the market figures, by placeholder name. */
export const MARKET_FIGURE_LABEL: Record<string, string> = {
  changes: "Daily changes behind the market moves",
  overnight: "Overnight rate, held constant",
  period: "Close-out period after a default",
  rate: "Recovery on an amount owed by a defaulted dealer",
};

/** What is assumed, and why it matters financially. Plain statements, no figures. */
export const ASSUMPTION_GROUPS: { name: string; rows: { key: string; assumed: string; matters: string }[] }[] = [
  {
    name: "The fund and the lenders",
    rows: [
      {
        key: "synthetic",
        assumed: "The fund, the contracts, funding lines, liquidation costs and credit terms are synthetic.",
        matters: "Results show how this fund behaves under stated terms. None is an estimate for an actual fund.",
      },
      {
        key: "regimes",
        assumed: "Funding regimes are imposed from the onset day and carry no likelihood.",
        matters: "Each failure rate is conditional on the regime. No unconditional likelihood of a missed payment follows.",
      },
      {
        key: "default",
        assumed: "A defaulting dealer's close-out value is fixed after the close-out period, recovery cash arrives after the horizon, and hedges are not replaced.",
        matters: "A dealer default can leave the fund unhedged, with collateral trapped and no recovered cash inside the horizon.",
      },
    ],
  },
  {
    name: "Market moves",
    rows: [
      {
        key: "independence",
        assumed: "Daily market moves are independent from one day to the next, with fat tails.",
        matters: "Volatility does not cluster inside the horizon, so runs of large moves that drain cash over several days may be understated.",
      },
      {
        key: "tails",
        assumed: "Heavy tails reach rates and equities through one shared factor.",
        matters: "Extreme days move rate and equity positions together, which shapes how margin calls and collateral values coincide.",
      },
      {
        key: "overnight",
        assumed: "The overnight rate is constant while the Treasury curve moves, and rates have no floor.",
        matters: "Funding cost does not rise with rates, so cost differences between policies leave out that channel.",
      },
    ],
  },
  {
    name: "Payments and decisions",
    rows: [
      {
        key: "settlement",
        assumed: "A payment is met only from resources settled earlier in the day. Sales settle the next business day.",
        matters: "Timing matters as much as value: a fund with ample assets can still miss a same-day margin call.",
      },
      {
        key: "in-full",
        assumed: "Obligations at a deadline are paid in full and in order. Nothing is paid in part.",
        matters: "Any shortfall at a deadline is a liquidity failure, however small. The unmet amount records the size.",
      },
      {
        key: "information",
        assumed: "Every policy decides once each morning on what is known, without knowing the market regime.",
        matters: "No policy gains from foresight, except that the optimising policy also counts known coupons and released cash.",
      },
    ],
  },
];

/** The three levels of checking, matched to the published paragraphs by position. */
export const CHECK_LEVELS = [
  { key: "rebuild", name: "Rebuild from the published records", covers: "Every published figure, from the trials kept in full detail", performed: true },
  { key: "sample", name: "Sample-based check", covers: "A sample declared in advance, simulated again", performed: true },
  { key: "full", name: "Complete recomputation", covers: "Every trial and every search, simulated again", performed: false },
];

/**
 * Published sentences said in plain words where the published one names a step of the work,
 * keyed by the exact published text. The {name} placeholders stay, so every number still comes
 * from its published Figure; a published sentence that changes no longer matches and shows as
 * published.
 */
const PLAIN_SENTENCE: Record<string, string> = {
  "Rebuild from the published records: every published result is rebuilt from the stored per-trial records alone and compared exactly, figure for figure. Nothing is simulated again; this checks how each figure is derived.":
    "Rebuild from the published records: every published result is worked out again using only the trials kept in full detail, and compared exactly, figure for figure. Nothing is simulated again; this checks how each figure is derived.",
  "The published set holds {files} files and the principal computation covered {runs} simulated 30-day outcomes.":
    "The results are published in {files} files, and the main results rest on {runs} modelled 30-day outcomes.",
};

export function plainSentence(text: string): string {
  return PLAIN_SENTENCE[text] ?? text;
}
