import type { Figure } from "./core";
import type { Choice, DealerPosition, Deadline, Horizon, RepoTranche } from "./institution";

/**
 * Funding contract terms, funding regimes, the reference fund's day-by-day ledger on a flat
 * market, and the published drivers of failure (Funding view).
 * Amounts are USD millions; shares, rates and haircuts are fractions; a `pp` figure is a
 * difference of two shares, also a fraction (0.008 = 0.8 percentage points).
 * Every `key` is for selection logic only; show `label`.
 */

/** One entry of an obligation group on the ledger. */
export type LedgerObligation = {
  /** Business day on which it is due. */
  day: number;
  /** Amount due (USD m): cash for a cash obligation, value after haircut for a securities delivery. */
  amount: Figure;
  /** Absent when paid in full at its deadline. Otherwise: "failed" (the liquidity failure), "unpaid" (due after the failure at the same deadline), "discharged" (met earlier by delivering securities, no cash moved), "overdue" or "void". */
  status?: Choice;
};

/** Ledger of one flat-market case, up to the failure day or day 30. */
export type Ledger = {
  /** One row per business day. */
  days: {
    day: number;
    /** Free cash after the day's settlements: the cash resource left (USD m). */
    free_cash: Figure;
    /** Resources less obligations when it differs from free cash: minus the unmet amount on the failure day. Null means headroom equals free cash. */
    headroom: Figure | null;
  }[];
  /** Obligations due, grouped by kind and party owed, in settlement order; deadline and form of a kind are in `obligation_kinds`. */
  obligations: { kind: Choice; counterparty: Choice; entries: LedgerObligation[] }[];
  /** Sales, sales of pledged Treasuries, uncommitted borrowing and standby draws, grouped by kind and asset (asset null for borrowing). Amount in USD m where stated, null for a sale (stated in quantity only). */
  decisions: { kind: Choice; asset: Choice | null; entries: { day: number; amount: Figure | null }[] }[];
};

/** Published flat-market outcome of one case. */
export type FlatOutcome = {
  /** True when a contractual payment or delivery was missed. */
  failed: boolean;
  status: Choice;
  /** Smallest daily headroom (USD m); negative on failure (minus the unmet amount). */
  min_headroom: Figure;
  /** Present on failure: business day of the missed deadline. */
  failure_day?: Figure;
  /** Present on failure: the obligation missed, its deadline and the party owed. */
  obligation?: Choice;
  deadline?: Deadline;
  counterparty?: Choice;
  /** Present on failure: amount not covered by free cash or free eligible securities (USD m). */
  unmet_amount?: Figure;
  /** Present on failure: NAV when the payment was missed (USD m); positive NAV means a liquidity failure while solvent. */
  nav_at_failure?: Figure;
  /** Present without failure: free cash at the day 30 close, gross and net of financing newly taken on day 30 (USD m). */
  terminal_free_cash?: Figure;
  terminal_free_cash_net?: Figure;
};

/** The reference fund on a market that does not move, under one funding regime and policy. */
export type Timeline = {
  configuration: Choice;
  funding: Choice;
  policy: Choice;
  /** Published record this ledger replays (kept in markup, not shown). */
  record: { file: string; field: string };
  outcome: FlatOutcome;
  /** True when the ledger was replayed from the published case and its outcome matched exactly. */
  replayed: boolean;
  /** Plain statement about the ledger's origin. */
  note: string;
  /** Null when the replay could not be confirmed; then show the outcome only. */
  ledger: Ledger | null;
  /** On failure: amount due, free cash, value of free securities and NAV at the missed deadline (USD m); null without failure. */
  resources_at_failure: { amount_due: Figure; free_cash: Figure; free_inventory_value: Figure; nav: Figure } | null;
  /** Present for the optimising policy. */
  disclosure?: string;
};

/** How a funding regime changes the lender's and dealers' behaviour from day 5. */
export type Regime = Choice & {
  /** Plain description of what the lender does. */
  description: string;
  /** Share of overnight repo the lender rolls on day 5 (all of it on later days). */
  overnight_rollover: Figure;
  /** Repo haircut from day 6 (share). */
  repo_haircut: Figure;
  /** Share of the uncommitted borrowing line available. */
  uncommitted_availability: Figure;
  /** Whether term repo is renewed at maturity. */
  term_renewal: boolean;
  /** Multiple applied to the independent amounts (ratio). */
  independent_amount_multiplier: Figure;
  /** Sale cost schedule in force: "Normal", "Tightened" or "Severe" (see `sales.costs`). */
  sale_costs: string;
};

/** A contract term changed alone from the reference terms, against the reference on the same trials. */
export type ContractTermContrast = Choice & {
  configuration: Choice;
  funding: Choice;
  market: Choice;
  policy: Choice;
  /** True when measured on every one of 8,000 paired trials; false for a targeted sample (see `change.note`). */
  every_trial: boolean;
  /** Failure incidence with the reference terms (share). */
  reference_incidence: Figure;
  /** Failure incidence with the variant (share; trials = pairs). */
  variant_incidence: Figure;
  /** Economically significant failure incidence with the variant; null when equal to `variant_incidence`. */
  variant_economic_incidence: Figure | null;
  /** Variant minus reference (pp, fraction) with 95% interval; trials = pairs. */
  change: Figure;
  /** Holm-adjusted exact p-value (share); value null with a note when it underflows to zero. */
  p_value_adjusted: Figure;
  /** Paired trials behind the change, as a figure of its own (record field `n_pairs`, or `sampled_pairs` on a targeted sample). */
  pairs: Figure;
};

export type FundingData = {
  horizon: Horizon;
  /** Repo contract of the reference fund. */
  repo: {
    tranches: RepoTranche[];
    eligible_collateral: string;
    /** Haircut on the pool under the reference terms (share). */
    haircut: Figure;
    interest: string;
    /** Clock time the lender announces the day's overnight rollover. */
    rollover_notice_time: string;
    /** Business days of notice the lender gives before not renewing a term tranche. */
    renewal_notice: Figure;
    /** Term of a renewed tranche, business days. */
    renewal_term: Figure;
    renewal_spread: Figure;
    /** Clock time and marks of the daily coverage test of the pool. */
    coverage_test_time: string;
    coverage_marks: string;
    coverage_requirement: string;
    /** Deficit below which no margin call is made (USD m). */
    call_threshold: Figure;
    /** Deadlines for securities deliveries and secured funding payments, and for cash. */
    securities_deadline: string;
    cash_deadline: string;
    maturity_deadline: string;
    /** Business days for the sale of a pledged Treasury to settle. */
    unwind_settlement: Figure;
    haircut_change_notice_time: string;
    /** Business days between notice of a haircut change and its effect. */
    haircut_change_lag: Figure;
  };
  standby: {
    /** Committed facility limit (USD m). */
    limit: Figure;
    commitment_end: string;
    treasury_haircut: Figure;
    equity_haircut: Figure;
    /** Largest share of a draw that equities may secure. */
    equity_max_share: Figure;
    /** NAV floor as a share of opening NAV below which the commitment ends. */
    nav_floor: Figure;
    /** Fee on the commitment and spread on drawn amounts (rates per year). */
    commitment_fee: Figure;
    drawn_spread: Figure;
    /** Term of each draw, business days. */
    tenor: Figure;
    request_time: string;
    settlement_time: string;
    /** When the commitment ends permanently. */
    ends_when: string;
  };
  uncommitted: {
    /** Line above opening repo principal before availability scaling (USD m). */
    headroom: Figure;
    spread: Figure;
    tenor: Figure;
    availability_notice_time: string;
    request_time: string;
    settlement_time: string;
    collateral: string;
  };
  sales: {
    decision_time: string;
    /** Sales execute at the close and settle this many business days later. */
    execution_time: string;
    settlement_lag: Figure;
    cash_arrival_time: string;
    /** Cost of a sale as a share of proceeds by schedule; equity daily limit as a share of the opening position, null when unlimited. */
    costs: (Choice & { treasury_cost: Figure; equity_cost: Figure; equity_daily_limit: Figure | null })[];
  };
  /** Margin terms and trades with each dealer (reference fund). */
  margin: DealerPosition[];
  regimes: Regime[];
  /** Settlement steps of the day with their clock times. */
  deadlines: Deadline[];
  /** Every kind of obligation in settlement order, with its deadline and whether it is met in cash or securities. */
  obligation_kinds: (Choice & { deadline: Deadline; form: Choice })[];
  /** Labels of ledger statuses. */
  statuses: Choice[];
  policies: (Choice & { description: string })[];
  /** Reference fund on a flat market: 3 funding regimes by 5 policies. */
  timelines: Timeline[];
  /** Cases whose replay did not match the published outcome (empty when every ledger is shown). */
  replay_mismatches: { funding: Choice; policy: Choice; record: { file: string; field: string }; reason: string }[];
  /** Obligation most often missed, where any trial failed: share of failures (events = failures of that obligation, trials = all failures). */
  binding_obligations: {
    configuration: Choice;
    funding: Choice;
    market: Choice;
    policy: Choice;
    leading: { obligation: Choice; counterparty: Choice; deadline: Deadline };
    share: Figure;
  }[];
  contract_terms: ContractTermContrast[];
  /** Funding points (of 192, or 96 for the standby limit of 10) at which each policy fails on a flat market under each contract variant; trials = points. */
  flat_by_variant: (Choice & { policy: Choice; points: Figure; failing: Figure; failing_economic: Figure })[];
  failure_definition: string;
  numerical_scale: string;
  optimising_disclosure: string;
};
