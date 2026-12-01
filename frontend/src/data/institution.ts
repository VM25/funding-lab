import type { Figure } from "./core";

/**
 * Opening profile and resilience of each fund configuration (Overview view).
 * Amounts are USD millions at the opening close of 31 December 2025; shares are fractions.
 * Every `key` is an internal identifier for selection logic only; show `label`.
 * Opening figures cite the configuration file with a field prefixed "opening:" (arithmetic on
 * the configuration); results cite the published record and field.
 */

/** An internal key with its display label. */
export type Choice = { key: string; label: string };

/** When an obligation is due: the settlement step of the day and its clock time (New York). */
export type Deadline = Choice & { time: string };

/** The modelled horizon, shared by every view. */
export type Horizon = {
  /** Business days modelled (30). */
  days: Figure;
  /** Opening close, ISO date. */
  as_of: string;
  /** Day 1, ISO date. */
  first_day: string;
  /** Day 30, ISO date. */
  last_day: string;
  /** Business day on which funding stress starts in every stressed funding regime (day 5). */
  stress_start_day: Figure;
  /** Currency and scale of every amount: "USD millions". */
  currency: string;
};

/** Trades with one dealer and the margin agreement that covers them. */
export type DealerPosition = {
  dealer: Choice;
  /** Each trade: notional (USD m) and contractual maturity or settlement date (ISO). */
  trades: (Choice & { notional: Figure; maturity_date: string })[];
  variation_margin: {
    /** Exposure the dealer tolerates before calling margin (USD m; 0 = every move is called). */
    threshold: Figure;
    /** Smallest transfer made (USD m). */
    minimum_transfer: Figure;
    /** Transfers are rounded to this amount (USD m). */
    rounding: Figure;
    /** Business days between valuation and the call (1). */
    call_lag: Figure;
    /** Clock time of the call, "HH:MM". */
    call_time: string;
    /** Clock time by which called margin is paid, "HH:MM". */
    settlement_time: string;
    /** Collateral accepted for variation margin. */
    collateral: string;
  };
  independent_amount: {
    /** Initial collateral required per unit of equity forward notional (share). */
    equity_forward_rate: Figure;
    /** Required per unit of swap notional for swaps of 2 to 5 years (share). */
    swap_rate_2y_to_5y: Figure;
    /** Required per unit of swap notional for swaps over 5 years (share). */
    swap_rate_above_5y: Figure;
    /** Shortfall below which no call is made (USD m). */
    call_threshold: Figure;
    /** Clock time of the daily test, "HH:MM". */
    test_time: string;
    /** Where the posted securities are held. */
    custody: string;
    /** Independent amount required at opening (USD m). */
    required: Figure;
    /** Market value of Treasuries posted at opening (USD m). */
    posted: Figure;
  };
};

/** Market value of one asset line at the opening close, in total and by location. */
export type InventoryRow = {
  asset: Choice;
  /** Total market value held (USD m). */
  holding: Figure;
  /** Market value by location: unencumbered, repo pool, standby pool, each dealer's custodian. */
  locations: (Choice & { value: Figure })[];
};

/** Collateral pledged at opening. */
export type Encumbrance = {
  /** Market value of Treasuries pledged to the repo lender (USD m). */
  repo_pool: Figure;
  /** Coverage the repo lender requires: principal plus accrued interest (USD m). */
  repo_coverage_required: Figure;
  /** Coverage provided: pool value after the haircut (USD m). */
  repo_coverage_provided: Figure;
  /** Market value of Treasuries pledged nowhere (USD m). */
  unencumbered_treasuries: Figure;
  /** Independent amount by dealer: required, posted in securities and cash, and value after the dealer's valuation percentage (USD m). */
  independent_amounts: {
    dealer: Choice;
    required: Figure;
    posted_securities: Figure;
    posted_cash: Figure;
    valued: Figure;
  }[];
};

/** One repo tranche of the funding contract. */
export type RepoTranche = Choice & {
  /** Principal outstanding at opening (USD m). */
  principal: Figure;
  /** Whether the lender is committed to maturity or decides each morning. */
  commitment: Choice;
  /** Business day of maturity; null for the overnight tranche. */
  maturity_day: Figure | null;
  /** Maturity date (ISO); null for the overnight tranche. */
  maturity_date: string | null;
  /** Spread over overnight SOFR (rate, fraction per year). */
  spread: Figure;
};

/** Solvency of the trials that failed in one combination and policy. */
export type Solvency = {
  /** Share of failing trials with positive NAV when the payment was missed; events = such trials, trials = failing trials. */
  positive_nav_share: Figure;
  /** Median of NAV at failure divided by opening NAV (ratio), with its interval where stated. */
  nav_ratio_median: Figure;
};

/** One policy's results in one funding and market combination. */
export type PolicyResult = {
  policy: Choice;
  /**
   * Share of trials with a liquidity failure within 30 days, with 95% interval, events (failures)
   * and trials. Status "no_failure_observed": value 0, `upper` is the one-sided 95% bound.
   * Status "not_computed" for the optimising policy outside its four assessed combinations (note
   * says why). For the optimising policy the value is weighted from a targeted sample: events and
   * trials are those of the sample (note says so).
   */
  incidence: Figure;
  /** Solvency at failure; null when no trial failed or the policy was assessed on a sample only. */
  solvency: Solvency | null;
};

/** A funding regime and market regime combination of one configuration. */
export type ResilienceRow = {
  funding: Choice;
  market: Choice;
  /** False when this combination was not run: show "Not computed" with `reason`, not as selectable results. */
  computed: boolean;
  /** Present when not computed: a "not_computed" figure whose note is the plain reason. */
  reason?: Figure;
  /** Results of the five policies (empty when not computed). */
  policies: PolicyResult[];
};

export type ConfigurationProfile = Choice & {
  balance_sheet: {
    /** Balance-sheet lines at market value: cash, Treasuries, equity, derivatives, total assets, repo, accrued interest, borrowing, total liabilities, NAV (USD m). */
    rows: (Choice & { value: Figure })[];
    /** Total assets divided by NAV (ratio). */
    leverage: Figure;
  };
  liquidity: {
    /** Unencumbered cash (USD m). */
    free_cash: Figure;
    /** Treasuries pledged nowhere, market value (USD m). */
    unencumbered_treasuries: Figure;
    /** Equity held free, market value (USD m). */
    free_equity: Figure;
    /** Sum of free cash and unencumbered Treasuries (USD m). */
    cash_and_unencumbered_treasuries: Figure;
    /** Uncommitted borrowing available above opening repo principal before stress (USD m). */
    uncommitted_line: Figure;
    /** Committed standby facility limit (USD m). */
    standby_limit: Figure;
  };
  inventory: InventoryRow[];
  encumbrance: Encumbrance;
  repo: RepoTranche[];
  /** Positions and margin terms with Dealer A and Dealer B. */
  derivatives: DealerPosition[];
  /** Rate sensitivity of the swaps divided by that of the Treasuries, first order (ratio). */
  hedge_ratio: Figure;
  /** Every funding and market combination of this configuration, computed or not. */
  resilience: ResilienceRow[];
};

export type InstitutionData = {
  horizon: Horizon;
  /** The six configurations, reference fund first. */
  configurations: ConfigurationProfile[];
  funding_regimes: Choice[];
  markets: Choice[];
  /** Distribution of daily market moves behind every result here (fat-tailed). */
  law: Choice;
  /** The five policies with a one-sentence description. */
  policies: (Choice & { description: string })[];
  dealers: Choice[];
  /** Solvency at failure over every published condition with failures. */
  solvency: {
    /** Conditions in which any trial failed (count). */
    cells_with_failures: Figure;
    /** Of those, conditions in which every failing trial had positive NAV (count). */
    cells_all_failures_solvent: Figure;
    /** Lowest and highest median ratio of NAV at failure to opening NAV across them. */
    nav_ratio_median_lowest: Figure;
    nav_ratio_median_highest: Figure;
    /** Plain statement of the finding. */
    statement: string;
  };
  /** Every result is conditional on the stated fund, regimes and policy. */
  conditioning: string;
  /** Liquidity failure as distinct from insolvency. */
  failure_definition: string;
  /** How failures below about one dollar are counted. */
  numerical_scale: string;
  /** Disclosure to show beside any optimising-policy result. */
  optimising_disclosure: string;
};
