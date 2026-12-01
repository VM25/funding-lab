import type { Figure } from "./core";
import type { Choice, Encumbrance, Horizon } from "./institution";

/**
 * Collateral eligibility, haircuts, lending value, pledges and the policy comparison
 * (Collateral view). Inventory by location is in the institution dataset
 * (`configurations[].inventory`) and failure incidence by policy in
 * `configurations[].resilience`; load both datasets.
 * Amounts are USD millions; shares and haircuts are fractions; a `pp` figure is a difference
 * of two shares, also a fraction. Every `key` is for selection logic only; show `label`.
 */

/** Both arms of a paired comparison and their difference (other minus base), with 95% interval on the difference. */
export type Arms = {
  base: Figure;
  other: Figure;
  difference: Figure;
  /** Paired trials both arms are taken over, as a figure of its own (record field `n_pairs`); present on terminal free cash and cost arms only. */
  trials?: Figure;
};

export type CollateralData = {
  horizon: Horizon;
  /** Which agreement accepts each asset, and at what haircut or valuation. */
  eligibility: {
    asset: Choice;
    /** ISO maturity; null for equities. */
    maturity_date: string | null;
    /** Accepted in the repo pool. */
    repo: boolean;
    /** Accepted for uncommitted borrowing. */
    uncommitted: boolean;
    /** Standby facility haircut (share). */
    standby_haircut: Figure;
    /** Share of market value the dealers count toward the independent amount; null when not eligible. */
    independent_amount_valuation: Figure | null;
    /** Variation margin is cash only, so false for every asset. */
    variation_margin: boolean;
  }[];
  configurations: (Choice & {
    /** Pledges at opening. */
    encumbrance: Encumbrance;
    /** Lending value of each asset's unencumbered holding at opening: market value times one less the haircut, before facility limits. */
    capacity: {
      asset: Choice;
      /** Unencumbered market value (USD m). */
      free: Figure;
      /** Repo and uncommitted borrowing value under each funding regime's haircut; value null for equities (not eligible). */
      repo_lending_value: (Choice & { value: Figure | null })[];
      /** Standby facility lending value (USD m). */
      standby_lending_value: Figure;
    }[];
    /** Undrawn borrowing limits: uncommitted line and standby limit (USD m), and the largest share of a standby draw equities may secure. */
    uncommitted_line: Figure;
    standby_limit: Figure;
    equity_max_share: Figure;
  })[];
  /** Each policy: what it does, and what it does with collateral and sales. */
  policies: (Choice & { description: string; collateral: string })[];
  /** Rules every policy follows. */
  common_rules: string;
  /** Rule policies in every computed combination. */
  terminal: {
    configuration: Choice;
    funding: Choice;
    market: Choice;
    policy: Choice;
    /** Mean free cash at the day 30 close over trials that survive, with interval; trials = survivors. Status "not_applicable" when none survive. */
    terminal_free_cash: Figure;
    /** The same net of uncommitted borrowing and standby draws newly accepted on day 30. */
    terminal_free_cash_net: Figure;
    /** Mean funding, fee and sale cost over the 30 days (USD m). */
    total_cost: Figure;
    /** Trials the gross mean is taken over (record field `n_paths`); "not_applicable" when none survive. */
    terminal_free_cash_trials: Figure;
    /** Trials the net mean is taken over (record field `n_paths`); "not_applicable" when none survive. */
    terminal_free_cash_net_trials: Figure;
  }[];
  /** Two rule policies on the same trials (every trial): other minus base. */
  differences: {
    configuration: Choice;
    funding: Choice;
    market: Choice;
    base_policy: Choice;
    other_policy: Choice;
    sampled: false;
    /** Difference in failure incidence (pp, fraction) with 95% interval; trials = pairs. */
    failure: Figure;
    /** Holm-adjusted exact p-value (share); value null with a note when it underflows to zero. */
    p_value_adjusted: Figure;
    /** Difference in mean terminal free cash net of day 30 financing (USD m). */
    terminal_free_cash_net: Figure;
    /** Difference in mean funding, fee and sale cost (USD m). */
    total_cost: Figure;
  }[];
  /** The optimising policy (other) against each rule policy (base) on a targeted sample of paired trials with sampling weights. Show `disclosure` beside it. */
  optimising: {
    configuration: Choice;
    funding: Choice;
    market: Choice;
    base_policy: Choice;
    other_policy: Choice;
    /** base: rule policy's incidence on every trial; other: optimising incidence weighted from the sample; difference: design-weighted change (pp) with interval. */
    failure: Arms;
    p_value_adjusted: Figure;
    /** Terminal free cash on sampled pairs where both survive, gross and net of day 30 financing; gross figures flatter the optimising policy. */
    terminal_free_cash: Arms;
    terminal_free_cash_net: Arms;
    total_cost: Arms;
    disclosure: string;
  }[];
  /** Funding points (of 192) at which each policy fails on a flat market, by configuration; exact, trials = points. */
  flat_outcomes: {
    configuration: Choice;
    policy: Choice;
    points: Figure;
    failing: Figure;
    failing_economic: Figure;
    failing_numerical: Figure;
    disclosure?: string;
  }[];
  funding_regimes: Choice[];
  markets: Choice[];
  conditioning: string;
  optimising_disclosure: string;
};
