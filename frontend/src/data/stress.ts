import type { Figure } from "./core";

/**
 * Dataset "stress": which combinations of fund, funding regime, market regime, market law
 * and policy were modelled, and for each modelled one its failure incidence, survival
 * through the 30 business days and minimum headroom (USD millions).
 *
 * Every result is for one synthetic fund under stated assumptions. Shares are fractions
 * (0.0125 = 1.25%). A figure with status "no_failure_observed" has value 0 and its one-sided
 * 95% upper bound in `upper`; never describe it as "cannot fail". A figure with status
 * "not_computed" has no value and its plain reason in `note`.
 */

/** A selectable item: `key` is for selection logic only, `label` is the text to display. */
export type Labelled = { key: string; label: string };

/**
 * A day-indexed series: `values[d]` is the value at the close of business day d (day 0 is
 * the opening close, day 30 the horizon); `null` means no value that day (for example after
 * a failure, when nothing further settles). Unit, status and source work as on a Figure.
 */
export type Series = Omit<Figure, "value" | "lower" | "upper"> & {
  values: (number | null)[];
  /** Lower end of the interval each day, where published. */
  lower?: (number | null)[];
  /** Upper end of the interval each day, where published. */
  upper?: (number | null)[];
};

/** A policy with the one-sentence description of what it does. */
export type PolicyChoice = Labelled & { description: string };

/** Whether one policy was modelled in a combination. */
export type PolicyStatus = Labelled & {
  status: "computed" | "not_computed";
  /** How the combination was estimated: every trial, or a weighted targeted sample. */
  estimation?: Labelled;
  /** Plain reason when not computed; show it and make the policy unselectable. */
  reason?: string;
};

/** One fund, funding regime and market regime combination of the stress design. */
export type AvailabilityRow = {
  /** "fund|funding|market"; matches the first three parts of a cell key. */
  key: string;
  /** Display label of the combination. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  market: Labelled;
  /** "not_computed" when no policy was modelled in this combination. */
  status: "computed" | "not_computed";
  /** Plain reason when the whole combination is not computed. */
  reason?: string;
  /** Status of each policy under fat-tailed moves, in the order of `policies`. */
  policies?: PolicyStatus[];
  /** Status of each policy under normal-distribution moves, where any was modelled. */
  normalMoves?: PolicyStatus[];
  /** Plain reason why normal-distribution moves were not modelled here. */
  normalMovesReason?: string;
};

/** Failure incidence over the 30 days: share of trials with a missed contractual payment
 * or delivery. Not insolvency. */
export type FailureBlock = {
  /** Trials the incidence rests on (for the optimising policy, the sampled trials). */
  trials: Figure;
  /** Trials the combination stands for; present only for a targeted sample. */
  population?: Figure;
  /** Trials set aside after a calculation error; excluded from every share. */
  computational: Figure;
  /** Any contractual failure, with exact 95% interval and event count. */
  contractual: Figure;
  /** Failures leaving at least USD 1 unpaid. */
  economic: Figure;
  /** Failures leaving less than USD 1 unpaid; still contractual failures. */
  numerical: Figure;
};

/** Results of one modelled combination. */
export type StressCell = {
  /** "fund|funding|market|law|policy". */
  key: string;
  /** Display label of the combination. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  market: Labelled;
  law: Labelled;
  policy: Labelled;
  /** Every trial, or a targeted sample weighted to the full combination. */
  estimation: Labelled;
  failure: FailureBlock;
  survival: {
    /** Share of trials with no failure through day 30, with 95% interval. */
    atHorizon: Figure;
    /** Mean business days without a failure, capped at 30 (unit "days"). */
    meanDays: Figure;
  };
  /** Lowest daily free cash less overdue obligations over the 30 days, USD millions;
   * negative on a failure (minus the unmet amount). Quantiles across trials, 95% intervals. */
  headroom: {
    mean: Figure;
    median: Figure;
    /** 5% quantile: 1 trial in 20 ends lower. */
    q05: Figure;
    /** 1% quantile: 1 trial in 100 ends lower. */
    q01: Figure;
  };
};

export type StressData = {
  /** Horizon in business days (30). */
  horizonDays: Figure;
  funds: Labelled[];
  funding: Labelled[];
  markets: Labelled[];
  laws: Labelled[];
  /** Policies in display order; `AvailabilityRow.policies` follows this order. */
  policies: PolicyChoice[];
  /** Plain notes to show beside the results. */
  notes: {
    conditioning: string;
    liquidityNotSolvency: string;
    numericalScale: string;
    optimising: string;
    headroom: string;
  };
  /** Not computed: a day-by-day survival curve is not published. */
  survivalCurve: Figure;
  /** Not computed: a distribution of failure days is not published. */
  failureDays: Figure;
  /** Every fund, funding and market combination with what was modelled. */
  availability: AvailabilityRow[];
  /** Every modelled combination, including the optimising policy where sampled. */
  cells: StressCell[];
};
