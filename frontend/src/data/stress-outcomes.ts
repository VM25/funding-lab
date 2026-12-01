import type { Figure } from "./core";
import type { Labelled } from "./stress";

/**
 * Dataset "stress-outcomes": what happens at and after failure in each modelled
 * combination. Join to "stress" cells by `key`. Amounts in USD millions; shares are
 * fractions.
 */

/** Outcomes of one modelled combination. */
export type OutcomeCell = {
  /** Same key as the matching `StressCell`. */
  key: string;
  /** Display label of the combination. */
  label: string;
  /** "not_computed" for the optimising policy, whose sample supports only comparisons. */
  status: "computed" | "not_computed";
  /** Plain reason when not computed. */
  reason?: string;
  shortfall?: {
    /** Mean unmet amount at failure as a share of opening NAV (USD 100m), over failing trials. */
    meanShare: Figure;
    /** Median of the same. */
    medianShare: Figure;
    /** The most frequent failing obligation and the party owed; null with no failure. */
    leadingCause: { obligation: Labelled; party: Labelled; share: Figure } | null;
  };
  nav?: {
    /** Share of trials with NAV at or below zero at some close (insolvency, not a liquidity failure). */
    insolvency: Figure;
    /** Median largest fall of NAV below its running peak, as a share of opening NAV. */
    drawdownMedian: Figure;
    /** 99% quantile of the same. */
    drawdown99: Figure;
    /** Mean NAV on day 30 of trials without a failure, USD millions. */
    horizonNavSurvivors: Figure;
  };
  terminalLiquidity?: {
    /** Mean free cash on day 30 of trials without a failure, USD millions. */
    gross: Figure;
    /** The same, less uncommitted borrowing and standby draws newly taken on day 30. */
    net: Figure;
    /** Share of surviving trials that took new financing on day 30. */
    withNewFinancing: Figure;
  };
  solvencyAtFailure?: {
    /** Share of failing trials with positive NAV at the missed deadline. */
    positiveNavShare: Figure;
    /** Median NAV at failure over opening NAV (unit "ratio"; 1.0 = unchanged). */
    navRatioMedian: Figure;
  };
};

export type StressOutcomesData = {
  notes: { shortfall: string; solvency: string; terminal: string };
  cells: OutcomeCell[];
};
