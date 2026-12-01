import type { Figure } from "./core";
import type { Labelled, Series } from "./stress";

/**
 * Dataset "stress-scenarios": the catalogue of deterministic market scenarios (each move
 * applied from day 5 and then held), how many of them each policy fails, and a few
 * scenarios shown day by day. Outcomes are exact for the stated scenario; no probability is
 * attached.
 */

/** One deterministic market scenario. */
export type Scenario = Labelled & {
  /** One plain sentence describing the move and its timing. */
  description: string;
  /** Other catalogue names that produce exactly the same move. */
  sameMoveAs: string[];
  direction: Labelled;
  /** True for the largest one-day moves of a historical window. */
  historical: boolean;
  /** Total change in the equity index, as a fraction (-0.12 = a 12% fall). */
  equityMove: Figure;
  /** Total change in the five-year Treasury zero rate, as a decimal (0.005 = 50 bp). */
  fiveYearRateMove: Figure;
  /** How unusual the move is against the full-sample covariance; larger is more extreme. */
  severity: Figure;
  /** Business days over which the move is spread. */
  rampDays: Figure;
  /** Business day the move starts. */
  onsetDay: Figure;
};

/** Number of catalogue scenarios that fail, per policy. */
export type FailingCount = {
  /** "fund|fundingPoint|standby". */
  key: string;
  /** Display label: fund, funding point, standby facility. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  standby: Labelled;
  /** In the order of `policies`; `events` failing of `trials` scenarios ("23 of 42"). */
  byPolicy: Figure[];
};

/** Outcome of one scenario under one policy. */
export type ScenarioOutcome = {
  /** True when a contractual payment or delivery was missed. */
  failed: boolean;
  /** Lowest headroom over the 30 days, USD millions; minus the unmet amount on a failure. */
  minHeadroom: Figure;
  /** Business day of the missed deadline (only when failed). */
  failureDay?: Figure;
  /** The obligation missed (only when failed). */
  obligation?: Labelled;
  /** The party owed (only when failed). */
  party?: Labelled;
  /** True when less than USD 1 was left unpaid (only when failed). */
  numericalScale?: boolean;
};

/** One policy's day-by-day liquidity in a replayed scenario. */
export type ReplayedPolicy = Labelled & {
  /** Free cash at each close, USD millions; null after a failure. */
  freeCash: Series;
  /** Free cash less overdue obligations; minus the unmet amount on the failure day. */
  headroom: Series;
  /** Net asset value at each close, USD millions; null after a failure. */
  nav: Series;
  outcome: ScenarioOutcome;
};

/** A catalogue scenario replayed under every policy, to show a path through the 30 days. */
export type Replay = {
  key: string;
  /** Display label: scenario, fund, funding point, standby facility. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  standby: Labelled;
  scenario: Labelled;
  market: {
    /** Change in the equity index since the opening close, as a fraction. */
    equityChange: Series;
    /** Five-year Treasury zero rate, as a decimal. */
    fiveYearRate: Series;
  };
  /** In the order of `policies`. */
  policies: ReplayedPolicy[];
};

export type StressScenariosData = {
  notes: { catalogue: string; severity: string; optimising: string; headroom: string };
  funds: Labelled[];
  /** Funding points of the catalogue, including overnight funding withdrawn. */
  funding: Labelled[];
  /** Standby facility limits; the first is the reference. */
  standby: Labelled[];
  policies: Labelled[];
  scenarios: Scenario[];
  failingCounts: FailingCount[];
  replays: Replay[];
};
