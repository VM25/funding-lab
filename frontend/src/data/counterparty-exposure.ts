import type { Figure } from "./core";
import type { Labelled, Series } from "./stress";

/**
 * Dataset "counterparty-exposure": what the fund would lose if a dealer defaulted, day by
 * day over the 30 business days, measured while both parties perform. USD millions.
 */

/** Potential future exposure at one confidence level, with a 95% interval each day. */
export type PfeSeries = Series & {
  /** Days on which the interval is wider than targeted. */
  daysTargetNotMet: Figure;
};

/** One exposure profile of a dealer (or both together) for one measure. */
export type ExposureProfile = {
  /** "dealer|measure|closeOutDays". */
  key: string;
  /** Display label: dealer, measure, close-out period. */
  label: string;
  dealer: Labelled;
  measure: Labelled;
  /** Close-out period of a close-out measure; null for current exposure. */
  closeOutDays: Figure | null;
  trials: Figure;
  /** Expected positive exposure: time-weighted average of expected exposure over the 30 days. */
  expectedPositive: Figure;
  /** Effective expected positive exposure: the same average of the running maximum. */
  effectiveExpectedPositive: Figure;
  /** Expected exposure each day. */
  expected: Series;
  /** Standard error of expected exposure each day. */
  expectedStandardError: Series;
  /** Share of trials with positive exposure each day. */
  positiveShare: Series;
  /** Potential future exposure at 95% (`q95`) and 99% (`q99`). */
  pfe: { q95: PfeSeries; q99: PfeSeries };
};

export type CounterpartyExposureData = {
  notes: { exposure: string; split: string; engine: string };
  dealers: Labelled[];
  measures: Labelled[];
  trials: Figure;
  horizonDays: Figure;
  market: Labelled;
  law: Labelled;
  profiles: ExposureProfile[];
};
