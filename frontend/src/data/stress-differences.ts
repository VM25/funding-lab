import type { Figure } from "./core";
import type { Labelled } from "./stress";

/**
 * Dataset "stress-differences": policies compared on the same trials, and fat-tailed
 * against normal-distribution market moves. A difference is "other less base"; unit "pp" is
 * still a fraction (0.008 = 0.8 percentage points). Intervals are 95% and not jointly valid
 * across comparisons shown together: an interval that contains zero means the two are not
 * distinguishable and must be shown as such.
 */

/** One paired policy comparison. */
export type PolicyDifference = {
  /** "fund|funding|market|law|basePolicy|otherPolicy". */
  key: string;
  /** Display label: the combination, then the other policy against the base policy. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  market: Labelled;
  law: Labelled;
  basePolicy: Labelled;
  otherPolicy: Labelled;
  /** Every trial, or a weighted targeted sample (optimising policy). */
  estimation: Labelled;
  /** Change in contractual failure incidence, other less base, with 95% interval. */
  failure: Figure;
  /** Change in economically significant failure incidence. */
  economicFailure: Figure;
  /** Change in mean minimum headroom, USD millions; positive means more headroom. */
  headroomMean: Figure;
  /** Probability-of-chance measure after adjustment for the number of comparisons; null
   * value with a note when it is effectively zero. */
  adjustedP: Figure;
  /** Whether the interval is as narrow as targeted; false means less precise than planned. */
  precisionTargetMet: boolean | null;
  /** Disclosure to show with any comparison that includes the optimising policy. */
  disclosure: string | null;
};

/** Failure incidence under two laws of daily market moves on the same trials. */
export type LawComparison = {
  key: string;
  /** Display label of the comparison. */
  label: string;
  fund: Labelled;
  funding: Labelled;
  market: Labelled;
  baseLaw: Labelled;
  otherLaw: Labelled;
  basePolicy: Labelled;
  otherPolicy: Labelled;
  /** Failure incidence of the base arm, with failing trials in `events`. */
  base: Figure;
  /** Failure incidence of the other arm. */
  other: Figure;
  /** Other less base, with 95% interval. */
  failure: Figure;
  adjustedP: Figure;
};

export type StressDifferencesData = {
  notes: { differences: string; law: string; optimising: string };
  differences: PolicyDifference[];
  lawSensitivity: LawComparison[];
};
