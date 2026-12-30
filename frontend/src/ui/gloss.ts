/*
  Plain readings of a share of trials, computed from the figure and its bound.

  glossShare(figure)                         "about 1 in 5 trials"
  glossShare(figure, { noun: "outcomes" })   "about 1 in 5 outcomes"
  glossShare(figure, { noun: "" })           "about 1 in 5"

  Readings
    computed, events = trials           "every trial"
    computed, at least 0.95             "nearly every trial" (or "about 19 in 20 trials")
    computed, 0.5 to 0.95               "about 7 in 10 trials"
    computed, 0.001 to 0.5              "about 1 in N trials", N rounded to a readable figure
    computed, below 0.001               "fewer than 1 in 1,000 trials"
    no failure observed                 "none in 8,000 trials; at most about 1 in 2,700"
    not computed                        "Not computed"
    not applicable / no settled result  the status words

  Show the result with data-part="gloss" (sourceAttrs(figure) plus data-part, see glossAttrs).
*/
import type { Figure } from "../data/core";
import { formatCount } from "./format";

/** A readable "1 in N": exact under 20, nearest whole under 100, then two significant figures. */
export function readableOneIn(n: number): number {
  if (!Number.isFinite(n) || n <= 0) return 0;
  if (n < 20) return Math.max(1, Math.round(n));
  if (n < 100) return Math.round(n);
  const magnitude = 10 ** (Math.floor(Math.log10(n)) - 1);
  return Math.round(n / magnitude) * magnitude;
}

type GlossOptions = {
  /** Word after the reading; default "trials" ("trial" in the singular readings). Empty to omit. */
  noun?: string;
};

function withNoun(text: string, noun: string): string {
  return noun ? `${text} ${noun}` : text;
}

/** Plain reading of a share figure (unit "share" or "rate"). */
export function glossShare(figure: Figure, { noun = "trials" }: GlossOptions = {}): string {
  const singular = noun === "trials" ? "trial" : noun.replace(/s$/, "");
  if (figure.status === "not_computed") return "Not computed";
  if (figure.status === "not_applicable") return "Not applicable";
  if (figure.status === "unconverged") return "No settled result";

  if (figure.status === "no_failure_observed" || figure.value === 0) {
    const parts: string[] = [];
    parts.push(figure.trials !== undefined ? `none in ${formatCount(figure.trials)} ${noun || "trials"}` : `none observed`);
    if (figure.upper !== undefined && figure.upper > 0) parts.push(`at most about 1 in ${formatCount(readableOneIn(1 / figure.upper))}`);
    return parts.join("; ");
  }

  const v = figure.value;
  if (v === null) return "Not computed";
  if (figure.events !== undefined && figure.trials !== undefined && figure.events === figure.trials) return withNoun("every", singular);
  if (v >= 0.995) return withNoun("nearly every", singular);
  if (v >= 0.5) {
    const tenths = Math.round(v * 10);
    if (tenths >= 10) return withNoun("about 19 in 20", noun);
    return withNoun(`about ${tenths} in 10`, noun);
  }
  if (v < 0.001) return withNoun("fewer than 1 in 1,000", noun);
  return withNoun(`about 1 in ${formatCount(readableOneIn(1 / v))}`, noun);
}

/** Plain reading of a count out of trials: "23 of 8,000 trials". */
export function glossCount(figure: Figure, noun = "trials"): string | undefined {
  if (figure.events === undefined || figure.trials === undefined) return undefined;
  return `${formatCount(figure.events)} of ${formatCount(figure.trials)} ${noun}`.trim();
}

/** An unmet amount under one US dollar: still a contractual failure, shown as "Negligible failure". */
export const NEGLIGIBLE_TEXT = "Negligible failure";

/** True when an unmet amount in USD millions is above zero and under one US dollar. */
export function isNegligibleUnmet(usdMillions: number | null | undefined): boolean {
  return usdMillions !== null && usdMillions !== undefined && usdMillions > 0 && usdMillions < 1e-6;
}
