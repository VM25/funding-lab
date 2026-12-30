/*
  Plain-language readings of a share, used beside a figure (data-part "gloss").

  shareGloss(0.2131)      "about 1 in 5 trials"
  shareGloss(0.002875)    "about 1 in 350 trials"
  shareGloss(0.8899)      "about 9 in 10 trials"
  shareGloss(1)           "every trial"
  boundGloss(0.0014967)   "at most about 1 in 670 trials"

  Numbers are formatted through ui/format.ts. The rounding to two significant figures is a
  reading aid; the exact count and interval always sit beside it.
*/
import type { Figure } from "../data/core";
import { formatCount } from "../ui/format";

function twoSig(n: number): number {
  if (n < 10) return Math.round(n);
  const p = 10 ** (Math.floor(Math.log10(n)) - 1);
  return Math.round(n / p) * p;
}

function oneIn(share: number, noun: string): string {
  return `1 in ${formatCount(twoSig(1 / share))} ${noun}`;
}

/** Reading of a share of trials in countable words. */
export function shareGloss(share: number, noun = "trials"): string {
  if (!(share > 0)) return `none of the ${noun}`;
  if (share >= 1) return noun === "trials" ? "every trial" : `all ${noun}`;
  if (share > 0.5) {
    const tenths = Math.round(share * 10);
    if (tenths >= 10) return `nearly all ${noun}`;
    return `about ${tenths} in 10 ${noun}`;
  }
  if (share >= 0.45) return `about 1 in 2 ${noun}`;
  return `about ${oneIn(share, noun)}`;
}

/** Reading of a one-sided upper bound. */
export function boundGloss(upper: number, noun = "trials"): string {
  if (!(upper > 0)) return "";
  if (upper > 0.5) return `at most about ${Math.round(upper * 10)} in 10 ${noun}`;
  return `at most about ${oneIn(upper, noun)}`;
}

/** Gloss of a figure according to its status; empty when there is nothing to read. */
export function figureGloss(figure: Figure, noun = "trials"): string {
  if (figure.status === "no_failure_observed") {
    return figure.upper !== undefined ? `none observed; ${boundGloss(figure.upper, noun)}` : "none observed";
  }
  if (figure.status !== "computed" || figure.value === null) return "";
  if (figure.unit !== "share" && figure.unit !== "rate") return "";
  return shareGloss(figure.value, noun);
}
