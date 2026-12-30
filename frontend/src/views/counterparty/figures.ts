/*
  Local helpers for the counterparty view. No result is typed here: every helper reshapes a
  published figure or series.

  point(series, day)        one day of a published series as a Figure, citing "<field>[day]"
  usdDigits(value)          decimals that keep two significant figures for very small amounts
  effectMatches(e, s)       whether a forced-default comparison belongs to a shared selection
  settingShort(label)       "Dependence setting +1" to "+1" for tight labels, true minus included
  trueMinus(label)          "Dependence setting -2" to "Dependence setting \u22122" (true minus)
  settingValue(key)         the numeric position of a dependence setting on an axis
  MEASURES                  the four exposure measures the opening chart offers
*/
import type { Selection } from "../../app/selection";
import type { DefaultEffect } from "../../data/counterparty";
import type { Figure } from "../../data/core";
import type { Series } from "../../data/stress";

export function point(series: Series, day: number): Figure {
  const value = series.values[day] ?? null;
  const lower = series.lower?.[day];
  const upper = series.upper?.[day];
  const figure: Figure = {
    value,
    unit: series.unit,
    status: value === null ? "not_computed" : series.status,
    source: { file: series.source.file, field: `${series.source.field}[${day}]` },
  };
  if (lower !== undefined && lower !== null && upper !== undefined && upper !== null) {
    figure.lower = lower;
    figure.upper = upper;
  }
  return figure;
}

export function usdDigits(value: number | null | undefined): number {
  if (value === null || value === undefined || value === 0) return 2;
  const v = Math.abs(value);
  if (v >= 0.01) return 2;
  return Math.min(8, Math.ceil(-Math.log10(v)) + 1);
}

/* The published comparisons use the record keys; the shared selection uses URL slugs. */
const FUND_SLUG: Record<string, string> = { "lev14-cash10": "reference" };
const MARKET_SLUG: Record<string, string> = { full: "full-sample", rate_stressed: "rate-stressed", equity_stressed: "equity-stressed" };
const slug = (key: string) => key.replace(/_/g, "-");

export const fundSlug = (e: DefaultEffect) => FUND_SLUG[e.fund.key] ?? e.fund.key;
export const marketSlug = (e: DefaultEffect) => MARKET_SLUG[e.market.key] ?? slug(e.market.key);
export const fundingSlug = (e: DefaultEffect) => slug(e.funding.key);
export const policySlug = (e: DefaultEffect) => slug(e.policy.key);

export function effectMatches(e: DefaultEffect, s: Selection): boolean {
  return fundSlug(e) === s.fund && marketSlug(e) === s.market && fundingSlug(e) === s.funding && policySlug(e) === s.policy;
}

export function settingShort(label: string): string {
  return trueMinus(label.replace(/^Dependence setting\s*/, ""));
}

/** A label's ASCII "-" before a digit becomes the true minus, as in every formatted figure. */
export function trueMinus(label: string): string {
  return label.replace(/(^|[\s(])-(?=\d)/g, "$1\u2212");
}

export function settingValue(key: string): number {
  return Number.parseFloat(key);
}

export const unique = <T,>(xs: T[]) => Array.from(new Set(xs));

export type Timing = "current" | "close_out";
export type Basis = "after" | "before";

/** Measure key of the exposure profiles for a timing and a collateral basis. */
export function measureKey(timing: Timing, basis: Basis): string {
  const base = timing === "current" ? "current" : "close_out";
  return basis === "after" ? base : `${base}_uncollateralised`;
}
