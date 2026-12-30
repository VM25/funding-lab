/*
  Shared formatters. Every number on the site is formatted here and nowhere else.

  formatUsdM(value, digits = 2)        "USD 4.53m"     (value already in USD millions)
  formatShare(fraction, digits?)       "0.2875%"       (fraction -> percentage, source precision)
  formatPp(points, digits = 2)         "+0.80 pp"      (value already in percentage points)
  formatCount(n)                       "8,000"
  formatOutOf(events, trials)          "23 of 8,000"
  formatDays(n)                        "12 days" / "1 day"
  formatDay(n)                         "Day 12"
  formatRatio(value, digits = 2, suffix = "")  "1.40x" when suffix "x"
  formatSeverity(value, digits = 2)    "5.83"
  formatValue(value, unit, opts)       dispatch by unit
  formatRange(lower, upper, unit, opts) "0.62 to 1.02 pp"
*/
import type { Unit } from "../data/core";

const MINUS = "−"; // typographic minus for negative figures

const grouped = (digits: number) =>
  new Intl.NumberFormat("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    useGrouping: true,
  });

/**
 * Round half away from zero on the decimal value, not on its binary approximation:
 * 0.089875 * 100 is 8.987499999999999 in floating point but reads as 8.9875, so it rounds
 * to 8.988. Twelve significant digits remove the floating-point noise of a multiplication
 * without touching any digit a figure carries.
 */
function roundDecimal(abs: number, digits: number): number {
  if (!Number.isFinite(abs)) return abs;
  const [mantissa, exp] = Number(abs.toPrecision(12)).toExponential().split("e");
  const shifted = Math.round(Number(`${mantissa}e${Number(exp) + digits}`));
  return Number(`${shifted}e${-digits}`);
}

function fixed(value: number, digits: number): string {
  const text = grouped(digits).format(roundDecimal(Math.abs(value), digits));
  const zero = Number(text.replace(/,/g, "")) === 0;
  return value < 0 && !zero ? `${MINUS}${text}` : text;
}

/** Number of decimals needed to show a value exactly, up to a cap. */
export function exactDecimals(value: number, cap = 4): number {
  for (let d = 0; d <= cap; d += 1) {
    if (Math.abs(Math.round(value * 10 ** d) - value * 10 ** d) < 1e-9) return d;
  }
  return cap;
}

/**
 * Default precision for a percentage: as exact as the source, capped by size,
 * so 21.3125% reads 21.31%, 1.375% reads 1.375% and 0.025% reads 0.025%.
 */
export function shareDigits(fraction: number): number {
  const pct = Math.abs(fraction * 100);
  const cap = pct >= 10 ? 2 : pct >= 1 ? 3 : 4;
  return exactDecimals(pct, cap);
}

export function formatUsdM(value: number, digits = 2): string {
  const body = fixed(value, digits);
  return body.startsWith(MINUS) ? `${MINUS}USD ${body.slice(1)}m` : `USD ${body}m`;
}

export function formatShare(fraction: number, digits?: number): string {
  const d = digits ?? shareDigits(fraction);
  return `${fixed(fraction * 100, d)}%`;
}

export function formatPp(points: number, digits = 2, signed = true): string {
  const body = fixed(points, digits);
  const sign = signed && points > 0 ? "+" : "";
  return `${sign}${body} pp`;
}

export function formatCount(n: number): string {
  return fixed(n, 0);
}

export function formatOutOf(events: number, trials: number): string {
  return `${formatCount(events)} of ${formatCount(trials)}`;
}

export function formatDays(n: number): string {
  return `${formatCount(n)} ${Math.abs(n) === 1 ? "day" : "days"}`;
}

export function formatDay(n: number): string {
  return `Day ${formatCount(n)}`;
}

export function formatRatio(value: number, digits = 2, suffix = ""): string {
  return `${fixed(value, digits)}${suffix}`;
}

export function formatSeverity(value: number, digits = 2): string {
  return fixed(value, digits);
}

export type FormatOptions = {
  /** Decimal places. Defaults depend on the unit. */
  digits?: number;
  /** Suffix for ratios, for example "x" for leverage. */
  suffix?: string;
  /** Show a plus sign on positive percentage-point differences (default true). */
  signed?: boolean;
  /** Omit the unit text, for example inside a column already labelled with its unit. */
  bare?: boolean;
};

export function formatValue(value: number, unit: Unit, opts: FormatOptions = {}): string {
  const { digits, suffix, signed, bare } = opts;
  switch (unit) {
    case "usd_m":
      return bare ? fixed(value, digits ?? 2) : formatUsdM(value, digits ?? 2);
    case "share":
    case "rate": {
      const text = formatShare(value, digits);
      return bare ? text.replace("%", "") : text;
    }
    case "pp": {
      const text = formatPp(value, digits ?? 2, signed ?? true);
      return bare ? text.replace(" pp", "") : text;
    }
    case "count":
      return formatCount(value);
    case "days":
      return bare ? formatCount(value) : formatDays(value);
    case "ratio":
      return formatRatio(value, digits ?? 2, suffix ?? "");
    case "severity":
      return formatSeverity(value, digits ?? 2);
  }
}

export function formatRange(lower: number, upper: number, unit: Unit, opts: FormatOptions = {}): string {
  // The currency leads the range so neither bound reads as unitless: "USD 0.71m to 0.73m".
  // Bare (a column already labelled with its unit): "0.71 to 0.73", as for the other units.
  if (unit === "usd_m") {
    const lo = fixed(lower, opts.digits ?? 2);
    const hi = fixed(upper, opts.digits ?? 2);
    return opts.bare ? `${lo} to ${hi}` : `USD ${lo}m to ${hi}m`;
  }
  const lo = formatValue(lower, unit, { ...opts, bare: true, signed: unit === "pp" ? (opts.signed ?? true) : false });
  const hi = formatValue(upper, unit, { ...opts, signed: unit === "pp" ? (opts.signed ?? true) : false });
  return `${lo} to ${hi}`;
}

/** Unit words for axis titles and table headers. */
export const UNIT_LABEL: Record<Unit, string> = {
  usd_m: "USD millions",
  share: "% of trials",
  rate: "%",
  pp: "percentage points",
  count: "count",
  days: "business days",
  ratio: "ratio",
  severity: "shock severity",
};
