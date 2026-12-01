/*
  Local helpers for the counterparty view.

  point(series, day)   one day of a published series as a Figure, citing "<field>[day]"
  usdDigits(value)     decimals that keep two significant figures for very small amounts
  ChangeNum            a difference of two shares (unit "pp", stored as a fraction) shown in
                       percentage points; keeps the unrounded source value in data-value
  SignedUsd            a change in USD millions with an explicit sign
  shortSetting(label)  "Dependence setting +1" -> "Setting +1" for tight axis labels
*/
import { useRef, useState } from "react";
import type { Figure } from "../../data/core";
import type { Series } from "../../data/stress";
import { Num, exactDecimals, formatPp, formatRange, formatUsdM, sourceAttrs } from "../../ui";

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

function ppDigits(points: number): number {
  return Math.max(2, exactDecimals(points, 3));
}

/** A change in failure incidence. The dataset stores the difference as a fraction. */
export function ChangeNum({ figure, interval = true, size = "body" }: { figure: Figure; interval?: boolean; size?: "body" | "large" }) {
  if (figure.status !== "computed" || figure.value === null) return <Num figure={figure} size={size} />;
  const points = figure.value * 100;
  const digits = ppDigits(points);
  const hasInterval = interval && figure.lower !== undefined && figure.upper !== undefined;
  return (
    <span className={`mb-n mb-n--${size}`} {...sourceAttrs(figure)}>
      <span className="mb-n__value">{formatPp(points, digits)}</span>
      {hasInterval && (
        <span className="mb-n__aside">
          <span>95% interval {formatRange((figure.lower as number) * 100, (figure.upper as number) * 100, "pp", { digits })}</span>
        </span>
      )}
    </span>
  );
}

/** A change in USD millions with its sign and 95% interval. */
export function SignedUsd({ figure, interval = true }: { figure: Figure; interval?: boolean }) {
  if (figure.status !== "computed" || figure.value === null) return <Num figure={figure} />;
  const sign = figure.value > 0 ? "+" : "";
  const hasInterval = interval && figure.lower !== undefined && figure.upper !== undefined;
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure)}>
      <span className="mb-n__value">
        {sign}
        {formatUsdM(figure.value)}
      </span>
      {hasInterval && (
        <span className="mb-n__aside">
          <span>95% interval {formatRange(figure.lower as number, figure.upper as number, "usd_m")}</span>
        </span>
      )}
    </span>
  );
}

export function shortSetting(label: string): string {
  return label.replace(/^Dependence setting/, "Setting");
}

export function settingValue(key: string): number {
  return Number.parseFloat(key);
}

/**
 * Class for content that is swapped by a change of selection. Empty on first render, so
 * nothing animates on page load; after the first change the swapped block settles in.
 */
export function useSwapClass(key: string): string {
  const [initial] = useState(key);
  const changed = useRef(false);
  if (key !== initial) changed.current = true;
  return changed.current ? "counterparty__swap" : "";
}
