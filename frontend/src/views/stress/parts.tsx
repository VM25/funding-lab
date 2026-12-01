/*
  Small local parts of the stress view.

  PpNum     a difference of two shares. The stress datasets store a percentage-point
            difference as a fraction (0.008 = 0.80 pp); the shared Num formats "pp" values as
            points already, so this variant converts for display and keeps the unrounded
            source value in data-value.
  OutOf     "3 of 42" for a count figure, with its source attributes.
  NotComputedMark  the outlined "Not computed" word for a row that has no figure at all.
  shortText short text of a figure for dense grids.
*/
import type { ReactNode } from "react";
import type { Figure } from "../../data/core";
import { formatOutOf, formatRange, formatValue, sourceAttrs, STATUS_TEXT } from "../../ui";

/** Value of a "pp" figure in points, for scales and labels. */
export const toPoints = (fraction: number) => fraction * 100;

export function ppText(f: Figure, interval = false): string {
  if (f.status !== "computed" || f.value === null) return STATUS_TEXT[f.status as keyof typeof STATUS_TEXT] ?? STATUS_TEXT.not_computed;
  const v = formatValue(toPoints(f.value), "pp");
  if (!interval || f.lower === undefined || f.upper === undefined) return v;
  return `${v}, 95% interval ${formatRange(toPoints(f.lower), toPoints(f.upper), "pp")}`;
}

export function PpNum({ figure, interval = false }: { figure: Figure; interval?: boolean }) {
  if (figure.status !== "computed" || figure.value === null) {
    return (
      <span className="mb-n mb-n--body mb-n--none" {...sourceAttrs(figure)}>
        <span className="mb-n__none">{STATUS_TEXT.not_computed}</span>
      </span>
    );
  }
  const showInterval = interval && figure.lower !== undefined && figure.upper !== undefined;
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure)}>
      <span className="mb-n__value">{formatValue(toPoints(figure.value), "pp")}</span>
      {showInterval && (
        <span className="mb-n__aside">
          <span>95% interval {formatRange(toPoints(figure.lower as number), toPoints(figure.upper as number), "pp")}</span>
        </span>
      )}
    </span>
  );
}

export function OutOf({ figure, className }: { figure: Figure; className?: string }) {
  const events = figure.events ?? figure.value;
  return (
    <span className={["mb-n", className].filter(Boolean).join(" ")} {...sourceAttrs(figure, figure.events !== undefined ? "count" : undefined)}>
      {events === null || figure.trials === undefined ? STATUS_TEXT.not_computed : formatOutOf(events, figure.trials)}
    </span>
  );
}

export function NotComputedMark({ children }: { children?: ReactNode }) {
  return (
    <span className="stress__nc">
      <span className="mb-n mb-n--body mb-n--none">
        <span className="mb-n__none">{STATUS_TEXT.not_computed}</span>
      </span>
      {children && <span className="stress__nc-why">{children}</span>}
    </span>
  );
}

/** Short text for a grid cell: the value, or a short status word. */
export function shortText(f: Figure, digits?: number): string {
  if (f.status === "no_failure_observed") return STATUS_TEXT.no_failure_observed;
  if (f.status === "computed" && f.value !== null) return formatValue(f.value, f.unit, { digits });
  return STATUS_TEXT[f.status as keyof typeof STATUS_TEXT] ?? STATUS_TEXT.not_computed;
}

/** Second line for a zero-failure grid entry: the trial count and the one-sided upper bound. */
export function boundText(f: Figure): string | undefined {
  if (f.status !== "no_failure_observed") return undefined;
  const parts: string[] = [];
  if (f.trials !== undefined) parts.push(formatOutOf(0, f.trials));
  if (f.upper !== undefined) parts.push(`upper bound ${formatValue(f.upper, f.unit)}`);
  return parts.length ? parts.join(", ") : undefined;
}

/**
 * A day count with decimals (mean business days). The shared day formatter rounds to whole
 * days, so the figure is shown as a plain decimal; source and unrounded value are kept.
 */
export function asDecimal(f: Figure): Figure {
  return { ...f, unit: "ratio" };
}
