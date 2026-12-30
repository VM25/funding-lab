/*
  Num: the only way a published figure reaches the page.

  <Num figure={fig} />                       value with unit
  <Num figure={fig} size="large" />          a figure in a Metric (Martian Mono, condensed)
  <Num figure={fig} size="poster" />         the lead figure of a view
  <Num figure={fig} interval />              adds "95% interval a to b" when lower/upper exist
  <Num figure={fig} count />                 adds "23 of 8,000" when events/trials exist
  <Num figure={fig} digits={2} suffix="x" /> formatting overrides (see format.ts)

  Props
    figure       Figure from a dataset (required)
    size         "body" | "large" | "poster" (default "body")
    interval     boolean, show lower/upper (default false)
    intervalLabel string, default "95% interval"
    count        boolean, show events of trials (default false)
    digits, suffix, signed, bare   passed to formatValue
    className

  Status handling
    computed             formatted value
    no_failure_observed  "No failure observed" plus the one-sided bound (upper) and the trial count
    not_computed         outlined "Not computed"
    not_applicable       "Not applicable"
    unconverged          "No settled result"

  Every rendering carries data-source-file, data-source-field, data-value (unrounded)
  and data-status. Use sourceAttrs(figure) to put the same attributes on SVG marks.
  An element that shows only one part of a figure (its count "16 of 8,000", its interval
  "0.11 to 0.32%" or its upper bound) passes that part: sourceAttrs(figure, "count") adds
  data-part, while data-value stays the figure's estimate.
*/
import type { Figure } from "../data/core";
import { formatOutOf, formatRange, formatValue, type FormatOptions } from "./format";

export type NumSize = "body" | "large" | "poster";

/** The part of a figure an element shows when it is not the estimate itself
 * ("gloss" is a plain-language reading of a share, from ui/gloss.ts). */
export type FigurePart = "count" | "interval" | "bound" | "gloss";

export function sourceAttrs(figure: Figure, part?: FigurePart) {
  return {
    "data-source-file": figure.source.file,
    "data-source-field": figure.source.field,
    "data-value": figure.value === null ? "" : String(figure.value),
    "data-status": figure.status,
    ...(part ? { "data-part": part } : {}),
  } as const;
}

export const STATUS_TEXT = {
  no_failure_observed: "No failure observed",
  not_computed: "Not computed",
  not_applicable: "Not applicable",
  unconverged: "No settled result",
} as const;

/** Plain text of a figure, for aria labels, table cells and chart labels. */
export function figureText(figure: Figure, opts: FormatOptions & { interval?: boolean; count?: boolean; intervalLabel?: string } = {}): string {
  const { interval, count, intervalLabel = "95% interval", ...fmt } = opts;
  if (figure.status === "not_computed") return STATUS_TEXT.not_computed;
  if (figure.status === "not_applicable") return STATUS_TEXT.not_applicable;
  if (figure.status === "unconverged") return STATUS_TEXT.unconverged;
  if (figure.status === "no_failure_observed") {
    const parts: string[] = [STATUS_TEXT.no_failure_observed];
    if (figure.upper !== undefined) parts.push(`upper bound ${formatValue(figure.upper, figure.unit, fmt)}`);
    if (figure.trials !== undefined) parts.push(formatOutOf(0, figure.trials));
    return parts.join(", ");
  }
  if (figure.value === null) return STATUS_TEXT.not_computed;
  const parts = [formatValue(figure.value, figure.unit, fmt)];
  if (count && figure.events !== undefined && figure.trials !== undefined) parts.push(formatOutOf(figure.events, figure.trials));
  if (interval && figure.lower !== undefined && figure.upper !== undefined)
    parts.push(`${intervalLabel} ${formatRange(figure.lower, figure.upper, figure.unit, fmt)}`);
  return parts.join(", ");
}

type NumProps = FormatOptions & {
  figure: Figure;
  size?: NumSize;
  interval?: boolean;
  intervalLabel?: string;
  count?: boolean;
  className?: string;
};

export function Num({ figure, size = "body", interval = false, intervalLabel = "95% interval", count = false, className, ...fmt }: NumProps) {
  const attrs = sourceAttrs(figure);
  const cls = ["mb-n", `mb-n--${size}`, className].filter(Boolean).join(" ");

  if (figure.status === "not_computed" || (figure.status === "computed" && figure.value === null)) {
    return (
      <span className={`${cls} mb-n--none`} {...attrs}>
        <span className="mb-n__none">{STATUS_TEXT.not_computed}</span>
      </span>
    );
  }

  if (figure.status === "not_applicable" || figure.status === "unconverged") {
    return (
      <span className={`${cls} mb-n--muted`} {...attrs}>
        <span className="mb-n__word">{STATUS_TEXT[figure.status]}</span>
      </span>
    );
  }

  if (figure.status === "no_failure_observed") {
    return (
      <span className={`${cls} mb-n--nfo`} {...attrs}>
        <span className="mb-n__word">{STATUS_TEXT.no_failure_observed}</span>
        {(figure.upper !== undefined || figure.trials !== undefined) && (
          <span className="mb-n__aside">
            {figure.trials !== undefined && <span>{formatOutOf(0, figure.trials)}</span>}
            {figure.upper !== undefined && <span>upper bound {formatValue(figure.upper, figure.unit, fmt)}</span>}
          </span>
        )}
      </span>
    );
  }

  const value = figure.value as number;
  const showCount = count && figure.events !== undefined && figure.trials !== undefined;
  const showInterval = interval && figure.lower !== undefined && figure.upper !== undefined;

  return (
    <span className={cls} {...attrs}>
      <span className="mb-n__value">{formatValue(value, figure.unit, fmt)}</span>
      {(showCount || showInterval) && (
        <span className="mb-n__aside">
          {showCount && <span>{formatOutOf(figure.events as number, figure.trials as number)}</span>}
          {showInterval && (
            <span>
              {intervalLabel} {formatRange(figure.lower as number, figure.upper as number, figure.unit, fmt)}
            </span>
          )}
        </span>
      )}
    </span>
  );
}
