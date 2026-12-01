/*
  Local variant of Num for a change in failure incidence. The funding dataset stores a
  difference of two shares (unit "pp") as a fraction (0.008 = 0.8 percentage points), while the
  shared formatPp expects points. This variant formats value * 100 with the shared formatters and
  keeps the shared source attributes (data-value stays the unrounded stored value).
*/
import type { Figure } from "../../data/core";
import { formatPp, shareDigits, sourceAttrs, STATUS_TEXT } from "../../ui";

export function ppDigits(fraction: number) {
  return Math.max(2, shareDigits(fraction));
}

function rangeDigits(lower: number, upper: number) {
  return Math.max(Math.abs(lower), Math.abs(upper)) * 100 >= 1 ? 2 : 3;
}

/** Plain text of a change in points, with its interval when present. */
export function ppText(f: Figure, withInterval = true): string {
  if (f.status !== "computed" || f.value === null) return STATUS_TEXT.not_computed;
  const main = formatPp(f.value * 100, ppDigits(f.value));
  if (!withInterval || f.lower === undefined || f.upper === undefined) return main;
  const d = rangeDigits(f.lower, f.upper);
  return `${main}, 95% interval ${formatPp(f.lower * 100, d).replace(" pp", "")} to ${formatPp(f.upper * 100, d)}`;
}

export function PpNum({ figure, interval = false, className }: { figure: Figure; interval?: boolean; className?: string }) {
  const attrs = sourceAttrs(figure);
  if (figure.status !== "computed" || figure.value === null) {
    return (
      <span className={`mb-n mb-n--body mb-n--none ${className ?? ""}`} {...attrs}>
        <span className="mb-n__none">{STATUS_TEXT.not_computed}</span>
      </span>
    );
  }
  const showInterval = interval && figure.lower !== undefined && figure.upper !== undefined;
  const d = showInterval ? rangeDigits(figure.lower as number, figure.upper as number) : 2;
  return (
    <span className={`mb-n mb-n--body ${className ?? ""}`} {...attrs}>
      <span className="mb-n__value">{formatPp(figure.value * 100, ppDigits(figure.value))}</span>
      {showInterval && (
        <span className="mb-n__aside">
          <span>
            95% interval {formatPp((figure.lower as number) * 100, d).replace(" pp", "")} to {formatPp((figure.upper as number) * 100, d)}
          </span>
        </span>
      )}
    </span>
  );
}

/** A figure whose value is null by design with a plain note (for example an adjusted p-value below the reported floor). */
export function NoteNum({ figure }: { figure: Figure }) {
  if (figure.value === null && figure.note) {
    return (
      <span className="mb-n mb-n--body mb-n--muted" {...sourceAttrs(figure)}>
        <span className="mb-n__word">Below the smallest reported value</span>
      </span>
    );
  }
  return null;
}
