/*
  Chart-side value text, formatted only through ui/format.ts.

  The datasets store a difference of two shares (unit "pp") as a fraction (0.008 = 0.8
  percentage points) while formatPp expects points, so every chart formats a pp value through
  these helpers (value x 100). data-value always stays the unrounded stored value.

  valueText(figure, value)      one value of a figure in its unit ("21.31%", "+0.80 pp", "USD 4.53m")
  rangeText(figure)             "0.62 to 1.02 pp" from lower and upper
  ChartNum                      Num for every unit, pp included; same props as Num
*/
import type { Figure } from "../data/core";
import { formatPp, formatRange, formatValue, shareDigits, type FormatOptions } from "../ui/format";
import { Num, sourceAttrs, STATUS_TEXT } from "../ui/Num";

function ppDigits(fraction: number) {
  return Math.max(2, shareDigits(fraction));
}

export function valueText(figure: Figure, value: number, opts: FormatOptions = {}): string {
  if (figure.unit === "pp") return formatPp(value * 100, opts.digits ?? ppDigits(value), opts.signed ?? true);
  return formatValue(value, figure.unit, opts);
}

export function rangeText(figure: Figure, opts: FormatOptions = {}): string {
  if (figure.lower === undefined || figure.upper === undefined) return "";
  if (figure.unit === "pp") {
    const d = Math.max(Math.abs(figure.lower), Math.abs(figure.upper)) * 100 >= 1 ? 2 : 3;
    return `${formatPp(figure.lower * 100, d).replace(" pp", "")} to ${formatPp(figure.upper * 100, d)}`;
  }
  return formatRange(figure.lower, figure.upper, figure.unit, opts);
}

/** Plain text of a figure for labels: the status words, or the formatted value. */
export function figureValueText(figure: Figure, opts: FormatOptions = {}): string {
  if (figure.status === "not_computed" || (figure.status === "computed" && figure.value === null)) return STATUS_TEXT.not_computed;
  if (figure.status === "not_applicable") return STATUS_TEXT.not_applicable;
  if (figure.status === "unconverged") return STATUS_TEXT.unconverged;
  if (figure.status === "no_failure_observed") return STATUS_TEXT.no_failure_observed;
  return valueText(figure, figure.value as number, opts);
}

type ChartNumProps = FormatOptions & { figure: Figure; interval?: boolean; count?: boolean; className?: string };

export function ChartNum({ figure, interval = false, className, ...rest }: ChartNumProps) {
  if (figure.unit !== "pp") return <Num figure={figure} interval={interval} className={className} {...rest} />;
  if (figure.status !== "computed" || figure.value === null) return <Num figure={figure} className={className} />;
  const showInterval = interval && figure.lower !== undefined && figure.upper !== undefined;
  return (
    <span className={["mb-n", "mb-n--body", className].filter(Boolean).join(" ")} {...sourceAttrs(figure)}>
      <span className="mb-n__value">{valueText(figure, figure.value, rest)}</span>
      {showInterval && (
        <span className="mb-n__aside">
          <span>95% interval {rangeText(figure)}</span>
        </span>
      )}
    </span>
  );
}
