/*
  Local variant of Num for paired differences of two shares. The collateral dataset stores
  these with unit "pp" as a fraction (0.008 is 0.8 points), while the shared formatter takes
  points, so the value is converted here and formatted by the shared formatPp. The element
  keeps the dataset's own unrounded value in data-value.
*/
import type { Figure } from "../../data/core";
import { figureText, formatPp, sourceAttrs } from "../../ui";

const POINTS = 100;

export function ppText(f: Figure, digits = 2): string {
  if (f.status !== "computed" || f.value === null) return figureText(f);
  return formatPp(f.value * POINTS, digits);
}

export function ppRange(f: Figure, digits = 2): string {
  if (f.lower === undefined || f.upper === undefined) return "";
  const lo = formatPp(f.lower * POINTS, digits).replace(" pp", "");
  return `${lo} to ${formatPp(f.upper * POINTS, digits)}`;
}

/** Points from a stored fraction, for chart scales. */
export const toPoints = (v: number) => v * POINTS;

export function PpNum({ figure, interval = false, digits = 2 }: { figure: Figure; interval?: boolean; digits?: number }) {
  const range = interval ? ppRange(figure, digits) : "";
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure)}>
      <span className="mb-n__value">{ppText(figure, digits)}</span>
      {range && (
        <span className="mb-n__aside">
          <span>95% interval {range}</span>
        </span>
      )}
    </span>
  );
}
