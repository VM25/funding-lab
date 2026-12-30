/*
  Tally: a share of trials drawn as something countable. One small mark per 100 or per 1,000
  modelled 30-day outcomes; failures at the estimate are filled ember, further failures up to
  the upper end of the 95% interval are outlined ember, the rest are quiet bone.

  <Tally figure={fig} />                  per 1,000 (default), caption on
  <Tally figure={fig} per={100} />        per 100, for shares above about 5%
  <Tally figure={fig} caption={false} />  the Metric beside it already explains the marks

  A share below one mark (for example 2 in 8,000) draws one half-filled mark; a figure with no
  failure observed draws only its upper bound, outlined. Not computed draws nothing.
  The marks carry sourceAttrs on the group (data-part "count").
*/
import { useId } from "react";
import type { Figure } from "../data/core";
import { formatCount } from "./format";
import { sourceAttrs } from "./Num";

type TallyProps = {
  figure: Figure;
  per?: 100 | 1000;
  caption?: boolean;
  className?: string;
};

export function tallyCounts(figure: Figure, per: number) {
  const value = figure.status === "computed" ? (figure.value ?? 0) : 0;
  const exact = value * per;
  let filled = Math.round(exact);
  const partial = filled === 0 && exact > 0;
  if (partial) filled = 0;
  const upper = figure.upper !== undefined ? Math.max(filled + (partial ? 1 : 0), Math.round(figure.upper * per)) : filled;
  const boundPartial = figure.upper !== undefined && figure.upper > 0 && upper === 0;
  return { filled, partial, outlinedTo: Math.max(upper, boundPartial ? 1 : 0), boundPartial };
}

export function Tally({ figure, per = 1000, caption = true, className }: TallyProps) {
  const id = useId();
  if (figure.status === "not_computed" || figure.status === "not_applicable" || figure.status === "unconverged") return null;

  const cols = per === 1000 ? 50 : 20;
  const rows = per / cols;
  const cell = 6;
  const size = 4;
  const { filled, partial, outlinedTo, boundPartial } = tallyCounts(figure, per);
  const perText = formatCount(per);

  const label =
    figure.status === "no_failure_observed"
      ? `Per ${perText} modelled 30-day outcomes: no failure observed; at most about ${outlinedTo} at the upper end of the 95% interval.`
      : `Per ${perText} modelled 30-day outcomes: ${partial ? "fewer than 1" : `about ${filled}`} with a missed payment; up to ${outlinedTo} at the upper end of the 95% interval.`;

  const marks = [];
  for (let i = 0; i < per; i += 1) {
    const x = (i % cols) * cell;
    const y = Math.floor(i / cols) * cell;
    let state = "rest";
    if (i < filled) state = "fail";
    else if (partial && i === 0) state = "partial";
    else if (i < outlinedTo) state = boundPartial ? "bound-partial" : "bound";
    marks.push(
      <rect key={i} className={`mb-tally__m mb-tally__m--${state}`} x={x + 0.5} y={y + 0.5} width={size} height={size} rx={0.75} />,
    );
  }

  return (
    <figure className={["mb-tally", className].filter(Boolean).join(" ")}>
      <svg
        viewBox={`0 0 ${cols * cell} ${rows * cell}`}
        role="img"
        aria-labelledby={`${id}-t`}
        preserveAspectRatio="xMinYMin meet"
        {...sourceAttrs(figure, "count")}
      >
        <title id={`${id}-t`}>{label}</title>
        {marks}
      </svg>
      {caption && (
        <figcaption className="mb-tally__caption">
          Each mark is 1 in {perText} outcomes. Filled: failures at the estimate. Outlined: further failures up to the upper
          end of the 95% interval.
        </figcaption>
      )}
    </figure>
  );
}
