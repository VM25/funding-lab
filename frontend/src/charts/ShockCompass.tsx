/*
  ShockCompass: the make-up of one market shock as a small readable glyph. Three bars leave a
  shared zero line, left for a fall and right for a rise: the equity index, the 3-month rate
  and the 10-year rate, each with its exact value at the bar end. Bars are bone: a shock is a
  market move, not a failure, so it takes no ember. A move beyond the drawn range ends in an
  arrow and keeps its exact value.

  import { ShockCompass } from "../../charts";

  <ShockCompass shock={result.shock} caption="Least severe failing shock found" />

  Props
    shock      Shock (data/reverse.ts): direction sentence, equity (log return, fraction),
               rate3m and rate10y (moves as fractions; 0.001 is 0.10 percentage points)
    caption    plain words above the glyph (default "Market move")
    equityMax  equity move at the end of a bar (default 0.25, a 25% move)
    rateMax    rate move at the end of a bar (default 0.005, 0.50 percentage points)
    compact    narrower glyph for a readout or a table cell

  Rate moves read in percentage points of interest rate; the equity move is the total log
  return of the index, shown as a percentage. At 375px the glyph keeps its own width (up to
  22rem) and the labels sit above each bar.
*/
import { useId } from "react";
import type { Figure } from "../data/core";
import type { Shock } from "../data/reverse";
import { formatPp, formatShare } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { useWidth } from "./interaction";

type ShockCompassProps = {
  shock: Shock;
  caption?: string;
  equityMax?: number;
  rateMax?: number;
  compact?: boolean;
};

type Row = { key: string; label: string; figure: Figure; max: number; text: string };

function signed(text: string, v: number) {
  return v > 0 && !text.startsWith("+") ? `+${text}` : text;
}

export function ShockCompass({ shock, caption = "Market move", equityMax = 0.25, rateMax = 0.005, compact = false }: ShockCompassProps) {
  const id = useId();
  const [ref, measured] = useWidth<HTMLDivElement>();
  const rows: Row[] = [
    {
      key: "eq",
      label: "Equity index",
      figure: shock.equity,
      max: equityMax,
      text: signed(formatShare(shock.equity.value ?? 0, 2), shock.equity.value ?? 0),
    },
    { key: "r3", label: "3-month rate", figure: shock.rate3m, max: rateMax, text: formatPp((shock.rate3m.value ?? 0) * 100, 2) },
    { key: "r10", label: "10-year rate", figure: shock.rate10y, max: rateMax, text: formatPp((shock.rate10y.value ?? 0) * 100, 2) },
  ];
  const width = Math.min(compact ? 300 : 352, Math.max(240, measured || 320));
  const stacked = width < 300 || compact;
  const labelW = stacked ? 0 : 92;
  const valueW = 66;
  const half = (width - labelW - valueW * 2) / 2;
  const zero = labelW + valueW + half;
  const rowH = stacked ? 38 : 28;
  // The fall and rise words take a row of their own at the top: their whole text box (font
  // ascent included) sits inside the svg, and the bars begin under it.
  const head = 20;
  const height = rows.length * rowH + head + 4;

  return (
    <figure className={compact ? "mbc-shock is-compact" : "mbc-shock"} aria-labelledby={`${id}-c`}>
      <figcaption id={`${id}-c`} className="mbc-shock__caption">
        <span>{caption}</span>
        <span className="mbc-shock__direction">{shock.direction}</span>
      </figcaption>
      <div ref={ref} className="mbc-shock__plot">
        <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${caption}: ${rows.map((r) => `${r.label} ${r.text}`).join(", ")}`}>
          <text className="mbc-tick" x={zero - 6} y={13} textAnchor="end">
            fall
          </text>
          <text className="mbc-tick" x={zero + 6} y={13}>
            rise
          </text>
          <line className="mbc-shock__zero" x1={zero} x2={zero} y1={head - 2} y2={height} />
          {rows.map((r, i) => {
            const v = r.figure.value ?? 0;
            const over = Math.abs(v) > r.max;
            const len = Math.min(1, Math.abs(v) / r.max) * half;
            const yTop = head + i * rowH;
            const yBar = yTop + (stacked ? 22 : rowH / 2);
            const x0 = v < 0 ? zero - len : zero;
            const end = v < 0 ? zero - len : zero + len;
            return (
              <g key={r.key} {...sourceAttrs(r.figure)}>
                <text className="mbc-label" x={stacked ? 0 : 0} y={stacked ? yTop + 8 : yBar} dy={stacked ? "0" : "0.34em"}>
                  {r.label}
                </text>
                <rect className="mbc-shock__bar" x={x0} y={yBar - 4} width={Math.max(1.5, len)} height={8} rx={1.5} />
                {over && (
                  <path className="mbc-shock__over" d={v < 0 ? `M${end - 7},${yBar}l7,-6v12Z` : `M${end + 7},${yBar}l-7,-6v12Z`} />
                )}
                <text
                  className="mbc-value mb-figure"
                  x={v < 0 ? end - (over ? 12 : 6) : end + (over ? 12 : 6)}
                  y={yBar}
                  dy="0.34em"
                  textAnchor={v < 0 ? "end" : "start"}
                >
                  {r.text}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </figure>
  );
}
