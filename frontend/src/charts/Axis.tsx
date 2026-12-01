/*
  Axes with units. Draw inside ChartFrame's translated group.

  <AxisBottom scale={x} innerHeight={ih} innerWidth={iw} label="Business day" ticks={x.ticks(6)} format={(d) => String(d)} />
  <AxisLeft   scale={y} innerWidth={iw} innerHeight={ih} label="USD millions" grid />

  Props (both)
    scale       a d3 continuous scale (number -> px)
    ticks       tick values (default scale.ticks(5))
    format      tick text (default String)
    label       axis title, always with its unit
    grid        draw faint gridlines across the plot (left axis only)
  AxisBottom: innerHeight (y position of the axis), innerWidth (label placement)
  AxisLeft:   innerWidth (grid length), innerHeight (label placement)

  The rotated title of AxisLeft is kept inside the SVG: it moves right when the left margin is
  narrow, slides along the axis when it is longer than the plot, and breaks onto two lines when
  it is longer than the whole chart height.
*/
import { useContext, useLayoutEffect, useRef, useState } from "react";
import { ChartDimsContext } from "./ChartFrame";

const TITLE_SIZE = 12; // px, as .mb-ax__label
const TITLE_LINE = 14;
type Continuous = {
  (v: number): number;
  ticks: (count?: number) => number[];
  range: () => number[];
};

type AxisProps = {
  scale: Continuous;
  ticks?: number[];
  format?: (v: number) => string;
  label: string;
  innerWidth: number;
  innerHeight: number;
};

export function AxisBottom({ scale, ticks, format = String, label, innerWidth, innerHeight }: AxisProps) {
  const values = ticks ?? scale.ticks(5);
  return (
    <g className="mb-ax mb-ax--x" transform={`translate(0,${innerHeight})`}>
      <line className="mb-ax__base" x1={0} x2={innerWidth} />
      {values.map((v) => (
        <g key={v} transform={`translate(${scale(v)},0)`}>
          <line className="mb-ax__tick" y2={5} />
          <text className="mb-ax__text" y={18} textAnchor="middle">
            {format(v)}
          </text>
        </g>
      ))}
      <text className="mb-ax__label" x={0} y={40}>
        {label}
      </text>
    </g>
  );
}

export function AxisLeft({ scale, ticks, format = String, label, innerWidth, innerHeight, grid = false }: AxisProps & { grid?: boolean }) {
  const values = ticks ?? scale.ticks(5);
  return (
    <g className="mb-ax mb-ax--y">
      {values.map((v) => (
        <g key={v} transform={`translate(0,${scale(v)})`}>
          {grid && <line className="mb-ax__grid" x1={0} x2={innerWidth} />}
          <line className="mb-ax__tick" x1={-5} x2={0} />
          <text className="mb-ax__text" x={-9} dy="0.32em" textAnchor="end">
            {format(v)}
          </text>
        </g>
      ))}
      <LeftTitle label={label} innerHeight={innerHeight} />
    </g>
  );
}

/** Split a title into two lines at the comma or space nearest its middle. */
function twoLines(label: string): [string, string] | null {
  const mid = label.length / 2;
  let best = -1;
  for (let i = 0; i < label.length; i += 1) {
    if (label[i] === " " && (best < 0 || Math.abs(i - mid) < Math.abs(best - mid))) best = i;
  }
  if (best < 0) return null;
  const head = label.slice(0, best).trim();
  const tail = label.slice(best + 1).trim();
  return head && tail ? [head, tail] : null;
}

function LeftTitle({ label, innerHeight }: { label: string; innerHeight: number }) {
  const frame = useContext(ChartDimsContext);
  const ref = useRef<SVGTextElement>(null);
  const [length, setLength] = useState(label.length * TITLE_SIZE * 0.52);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof el.getComputedTextLength !== "function") return;
    // A title on two lines measures one space shorter; add it back so the choice is stable.
    const measured = el.getComputedTextLength() + (el.childElementCount > 0 ? TITLE_SIZE * 0.28 : 0);
    if (measured > 0) setLength((prev) => (Math.abs(prev - measured) < 4 ? prev : measured));
  }, [label]);

  // The space the title may use, in the axis's own coordinates.
  const marginLeft = frame?.margin.left ?? 56;
  const top = frame ? -frame.margin.top + 2 : -Infinity;
  const bottom = frame ? innerHeight + frame.margin.bottom - 2 : Infinity;
  const room = bottom - top;
  const lines = length > room ? twoLines(label) : null;
  const along = lines ? Math.max(...lines.map((l) => l.length)) / label.length * length : length;
  const half = along / 2;
  const centre = Math.min(Math.max(innerHeight / 2, top + half), bottom - half);
  // Baseline of the first line: as before (54px left of the axis) when the margin allows,
  // otherwise moved right so the tallest glyph stays inside the left edge.
  const first = Math.max(-54, -marginLeft + TITLE_SIZE + 1);

  return (
    <text
      ref={ref}
      className="mb-ax__label"
      x={0}
      y={0}
      transform={`translate(${first},${Number.isFinite(centre) ? centre : innerHeight / 2}) rotate(-90)`}
      textAnchor="middle"
    >
      {lines ? (
        <>
          <tspan x={0} y={0}>
            {lines[0]}
          </tspan>
          <tspan x={0} y={TITLE_LINE}>
            {lines[1]}
          </tspan>
        </>
      ) : (
        label
      )}
    </text>
  );
}

/** The headroom line drawn inside a chart at a given y (usually y(0)). */
export function HeadroomRule({ y, x1 = 0, x2, label }: { y: number; x1?: number; x2: number; label?: string }) {
  return (
    <g className="mb-hr">
      <line className="mb-hr__line" x1={x1} x2={x2} y1={y} y2={y} />
      {label && (
        <text className="mb-hr__label" x={x2} y={y - 7} textAnchor="end">
          {label}
        </text>
      )}
    </g>
  );
}
