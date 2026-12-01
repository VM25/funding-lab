/*
  ChartFrame: the wrapper every chart uses. Measures its container with ResizeObserver,
  shows a text title and a one-sentence reading, draws the SVG at the measured width and
  offers the data as a table behind a toggle.

  <ChartFrame title="Failure incidence by policy" reading="Buffer policies fail least."
              height={(w) => Math.max(220, w * 0.4)} minWidth={520}
              table={<DataTable ... hideCaption />}>
    {({ innerWidth, innerHeight, margin }) => <g>...</g>}
  </ChartFrame>

  Props
    title        chart title (required, rendered as h3 unless level={2|4})
    reading      one sentence saying what the chart shows (required)
    height       number or (width) => number, total SVG height in px (default 320)
    margin       { top, right, bottom, left } in px, or (width) => margins; children draw inside
                 the translated group
    minWidth     below this container width the chart keeps this width and scrolls inside a
                 keyboard-focusable region (default 0: always fits)
    table        accessible equivalent (usually a DataTable with hideCaption); toggled by a button
    keys         optional row of direct state keys shown above the plot (ReactNode)
    level        heading level for the title (default 3)
    children     (dims) => SVG content; dims = { width, height, innerWidth, innerHeight, margin }
*/
import { createContext, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";

export type Margin = { top: number; right: number; bottom: number; left: number };
export type Dims = { width: number; height: number; innerWidth: number; innerHeight: number; margin: Margin };

const DEFAULT_MARGIN: Margin = { top: 16, right: 24, bottom: 48, left: 56 };

/** The frame's dimensions, for parts (such as the axes) that must stay inside the SVG. */
export const ChartDimsContext = createContext<Dims | null>(null);

type ChartFrameProps = {
  title: string;
  reading: string;
  height?: number | ((width: number) => number);
  margin?: Partial<Margin> | ((width: number) => Partial<Margin>);
  minWidth?: number;
  table?: ReactNode;
  keys?: ReactNode;
  level?: 2 | 3 | 4;
  children: (dims: Dims) => ReactNode;
};

export function ChartFrame({
  title,
  reading,
  height = 320,
  margin: marginIn,
  minWidth = 0,
  table,
  keys,
  level = 3,
  children,
}: ChartFrameProps) {
  const id = useId();
  const outer = useRef<HTMLDivElement>(null);
  const [measured, setMeasured] = useState(0);
  const [showTable, setShowTable] = useState(false);

  useLayoutEffect(() => {
    const el = outer.current;
    if (!el) return;
    setMeasured(el.clientWidth);
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0]?.contentRect.width ?? 0);
      setMeasured((prev) => (prev === w ? prev : w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const width = Math.max(measured, minWidth);
  const scrolls = measured > 0 && measured < minWidth;
  const h = typeof height === "function" ? height(width || 600) : height;
  const margin = { ...DEFAULT_MARGIN, ...(typeof marginIn === "function" ? marginIn(width || 600) : marginIn) };
  const dims: Dims = {
    width,
    height: h,
    margin,
    innerWidth: Math.max(0, width - margin.left - margin.right),
    innerHeight: Math.max(0, h - margin.top - margin.bottom),
  };
  const Heading = `h${level}` as "h2" | "h3" | "h4";

  return (
    <figure className="mb-chart" aria-labelledby={`${id}-t`}>
      <Heading id={`${id}-t`} className="mb-chart__title">
        {title}
      </Heading>
      <p id={`${id}-r`} className="mb-chart__reading">
        {reading}
      </p>
      {keys && <div className="mb-chart__keys">{keys}</div>}
      <div ref={outer} className="mb-chart__measure">
        <div
          className="mb-chart__scroll"
          role={scrolls ? "region" : undefined}
          aria-label={scrolls ? `${title}, scrollable` : undefined}
          tabIndex={scrolls ? 0 : undefined}
        >
          <svg
            className="mb-chart__svg"
            width={width || "100%"}
            height={h}
            viewBox={width ? `0 0 ${width} ${h}` : undefined}
            role="img"
            aria-labelledby={`${id}-t ${id}-r`}
          >
            {width > 0 && (
              <ChartDimsContext.Provider value={dims}>
                <g transform={`translate(${margin.left},${margin.top})`}>{children(dims)}</g>
              </ChartDimsContext.Provider>
            )}
          </svg>
        </div>
      </div>
      {table && (
        <div className="mb-chart__table">
          <button
            type="button"
            className="mb-button mb-press"
            aria-expanded={showTable}
            aria-controls={`${id}-d`}
            onClick={() => setShowTable((v) => !v)}
          >
            {showTable ? "Hide data table" : "Show data table"}
          </button>
          <div id={`${id}-d`} className="mb-chart__tablebody" hidden={!showTable}>
            {table}
          </div>
        </div>
      )}
    </figure>
  );
}
