/*
  ChartFrame and PlotSvg: the foundations every chart in the kit stands on.

  <ChartFrame title="Free cash by business day" reading="Cash runs out on day 10."
              height={(w) => w < 560 ? 300 : 360} readout={<span>...</span>}
              exact={{ caption, columns, rows }} note="Modelled for a synthetic institution.">
    {({ width, height, readoutId }) => (
      <PlotSvg width={width} height={height} margin={m} label="Free cash by business day" ...>
        {({ w, h }) => <g>...</g>}
      </PlotSvg>
    )}
  </ChartFrame>

  ChartFrame props
    title       plain-words title (rendered as h3 unless level is 2 or 4)
    reading     one sentence saying what the chart shows
    height      px, or (width) => px; reserved before the first measurement so nothing jumps
    minWidth    below this width the plot keeps this width and scrolls inside its own
                keyboard-focusable region (default 0: the plot always fits)
    controls    the chart's own options (ChartToggle), between the reading and the readout
    readout     the live line above the plot: exact values of the mark under the pointer or
                keyboard focus, rendered with source attributes (aria-live polite)
    exact       accessible equivalent, an "Exact figures" disclosure holding a table
    note        a short line under the plot (conditioning, units)
    children    (frame) => content; frame = { width, height, readoutId, revealed, reduce }

  The frame is never boxed: no border, panel or card. It measures its own width with a
  ResizeObserver and reveals its plot once, the first time a quarter of it is on screen.

  PlotSvg props
    width, height, margin     outer size in px and the plot margins
    label                     accessible name of the plot
    describedBy               id of the readout line
    focusable                 adds tabIndex 0 and keyboard handling (onKeyDown)
    onPointer(x, y, event)    pointer position in plot coordinates (inside the margins)
    onLeave                   pointer left the plot
    reveal                    one-time left-to-right reveal (default true); opacity only
                              under reduced motion
    defs                      extra SVG defs
    children                  ({ w, h }) => SVG content drawn inside the margins
*/
import { motion, useInView, useReducedMotion } from "motion/react";
import { IN_VIEW } from "../ui/Reveal";
import {
  createContext,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from "react";
import { ExactFigures, type ExactTable } from "./ExactFigures";
import { DUR_REVEAL, EASE } from "./theme";

export type Margin = { top: number; right: number; bottom: number; left: number };

export type Frame = {
  width: number;
  height: number;
  readoutId: string;
  revealed: boolean;
  reduce: boolean;
};

type FrameState = { revealed: boolean; reduce: boolean };
const FrameContext = createContext<FrameState>({ revealed: true, reduce: false });

/** Reveal and reduced-motion state of the enclosing frame. */
export function useFrame(): FrameState {
  return useContext(FrameContext);
}

type ChartFrameProps = {
  title: string;
  reading: string;
  level?: 2 | 3 | 4;
  height: number | ((width: number) => number);
  minWidth?: number;
  readout?: ReactNode;
  controls?: ReactNode;
  exact?: ExactTable;
  note?: ReactNode;
  className?: string;
  children: (frame: Frame) => ReactNode;
};

export function ChartFrame({ title, reading, level = 3, height, minWidth = 0, readout, controls, exact, note, className, children }: ChartFrameProps) {
  const id = useId();
  const root = useRef<HTMLElement>(null);
  const plot = useRef<HTMLDivElement>(null);
  const [measured, setMeasured] = useState(0);
  const reduce = useReducedMotion() ?? false;
  const inView = useInView(root, IN_VIEW);
  const revealed = inView || reduce;

  useLayoutEffect(() => {
    const el = plot.current;
    if (!el) return;
    const read = () => setMeasured(Math.floor(el.clientWidth));
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const width = Math.max(measured, minWidth);
  const h = typeof height === "function" ? height(width || 640) : height;
  const scrolls = measured > 0 && minWidth > measured;
  const Heading = (`h${level}` as "h2" | "h3" | "h4");

  return (
    <figure ref={root} className={["mbc", className].filter(Boolean).join(" ")} aria-labelledby={`${id}-t`}>
      <div className="mbc-head">
        <Heading id={`${id}-t`} className="mbc-title">
          {title}
        </Heading>
        <p className="mbc-reading">{reading}</p>
      </div>
      {controls}
      {readout !== undefined && (
        <div className="mbc-readout" id={`${id}-r`} aria-live="polite">
          {readout}
        </div>
      )}
      <div
        ref={plot}
        className={scrolls ? "mbc-plot mbc-plot--scroll" : "mbc-plot"}
        {...(scrolls ? { role: "region", tabIndex: 0, "aria-label": `${title}, scrolls sideways` } : {})}
      >
        <FrameContext.Provider value={{ revealed, reduce }}>
          {measured > 0 ? (
            children({ width, height: h, readoutId: `${id}-r`, revealed, reduce })
          ) : (
            <div className="mbc-reserve" style={{ height: h }} aria-hidden="true" />
          )}
        </FrameContext.Provider>
      </div>
      {note && <p className="mbc-note">{note}</p>}
      {exact && <ExactFigures {...exact} />}
    </figure>
  );
}

type PlotSvgProps = {
  width: number;
  height: number;
  margin: Margin;
  label: string;
  describedBy?: string;
  focusable?: boolean;
  onKeyDown?: (event: KeyboardEvent<SVGSVGElement>) => void;
  onPointer?: (x: number, y: number, event: PointerEvent<SVGSVGElement>) => void;
  onLeave?: () => void;
  onBlur?: () => void;
  reveal?: boolean;
  defs?: ReactNode;
  className?: string;
  children: (inner: { w: number; h: number }) => ReactNode;
};

export function PlotSvg({
  width,
  height,
  margin,
  label,
  describedBy,
  focusable = false,
  onKeyDown,
  onPointer,
  onLeave,
  onBlur,
  reveal = true,
  defs,
  className,
  children,
}: PlotSvgProps) {
  const clip = useId().replace(/:/g, "");
  const { revealed, reduce } = useFrame();
  const w = Math.max(10, width - margin.left - margin.right);
  const h = Math.max(10, height - margin.top - margin.bottom);
  const move = onPointer
    ? (event: PointerEvent<SVGSVGElement>) => {
        const box = event.currentTarget.getBoundingClientRect();
        onPointer(event.clientX - box.left - margin.left, event.clientY - box.top - margin.top, event);
      }
    : undefined;

  const body = children({ w, h });

  return (
    <svg
      className={["mbc-svg", className].filter(Boolean).join(" ")}
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role={focusable ? "group" : "img"}
      aria-label={label}
      aria-describedby={describedBy}
      tabIndex={focusable ? 0 : undefined}
      onKeyDown={onKeyDown}
      onPointerMove={move}
      onPointerDown={move}
      onPointerLeave={onLeave}
      onBlur={onBlur}
    >
      <defs>
        {reveal && !reduce && (
          <clipPath id={`${clip}-reveal`}>
            <motion.rect
              x={0}
              y={0}
              width={width}
              height={height}
              style={{ originX: 0 }}
              initial={{ scaleX: 0 }}
              animate={{ scaleX: revealed ? 1 : 0 }}
              transition={{ duration: DUR_REVEAL, ease: EASE }}
            />
          </clipPath>
        )}
        {defs}
      </defs>
      {reveal ? (
        reduce ? (
          <motion.g
            transform={`translate(${margin.left},${margin.top})`}
            initial={{ opacity: 0 }}
            animate={{ opacity: revealed ? 1 : 0 }}
            transition={{ duration: 0.2 }}
          >
            {body}
          </motion.g>
        ) : (
          <g clipPath={`url(#${clip}-reveal)`}>
            <g transform={`translate(${margin.left},${margin.top})`}>{body}</g>
          </g>
        )
      ) : (
        <g transform={`translate(${margin.left},${margin.top})`}>{body}</g>
      )}
    </svg>
  );
}
