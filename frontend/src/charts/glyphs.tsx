/*
  Shared marks.

  <Marker shape="diamond" x y size={9} filled />        policy marker (circle, square, diamond,
                                                         triangle, ring: always unfilled)
  const hatch = useHatch();  <HatchDefs ids={hatch} />  patterns, used as fill={`url(#${hatch.pledged})`}
      pledged    bone diagonal hatching: collateral pledged or encumbered (never colour alone)
      shortfall  ember diagonal hatching: the unmet part of a missed payment
  <HSpan x0 x1 y />                                     horizontal interval segment that morphs
                                                         by transform (200ms, instant under
                                                         reduced motion)
  <PolicySwatch policy />                               inline SVG of a policy's line and marker,
                                                         for direct labels in HTML
*/
import { motion } from "motion/react";
import { useId } from "react";
import { useFrame } from "./ChartFrame";
import { DUR_STATE, EASE, policyStyle, type MarkerShape } from "./theme";

export function markerPath(shape: MarkerShape, size: number): string {
  const r = size / 2;
  switch (shape) {
    case "square":
      return `M${-r * 0.86},${-r * 0.86}H${r * 0.86}V${r * 0.86}H${-r * 0.86}Z`;
    case "diamond":
      return `M0,${-r * 1.15}L${r * 1.15},0L0,${r * 1.15}L${-r * 1.15},0Z`;
    case "triangle":
      return `M0,${-r * 1.1}L${r * 1.05},${r * 0.8}L${-r * 1.05},${r * 0.8}Z`;
    default:
      return `M${r},0A${r},${r} 0 1,1 ${-r},0A${r},${r} 0 1,1 ${r},0Z`;
  }
}

type MarkerProps = {
  shape: MarkerShape;
  x: number;
  y: number;
  size?: number;
  filled?: boolean;
  className?: string;
  stroke?: string;
  fill?: string;
};

export function Marker({ shape, x, y, size = 9, filled: filledIn = true, className, stroke, fill }: MarkerProps) {
  // The ring (optimising policy) is always drawn unfilled, whatever the caller asks.
  const filled = shape === "ring" ? false : filledIn;
  return (
    <path
      className={["mbc-marker", className].filter(Boolean).join(" ")}
      d={markerPath(shape, size)}
      transform={`translate(${x},${y})`}
      fill={filled ? (fill ?? "currentColor") : "var(--bg)"}
      stroke={stroke ?? "currentColor"}
      strokeWidth={filled ? 0 : 2}
    />
  );
}

export type HatchIds = { pledged: string; shortfall: string; faint: string };

export function useHatch(): HatchIds {
  const id = useId().replace(/:/g, "");
  return { pledged: `${id}-pledged`, shortfall: `${id}-shortfall`, faint: `${id}-faint` };
}

export function HatchDefs({ ids }: { ids: HatchIds }) {
  return (
    <>
      <pattern id={ids.pledged} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="6" height="6" className="mbc-hatch-ground" />
        <line x1="0" y1="0" x2="0" y2="6" className="mbc-hatch-line" />
      </pattern>
      <pattern id={ids.shortfall} width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="2.2" height="5" className="mbc-hatch-ember" />
      </pattern>
      <pattern id={ids.faint} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
        <line x1="0" y1="0" x2="0" y2="6" className="mbc-hatch-faint" />
      </pattern>
    </>
  );
}

type HSpanProps = {
  x0: number;
  x1: number;
  y: number;
  className?: string;
  dash?: string;
};

/** A horizontal segment that morphs by transform when its ends change. */
export function HSpan({ x0, x1, y, className, dash }: HSpanProps) {
  const { reduce } = useFrame();
  const lo = Math.min(x0, x1);
  const len = Math.max(0.001, Math.abs(x1 - x0));
  return (
    <motion.line
      className={className}
      x1={0}
      x2={1}
      y1={0}
      y2={0}
      vectorEffect="non-scaling-stroke"
      strokeDasharray={dash}
      style={{ originX: 0, originY: 0 }}
      initial={false}
      animate={{ x: lo, y, scaleX: len }}
      transition={{ duration: reduce ? 0 : DUR_STATE, ease: EASE }}
    />
  );
}

/** A policy's line pattern and marker as a small inline glyph for HTML labels. */
export function PolicySwatch({ policy, muted = false }: { policy: string; muted?: boolean }) {
  const s = policyStyle(policy);
  return (
    <svg className={muted ? "mbc-swatch is-muted" : "mbc-swatch"} width="30" height="12" viewBox="0 0 30 12" aria-hidden="true">
      <line x1="1" x2="29" y1="6" y2="6" strokeDasharray={s.dash === "none" ? undefined : s.dash} />
      <path d={markerPath(s.shape, 7)} transform="translate(15,6)" className={s.shape === "ring" ? "is-ring" : undefined} />
    </svg>
  );
}
