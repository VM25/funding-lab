/*
  Series styles for the five decision policies, defined once and reused by every chart.
  Each policy differs by hue, line dash and marker, so no policy is told apart by colour alone.

  POLICY_STYLE[policy] -> { color (CSS var), dash (stroke-dasharray), marker }
  Use <PolicyMarker policy x y /> from marks.tsx to draw the marker.
*/
import type { PolicyKey } from "../ui/labels";

export type MarkerShape = "circle" | "square" | "diamond" | "triangle" | "ring";

export type SeriesStyle = {
  color: string;
  dash: string;
  marker: MarkerShape;
};

export const POLICY_STYLE: Record<PolicyKey, SeriesStyle> = {
  "never-sells": { color: "var(--policy-never)", dash: "none", marker: "circle" },
  waterfall: { color: "var(--policy-waterfall)", dash: "9 4", marker: "square" },
  buffer: { color: "var(--policy-buffer)", dash: "3 3", marker: "diamond" },
  "borrowed-buffer": { color: "var(--policy-borrowed)", dash: "9 3 2 3", marker: "triangle" },
  optimising: { color: "var(--policy-optimising)", dash: "14 6", marker: "ring" },
};

/** State fills for SVG marks. Patterns are defined once in ChartDefs. */
export const STATE_FILL = {
  free: "var(--state-free)",
  pledged: "url(#mb-hatch-pledged)",
  owed: "var(--state-owed)",
  fail: "var(--state-fail)",
  failFlat: "url(#mb-fail-flat)",
  none: "none",
} as const;
