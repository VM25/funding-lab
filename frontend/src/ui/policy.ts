/*
  Series styles for the five decision policies. Policies are told apart by dash, marker and a
  direct label, with emphasis: the selected policy in full ink, the others receded. Never by hue.

  POLICY_DASH[policy]     CSS value for stroke-dasharray (a token from tokens.css)
  POLICY_MARKER[policy]   "circle" | "square" | "diamond" | "triangle" | "ring"
  policyStroke(policy, selected)  style object for an SVG <path>:
    <path d={d} fill="none" style={policyStroke("waterfall", true)} />
  markerPath(shape, x, y, r)      SVG path for a marker centred on x, y (ring is drawn unfilled)
*/
import type { CSSProperties } from "react";
import type { PolicyKey } from "./labels";

export type MarkerShape = "circle" | "square" | "diamond" | "triangle" | "ring";

export const POLICY_DASH: Record<PolicyKey, string> = {
  "never-sells": "var(--dash-never-sells)",
  waterfall: "var(--dash-waterfall)",
  buffer: "var(--dash-buffer)",
  "borrowed-buffer": "var(--dash-borrowed-buffer)",
  optimising: "var(--dash-optimising)",
};

export const POLICY_MARKER: Record<PolicyKey, MarkerShape> = {
  "never-sells": "circle",
  waterfall: "square",
  buffer: "diamond",
  "borrowed-buffer": "triangle",
  optimising: "ring",
};

export function policyStroke(policy: PolicyKey, selected: boolean): CSSProperties {
  return {
    stroke: selected ? "var(--series-on)" : "var(--series-off)",
    strokeWidth: selected ? "var(--series-width-on)" : "var(--series-width)",
    strokeDasharray: POLICY_DASH[policy],
    strokeLinejoin: "round",
    strokeLinecap: "butt",
    transition: "stroke 200ms cubic-bezier(0.23, 1, 0.32, 1)",
  };
}

/** Marker outline as an SVG path, centred on (x, y) with half-size r. */
export function markerPath(shape: MarkerShape, x: number, y: number, r = 4.5): string {
  switch (shape) {
    case "square":
      return `M${x - r * 0.85},${y - r * 0.85}h${r * 1.7}v${r * 1.7}h${-r * 1.7}Z`;
    case "diamond":
      return `M${x},${y - r * 1.15}L${x + r * 1.15},${y}L${x},${y + r * 1.15}L${x - r * 1.15},${y}Z`;
    case "triangle":
      return `M${x},${y - r * 1.1}L${x + r * 1.05},${y + r * 0.8}L${x - r * 1.05},${y + r * 0.8}Z`;
    case "circle":
    case "ring":
      return `M${x - r},${y}a${r},${r} 0 1,0 ${r * 2},0a${r},${r} 0 1,0 ${-r * 2},0`;
  }
}
