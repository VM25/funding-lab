/*
  Small shared marks.
  <PolicyMarker policy="buffer" x={10} y={20} size={9} />   marker shape and colour per policy
  <PolicyKey policy="buffer" />                              inline HTML key: marker plus label
  <StateKeys states={["free", "pledged", "owed", "fail", "none"]} />   direct state keys
*/
import type { PolicyKey, ResourceState } from "../ui/labels";
import { STATE_LABEL, policyLabel } from "../ui/labels";
import { Swatch } from "../ui/Swatch";
import { POLICY_STYLE, type MarkerShape } from "./series";

export function MarkerPath({ shape, x, y, size = 9, color }: { shape: MarkerShape; x: number; y: number; size?: number; color: string }) {
  const r = size / 2;
  switch (shape) {
    case "circle":
      return <circle cx={x} cy={y} r={r} fill={color} />;
    case "ring":
      return <circle cx={x} cy={y} r={r - 1} fill="var(--ground)" stroke={color} strokeWidth={2.4} />;
    case "square":
      return <rect x={x - r * 0.9} y={y - r * 0.9} width={r * 1.8} height={r * 1.8} fill={color} />;
    case "diamond":
      return <path d={`M${x} ${y - r * 1.25} L${x + r * 1.25} ${y} L${x} ${y + r * 1.25} L${x - r * 1.25} ${y} Z`} fill={color} />;
    case "triangle":
      return <path d={`M${x} ${y - r * 1.2} L${x + r * 1.2} ${y + r * 0.9} L${x - r * 1.2} ${y + r * 0.9} Z`} fill={color} />;
  }
}

export function PolicyMarker({ policy, x, y, size = 9 }: { policy: PolicyKey; x: number; y: number; size?: number }) {
  const s = POLICY_STYLE[policy];
  return <MarkerPath shape={s.marker} x={x} y={y} size={size} color={s.color} />;
}

export function PolicyKey({ policy, line = false }: { policy: PolicyKey; line?: boolean }) {
  const s = POLICY_STYLE[policy];
  return (
    <span className="mb-key">
      <svg width={line ? 30 : 14} height={14} aria-hidden="true" focusable="false">
        {line && <line x1={0} x2={30} y1={7} y2={7} stroke={s.color} strokeWidth={2.5} strokeDasharray={s.dash} />}
        <MarkerPath shape={s.marker} x={line ? 15 : 7} y={7} size={9} color={s.color} />
      </svg>
      {policyLabel(policy)}
    </span>
  );
}

export function StateKeys({ states, labels }: { states: ResourceState[]; labels?: Partial<Record<ResourceState, string>> }) {
  return (
    <span className="mb-keys">
      {states.map((s) => (
        <span key={s} className="mb-key">
          <Swatch state={s} />
          {labels?.[s] ?? STATE_LABEL[s]}
        </span>
      ))}
    </span>
  );
}
