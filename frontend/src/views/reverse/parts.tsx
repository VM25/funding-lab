/*
  Small parts shared inside the reverse stress view:
    severityColour   the shared heat-grid ramp (darker vermilion = a smaller failing shock)
    Mark             one result drawn as a square, with a distinct treatment per outcome
    MarkKeys         the key naming every treatment in words
    OutOf            "23 of 192" for a count figure, carrying its source attributes
    Para             a dataset sentence with its {name} figures rendered through Num
*/
import type { CSSProperties, ReactNode } from "react";
import type { Figure } from "../../data/core";
import type { Paragraph } from "../../data/reverse";
import { Num, formatOutOf, formatSeverity, sourceAttrs } from "../../ui";
import type { CellKind } from "./model";

/* Same ramp as the shared heat grid (tokens --severity-dark to --severity-light), so severity
   reads the same across views. A colour-mix fill, since tokens cannot enter a d3 colour scale. */
function severityFill(t: number): string {
  const p = Math.round(Math.min(1, Math.max(0, t)) * 1000) / 10;
  return `color-mix(in srgb, var(--severity-dark), var(--severity-light) ${p}%)`;
}

export type Ramp = { colour: (v: number) => string; light: (v: number) => boolean; lo: number; hi: number };

export function makeRamp(lo: number, hi: number): Ramp {
  const t = (v: number) => (hi > lo ? (v - lo) / (hi - lo) : 0);
  return { colour: (v) => severityFill(t(v)), light: (v) => t(v) < 0.55, lo, hi };
}

export const KIND_LABEL: Record<CellKind, string> = {
  severity: "Least severe failing shock found",
  flat: "Fails with no market shock",
  negligible: "Negligible failure only, below one US dollar",
  unconverged: "Search did not settle",
  "none-found": "No failure found within the searched range",
  "not-computed": "Not computed",
};

type MarkProps = {
  kind: CellKind;
  ramp?: Ramp;
  figure?: Figure;
  size?: number;
  /** Fill the parent instead of a fixed size. */
  fill?: boolean;
  className?: string;
};

/** A result as a square. Severity carries a ramp colour; every other outcome has its own pattern. */
export function Mark({ kind, ramp, figure, size = 14, fill = false, className }: MarkProps) {
  const v = figure?.value ?? null;
  const style: CSSProperties = fill ? {} : { width: size, height: size };
  if (kind === "severity" && ramp && v !== null) style.background = ramp.colour(v);
  return (
    <span className={`reverse-mark reverse-mark--${kind}${className ? ` ${className}` : ""}`} style={style} aria-hidden="true">
      {kind === "flat" && (
        <svg width="100%" height="100%" focusable="false">
          <rect width="100%" height="100%" fill="url(#mb-fail-flat)" />
        </svg>
      )}
      {kind === "unconverged" && (
        <svg width="100%" height="100%" focusable="false">
          <rect width="100%" height="100%" fill="url(#mb-hatch-none)" />
        </svg>
      )}
    </span>
  );
}

export function MarkKeys({ ramp, lo, hi, kinds, extra }: { ramp?: Ramp; lo?: Figure; hi?: Figure; kinds: CellKind[]; extra?: ReactNode }) {
  return (
    <ul className="reverse-keys">
      {kinds.map((k) =>
        k === "severity" && ramp && lo && hi ? (
          <li key={k} className="reverse-keys__item">
            <span className="reverse-keys__ramp" aria-hidden="true">
              {[0, 1, 2, 3].map((i) => (
                <span key={i} style={{ background: ramp.colour(ramp.lo + ((ramp.hi - ramp.lo) * i) / 3) }} />
              ))}
            </span>
            <span>
              {KIND_LABEL.severity}, severity <Num figure={lo} /> to <Num figure={hi} />; darker is a smaller shock
            </span>
          </li>
        ) : k === "severity" ? null : (
          <li key={k} className="reverse-keys__item">
            <Mark kind={k} />
            <span>{KIND_LABEL[k]}</span>
          </li>
        ),
      )}
      {extra}
    </ul>
  );
}

/** A count figure shown as "events of trials", for example "53 of 192". */
export function OutOf({ figure }: { figure: Figure }) {
  if (figure.events === undefined || figure.trials === undefined || figure.status !== "computed") return <Num figure={figure} />;
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure)}>
      <span className="mb-n__value">{formatOutOf(figure.events, figure.trials)}</span>
    </span>
  );
}

/** Severity with one decimal, for the cells of the map. */
export function shortSeverity(figure: Figure | undefined): string {
  return figure?.value != null ? formatSeverity(figure.value, 1) : "";
}

/** A dataset sentence; each {name} is replaced by its figure through Num. */
export function Para({ paragraph, className, inline = false }: { paragraph: Paragraph; className?: string; inline?: boolean }) {
  const parts = paragraph.text.split(/\{(\w+)\}/);
  const Tag = inline ? "span" : "p";
  return (
    <Tag className={className}>
      {parts.map((part, i) => {
        if (i % 2 === 0) return part;
        const figure = paragraph.figures[part];
        if (!figure) return null;
        return <Num key={i} figure={figure} bare={figure.unit === "days"} digits={figure.unit === "share" ? 1 : undefined} />;
      })}
    </Tag>
  );
}
