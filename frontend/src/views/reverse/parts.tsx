/*
  Small parts shared inside the reverse stress view.
    OutcomeSwatch  one search result as a small square, drawn exactly as the map draws it
    OutOf          "53 of 192" for a count figure, carrying its source attributes
    Para           a dataset sentence with its {name} figures rendered through Num
    SeverityStrip  where one severity sits on the searched range, beside the policy median
*/
import { useId } from "react";
import type { Figure } from "../../data/core";
import type { Paragraph } from "../../data/reverse";
import { Num, formatOutOf, formatSeverity, sourceAttrs } from "../../ui";
import { stepOf, type Kind } from "./model";

/** A result square in the map's own treatment: ramp step, flat bar, ring and point, hatch or dashed outline. */
export function OutcomeSwatch({ kind, severity, size = 14 }: { kind: Kind; severity?: Figure; size?: number }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, "");
  const s = size;
  const step = kind === "failure_found" && severity?.value != null ? stepOf(severity.value) : 4;
  let mark;
  switch (kind) {
    case "failure_found":
      mark = <rect className={`mbc-bm-fill is-step-${step}`} width={s} height={s} rx={2} />;
      break;
    case "flat_path_failure":
      mark = (
        <>
          <rect className="mbc-bm-fill is-flat" width={s} height={s} rx={2} />
          <line className="mbc-bm-flatbar" x1={s * 0.26} x2={s * 0.74} y1={s / 2} y2={s / 2} />
        </>
      );
      break;
    case "numerical_only":
      mark = (
        <>
          <rect className="mbc-bm-neg" x={1} y={1} width={s - 2} height={s - 2} rx={2} />
          <circle className="mbc-bm-negdot" cx={s / 2} cy={s / 2} r={Math.max(1.6, s * 0.12)} />
        </>
      );
      break;
    case "unconverged":
      mark = (
        <>
          <defs>
            <pattern id={`h${id}`} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" x2="0" y1="0" y2="4" className="reverse-hatch" />
            </pattern>
          </defs>
          <rect className="mbc-bm-unsettled" width={s} height={s} rx={2} />
          <rect width={s} height={s} rx={2} fill={`url(#h${id})`} />
        </>
      );
      break;
    case "no_failure_found":
      mark = <rect className="mbc-bm-fill is-step-5" width={s} height={s} rx={2} />;
      break;
    default:
      mark = <rect className="mbc-bm-none" x={0.75} y={0.75} width={s - 1.5} height={s - 1.5} rx={2} />;
  }
  return (
    <svg className="reverse-swatch" width={s} height={s} viewBox={`0 0 ${s} ${s}`} aria-hidden="true" focusable="false">
      {mark}
    </svg>
  );
}

/** A count figure shown as "events of trials", for example "53 of 192". */
export function OutOf({ figure, noun }: { figure: Figure; noun?: string }) {
  if (figure.events === undefined || figure.trials === undefined || figure.status !== "computed") {
    return (
      <>
        <Num figure={figure} />
        {noun ? ` ${noun}` : ""}
      </>
    );
  }
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure, "count")}>
      <span className="mb-n__value">{formatOutOf(figure.events, figure.trials)}</span>
      {noun ? ` ${noun}` : ""}
    </span>
  );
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

/**
  The searched range as a short rule from zero to its edge, with this point's severity marked in
  ember and the policy median as a bone tick. Gives one severity figure its context.
*/
export function SeverityStrip({ value, median, radius, label }: { value: Figure; median?: Figure; radius: Figure; label: string }) {
  const max = radius.value ?? 8;
  const at = (v: number) => `${Math.max(0, Math.min(1, v / max)) * 100}%`;
  const v = value.value;
  const m = median?.status === "computed" ? median.value : null;
  return (
    <div className="reverse-strip" role="img" aria-label={label}>
      <div className="reverse-strip__rail">
        {m !== null && median && (
          <span className="reverse-strip__median" style={{ left: at(m) }} {...sourceAttrs(median)}>
            <span className="reverse-strip__mlabel">median</span>
          </span>
        )}
        {v !== null && <span className={`reverse-strip__point${value.status === "unconverged" ? " is-unsettled" : ""}`} style={{ left: at(v) }} {...sourceAttrs(value)} />}
      </div>
      <div className="reverse-strip__ends" aria-hidden="true">
        <span className="mb-figure">0</span>
        <span>
          searched up to <span className="mb-figure" {...sourceAttrs(radius)}>{formatSeverity(max, 0)}</span>
        </span>
      </div>
    </div>
  );
}
