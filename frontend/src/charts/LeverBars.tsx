/*
  LeverBars: how each contract term, changed alone, moves the share of trials with a missed
  payment against the reference terms. Each row is an arrow from the reference share (a bone
  tick) to the share under the changed term (the arrowhead), so direction and size read at a
  glance:
    ember arrow      more failures, interval of the change above zero
    bone arrow       fewer failures, interval below zero
    dashed, muted    interval contains zero: not distinguishable
    a dot            no change on any paired trial
  The changed term's own 95% interval is a faint span behind the arrowhead. A square-root
  scale (default) keeps changes near zero readable next to the largest ones, and says so on
  the axis.

  import { LeverBars } from "../../charts";

  <LeverBars
    title="What each contract term does to failure"
    reading="Putting all repo overnight raises failure to nearly every trial; term repo lowers failure."
    rows={terms.map((t) => ({ key: t.key, label: t.label, reference: t.reference_incidence,
      variant: t.variant_incidence, change: t.change, sublabel: t.every_trial ? undefined : "targeted sample" }))}
    order="change" scaleControl />

  Props
    title, reading, note, level   as ChartFrame
    rows          { key, label, reference: Figure, variant: Figure, change?: Figure (pp, with
                  interval), sublabel? }[]; reference and variant are shares
    order         "fixed" (default) | "change" (largest rise first)
    scale         "sqrt" (default) | "linear" | "log"; scaleControl shows the switch
    referenceLabel  words for the reference rule (default "Reference terms"), drawn when every
                  row shares one reference value
    selectedKey, onSelect

  At 375px labels sit above each arrow and the change text under it.
*/
import { motion } from "motion/react";
import { useState, type KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { sourceAttrs } from "../ui/Num";
import { AxisX } from "./Axis";
import { ChartFrame, PlotSvg, useFrame } from "./ChartFrame";
import { crossesZero } from "./Dumbbell";
import { stepKey, textWidth, useActive, wrapText } from "./interaction";
import { HSpan } from "./glyphs";
import { ChartNum, rangeText, valueText } from "./num";
import { scaleWords, shareScale, type ScaleKind } from "./scales";
import { ChartToggle } from "./Toggle";
import { DUR_STATE, EASE, pctTick } from "./theme";

/** `economic`: the share with the term changed, counting only economically significant failures. */
export type LeverRow = { key: string; label: string; reference: Figure; variant: Figure; economic?: Figure; change?: Figure; sublabel?: string };

type LeverBarsProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: LeverRow[];
  order?: "fixed" | "change";
  scale?: ScaleKind;
  scaleControl?: boolean;
  referenceLabel?: string;
  selectedKey?: string;
  onSelect?: (key: string) => void;
};

const share = (f: Figure) => (f.status === "computed" && f.value !== null ? f.value : f.status === "no_failure_observed" ? 0 : null);

type Direction = "up" | "down" | "flat" | "same" | "none";

function direction(r: LeverRow): Direction {
  const a = share(r.reference);
  const b = share(r.variant);
  if (a === null || b === null) return "none";
  const c = r.change;
  if (c && c.value === 0 && c.lower === 0 && c.upper === 0) return "same";
  if (c && crossesZero(c)) return "flat";
  if (b > a) return "up";
  if (b < a) return "down";
  return "same";
}

export function LeverBars({ title, reading, note, level, rows: rowsIn, order = "fixed", scale = "sqrt", scaleControl = false, referenceLabel = "Reference terms", selectedKey, onSelect }: LeverBarsProps) {
  const [kind, setKind] = useState<ScaleKind>(scale);
  const rows = order === "change" ? [...rowsIn].sort((a, b) => (share(b.variant) ?? 0) - (share(b.reference) ?? 0) - ((share(a.variant) ?? 0) - (share(a.reference) ?? 0))) : rowsIn;
  const [active, setActive] = useActive(rows.length);
  const row = rows[active ?? Math.max(0, rows.findIndex((r) => r.key === selectedKey))];
  const refs = new Set(rows.map((r) => r.reference.value));
  const shared = refs.size === 1 ? rows[0]?.reference : undefined;

  const readout = row ? (
    <>
      <strong>{row.label}</strong>
      <span>
        Reference <ChartNum figure={row.reference} />
      </span>
      <span className={direction(row) === "up" ? "is-ember" : undefined}>
        With this term <ChartNum figure={row.variant} />
      </span>
      {row.economic && row.economic.value !== null && (
        <span>
          Excluding negligible failures <ChartNum figure={row.economic} />
        </span>
      )}
      {row.change && (
        <span className={direction(row) === "up" ? "is-ember" : undefined}>
          Change <ChartNum figure={row.change} />
          {row.change.lower !== undefined && <span {...sourceAttrs(row.change, "interval")}> (95% interval {rangeText(row.change)})</span>}
        </span>
      )}
      {direction(row) === "flat" && <span className="mbc-readout__hint">Not distinguishable from the reference</span>}
      {direction(row) === "same" && <span className="mbc-readout__hint">No change on any paired trial</span>}
      {row.sublabel && <span className="mbc-readout__hint">{row.sublabel}</span>}
    </>
  ) : null;

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if ((e.key === "Enter" || e.key === " ") && onSelect && active !== null) {
      e.preventDefault();
      onSelect(rows[active].key);
      return;
    }
    const next = stepKey(e, active, rows.length, { vertical: true });
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      controls={
        scaleControl ? (
          <ChartToggle
            label="Scale"
            value={kind}
            onChange={setKind}
            options={[
              { value: "sqrt", label: "Square root" },
              { value: "linear", label: "Linear" },
              { value: "log", label: "Log" },
            ]}
          />
        ) : undefined
      }
      height={(w) => rows.length * (w < 560 ? 62 : 40) + 90}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Contract term" },
          { key: "reference", header: "Reference", align: "right", num: { interval: true } },
          { key: "variant", header: "With the term", align: "right", num: { interval: true } },
          ...(rows.some((r) => r.economic) ? [{ key: "economic", header: "With the term, excluding negligible failures", align: "right" as const, num: { interval: true } }] : []),
          { key: "change", header: "Change", align: "right", num: { interval: true } },
        ],
        rows: rows.map((r) => ({ label: r.sublabel ? `${r.label} (${r.sublabel})` : r.label, reference: r.reference, variant: r.variant, economic: r.economic ?? null, change: r.change ?? null })),
      }}
    >
      {({ width, readoutId }) => {
        const narrow = width < 560;
        const labelW = narrow ? 0 : Math.min(width * 0.42, Math.max(...rows.map((r) => textWidth(r.sublabel ? `${r.label} ${r.sublabel}` : r.label, 13))) + 30);
        // A label longer than its column wraps onto further lines instead of running into the plot.
        const lines = narrow ? [] : rows.map((r) => labelLines(r, labelW - 24));
        const rowH = narrow ? 78 : Math.max(40, ...lines.map((l) => l.length * 16 + 12));
        const margin = { top: shared ? 30 : 12, right: narrow ? 12 : 104, bottom: 52, left: labelW };
        const height = rows.length * rowH + margin.top + margin.bottom;
        const plotW = width - margin.left - margin.right;
        const vals = rows.flatMap((r) => [share(r.reference), share(r.variant), r.variant.upper]).filter((v): v is number => v !== null && v !== undefined);
        const positive = vals.filter((v) => v > 0);
        const sc = shareScale(kind, Math.max(...vals, 1e-4), plotW, positive.length ? Math.min(...positive) : 0);
        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label={`${title}. Up and down arrows move between terms.`}
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(_, py) => setActive(Math.floor(py / rowH))}
            onLeave={() => setActive(null)}
          >
            {({ w, h }) => (
              <>
                <AxisX scale={sc.x} ticks={sc.ticks} y={h} width={w} format={(v) => (sc.kind === "log" && v === 0 ? "0" : pctTick(v))} title={`Share of trials with a missed payment, %${scaleWords(sc.kind)}`} grid gridTo={0} />
                {shared && share(shared) !== null && (
                  <g {...sourceAttrs(shared)}>
                    {narrow ? (
                      // Stacked rows put labels above each bar, so the reference marks each bar
                      // instead of running through the labels and values.
                      rows.map((r, i) => (
                        <line key={r.key} className="mbc-ref" x1={sc.x(share(shared) as number)} x2={sc.x(share(shared) as number)} y1={i * rowH + NARROW_CY - 8} y2={i * rowH + NARROW_CY + 8} />
                      ))
                    ) : (
                      <line className="mbc-ref" x1={sc.x(share(shared) as number)} x2={sc.x(share(shared) as number)} y1={-8} y2={h} />
                    )}
                    <text className="mbc-annot" x={sc.x(share(shared) as number)} y={-14} textAnchor={sc.x(share(shared) as number) > w / 2 ? "end" : "start"}>
                      {referenceLabel} {valueText(shared, share(shared) as number)}
                    </text>
                  </g>
                )}
                {rows.map((r, i) => (
                  <Lever key={r.key} r={r} i={i} rowH={rowH} x={sc.x} narrow={narrow} labelW={labelW} lines={lines[i]} width={width} w={w} emph={!selectedKey || selectedKey === r.key} hot={active === i} onSelect={onSelect} />
                ))}
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

type LeverProps = {
  r: LeverRow;
  i: number;
  rowH: number;
  x: (v: number) => number;
  narrow: boolean;
  labelW: number;
  lines?: LabelLine[];
  width: number;
  w: number;
  emph: boolean;
  hot: boolean;
  onSelect?: (key: string) => void;
};

function Lever({ r, i, rowH, x, narrow, labelW, lines, width, w, emph, hot, onSelect }: LeverProps) {
  const { reduce } = useFrame();
  const tr = { duration: reduce ? 0 : DUR_STATE, ease: EASE };
  const a = share(r.reference);
  const b = share(r.variant);
  const dir = direction(r);
  const cy = narrow ? NARROW_CY : rowH / 2;
  const tone = dir === "up" ? "is-up" : dir === "down" ? "is-down" : "is-flat";
  const changeText = r.change && r.change.value !== null ? valueText(r.change, r.change.value) : "";
  return (
    <motion.g initial={false} animate={{ y: i * rowH }} transition={tr} style={{ cursor: onSelect ? "pointer" : undefined, opacity: emph ? 1 : 0.55 }} onClick={() => onSelect?.(r.key)}>
      <rect className="mbc-hit" x={-labelW} y={0} width={width} height={rowH} />
      {hot && <rect className="mbc-rowhot" x={-labelW} y={2} width={width} height={rowH - 4} />}
      {narrow ? (
        <text className={`mbc-label mbc-halo${emph ? " is-strong" : ""}`} x={0} y={14}>
          {wrapText(r.sublabel ? `${r.label} (${r.sublabel})` : r.label, w, 12, 2).map((line, k) => (
            <tspan key={k} x={0} dy={k === 0 ? 0 : 15}>
              {line}
            </tspan>
          ))}
        </text>
      ) : (
        <text className={`mbc-label${emph ? " is-strong" : ""}`} x={-labelW} y={cy - ((lines?.length ?? 1) - 1) * 8}>
          {(lines ?? [{ main: r.label, sub: r.sublabel }]).map((line, k) => (
            <tspan key={k} x={-labelW} dy={k === 0 ? "0.34em" : 16}>
              {line.main}
              {line.sub && <tspan className="mbc-sub">{line.main ? " " : ""}{line.sub}</tspan>}
            </tspan>
          ))}
        </text>
      )}
      {a === null || b === null ? (
        <text className="mbc-none-text" x={0} y={cy} dy="0.34em">
          Not computed
        </text>
      ) : (
        <>
          {r.variant.lower !== undefined && r.variant.upper !== undefined && <HSpan x0={x(r.variant.lower)} x1={x(r.variant.upper)} y={cy} className="mbc-lever-ci" />}
          <line className="mbc-lever-ref" x1={x(a)} x2={x(a)} y1={cy - 7} y2={cy + 7} {...sourceAttrs(r.reference)} />
          {dir === "same" ? (
            <circle className="mbc-lever-same" cx={x(b)} cy={cy} r={3.5} {...sourceAttrs(r.variant)} />
          ) : (
            <g {...sourceAttrs(r.variant)}>
              <line className={`mbc-lever ${tone}`} x1={x(a)} x2={x(b) + (b > a ? -6 : 6)} y1={cy} y2={cy} />
              <path className={`mbc-lever-head ${tone}`} d={b >= a ? "M0,-5L8,0L0,5Z" : "M0,-5L-8,0L0,5Z"} transform={`translate(${x(b) + (b >= a ? -7 : 7)},${cy})`} />
            </g>
          )}
          {changeText &&
            (narrow ? (
              <text className={`mbc-value mbc-halo mb-figure ${dir === "up" ? "is-ember" : "is-muted"}`} x={x(Math.min(a, b)) + textWidth(changeText + (dir === "flat" ? ", not distinguishable" : ""), 11.5, true) <= w ? x(Math.min(a, b)) : w} textAnchor={x(Math.min(a, b)) + textWidth(changeText + (dir === "flat" ? ", not distinguishable" : ""), 11.5, true) <= w ? "start" : "end"} y={cy + 20} {...sourceAttrs(r.change as Figure)}>
                {changeText}
                {dir === "flat" ? ", not distinguishable" : ""}
              </text>
            ) : (
              <text className={`mbc-value mb-figure ${dir === "up" ? "is-ember" : "is-muted"}`} x={w + 12} y={cy} dy="0.34em" {...sourceAttrs(r.change as Figure)}>
                {changeText}
              </text>
            ))}
        </>
      )}
    </motion.g>
  );
}

/** Bar centre within a stacked (narrow) row: two label lines sit above it. */
const NARROW_CY = 46;

type LabelLine = { main: string; sub?: string };

/** A term's label in lines no wider than `maxW`; the grey sample note follows on the last line or its own. */
function labelLines(r: LeverRow, maxW: number): LabelLine[] {
  const full = r.sublabel ? `${r.label} ${r.sublabel}` : r.label;
  if (textWidth(full, 13) <= maxW) return [{ main: r.label, sub: r.sublabel }];
  const out: LabelLine[] = wrapText(r.label, maxW, 13, 3).map((main) => ({ main }));
  if (r.sublabel) {
    const last = out[out.length - 1];
    if (textWidth(`${last.main} ${r.sublabel}`, 13) <= maxW) last.sub = r.sublabel;
    else out.push({ main: "", sub: r.sublabel });
  }
  return out;
}
