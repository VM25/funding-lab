/*
  SeverityRuler (local to this view; the kit has no chart that places every funding point on
  the severity scale). One row per policy with a published map. Each of the 192 funding points
  is one small square, dropped where the search found its least severe failing shock:
    left of zero   points that fail with no market shock at all (flat bar, ember)
    on the scale   least severe failing shock found (map ramp), negligible failure only (ring
                   and point), search not settled (hatched)
    past the edge  no failure found within the searched range (faint, packed)
  Squares pile upward where shocks are alike, so the height of a pile counts funding points.
  Pointer and arrow keys read one point; Enter or a press shows it on the map above.
  Under 620px the plot keeps that width and scrolls sideways. A quiet line under the title then
  says so, the axis title moves under the plot, a row's words wrap within the part of the scale
  on screen, and the edge of the searched range is named on two lines.
*/
import { scaleLinear } from "d3-scale";
import { useId, useMemo, useState, type KeyboardEvent } from "react";
import { ChartFrame, PlotSvg, textWidth, useWidth } from "../../charts";
import type { Figure } from "../../data/core";
import type { FrontierPoint, ReverseData } from "../../data/reverse";
import { formatSeverity, markerPath, POLICY_MARKER, sourceAttrs } from "../../ui";
import { kindOf, slugOfPolicy, stepOf, type Kind } from "./model";

const PITCH = 8;
const MARK = 6.5;
const CAP = 10;
/** Below this width the plot keeps it and scrolls sideways. */
const MIN_WIDTH = 620;
const AXIS_TITLE = "Severity of the least severe failing shock found (larger is more extreme)";

/** Greedy word wrap of 12px words to a width in px. */
function wrapWords(text: string, width: number): string[] {
  const out: string[] = [];
  let line = "";
  text.split(" ").forEach((word) => {
    const next = line ? `${line} ${word}` : word;
    if (line && textWidth(next, 12) > width) {
      out.push(line);
      line = word;
    } else line = next;
  });
  if (line) out.push(line);
  return out;
}

type Placed = { point: FrontierPoint; kind: Kind; fig?: Figure; x: number; y: number; sortX: number };
type Row = {
  key: string;
  label: string;
  marks: Placed[];
};

type Props = {
  data: ReverseData;
  policyKey: string;
  selectedPoint?: string;
  onSelectPoint: (key: string) => void;
};

function sevOf(p: FrontierPoint, policy: string): { kind: Kind; fig?: Figure; v: number | null } {
  const r = p.results[policy];
  const kind = kindOf(r);
  const fig = kind === "numerical_only" ? r?.negligibleSeverity : kind === "failure_found" || kind === "unconverged" ? r?.severity : undefined;
  return { kind, fig, v: fig?.value ?? null };
}

/** Lay out one row: blocks at both ends, piles on the scale. Coordinates relative to the row baseline. */
function layoutRow(points: FrontierPoint[], policy: string, x: (v: number) => number, flatRight: number, beyondLeft: number): Placed[] {
  const out: Placed[] = [];
  const flat = points.filter((p) => kindOf(p.results[policy]) === "flat_path_failure");
  const none = points.filter((p) => {
    const k = kindOf(p.results[policy]);
    return k === "no_failure_found" || k === "missing" || k === "not_computed";
  });
  const scaled = points
    .map((p) => ({ p, ...sevOf(p, policy) }))
    .filter((m) => m.v !== null && m.kind !== "flat_path_failure" && m.kind !== "no_failure_found")
    .sort((a, b) => (a.v as number) - (b.v as number));

  const fCols = Math.ceil(flat.length / CAP);
  flat.forEach((p, i) => {
    const col = Math.floor(i / CAP);
    const lvl = i % CAP;
    out.push({ point: p, kind: "flat_path_failure", x: flatRight - (fCols - col) * PITCH, y: -(lvl + 1) * PITCH, sortX: -1000 + col * 10 + lvl });
  });

  /* Piles: each square goes to the nearest column with room, so piles stay under CAP. */
  const used = new Map<number, number>();
  scaled.forEach((m) => {
    const ideal = Math.round(x(m.v as number) / PITCH);
    let col = ideal;
    for (let d = 0; d < 40; d += 1) {
      const right = ideal + d;
      const left = ideal - d;
      if ((used.get(right) ?? 0) < CAP) {
        col = right;
        break;
      }
      if (d > 0 && left * PITCH >= 0 && (used.get(left) ?? 0) < CAP) {
        col = left;
        break;
      }
    }
    const lvl = used.get(col) ?? 0;
    used.set(col, lvl + 1);
    out.push({ point: m.p, kind: m.kind, fig: m.fig, x: col * PITCH - MARK / 2, y: -(lvl + 1) * PITCH, sortX: col * PITCH + lvl * 0.01 });
  });

  none.forEach((p, i) => {
    const col = Math.floor(i / CAP);
    const lvl = i % CAP;
    out.push({ point: p, kind: kindOf(p.results[policy]), x: beyondLeft + col * PITCH, y: -(lvl + 1) * PITCH, sortX: 100000 + col * 10 + lvl });
  });
  return out.sort((a, b) => a.sortX - b.sortX);
}

function Square({ m, hatch }: { m: Placed; hatch: string }) {
  const s = MARK;
  const step = m.kind === "failure_found" && m.fig?.value != null ? stepOf(m.fig.value) : 4;
  switch (m.kind) {
    case "failure_found":
      return <rect className={`mbc-bm-fill is-step-${step}`} width={s} height={s} rx={1} />;
    case "flat_path_failure":
      return (
        <>
          <rect className="mbc-bm-fill is-flat" width={s} height={s} rx={1} />
          <line className="reverse-ruler__flatbar" x1={1.6} x2={s - 1.6} y1={s / 2} y2={s / 2} />
        </>
      );
    case "numerical_only":
      return (
        <>
          <rect className="mbc-bm-neg" x={0.75} y={0.75} width={s - 1.5} height={s - 1.5} rx={1} />
          <circle className="mbc-bm-negdot" cx={s / 2} cy={s / 2} r={1.1} />
        </>
      );
    case "unconverged":
      return (
        <>
          <rect className="mbc-bm-unsettled" width={s} height={s} rx={1} />
          <rect width={s} height={s} rx={1} fill={`url(#${hatch})`} />
        </>
      );
    case "no_failure_found":
      return <rect className="mbc-bm-fill is-step-5" width={s} height={s} rx={1} />;
    default:
      return <rect className="mbc-bm-none" x={0.5} y={0.5} width={s - 1} height={s - 1} rx={1} />;
  }
}

const KIND_TEXT: Record<Kind, string> = {
  failure_found: "Least severe failing shock found",
  flat_path_failure: "Fails with no market shock",
  numerical_only: "Negligible failure only",
  unconverged: "Search not settled",
  no_failure_found: "No failure found within the searched range",
  not_computed: "Not computed",
  missing: "Not computed",
};

export function SeverityRuler({ data, policyKey, selectedPoint, onSelectPoint }: Props) {
  const hatch = `rh${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const radius = data.domain.radius;
  const max = radius.value ?? 8;
  const policies = data.frontier.policies;
  const points = data.frontier.points;
  /* The active point is kept by key, so the readout above the plot needs no layout. */
  const [active, setActive] = useState<{ row: number; key: string } | null>(null);

  const blockCols = useMemo(() => {
    let flat = 1;
    let none = 1;
    policies.forEach((p) => {
      const f = points.filter((pt) => kindOf(pt.results[p.key]) === "flat_path_failure").length;
      const n = points.filter((pt) => ["no_failure_found", "missing", "not_computed"].includes(kindOf(pt.results[p.key]))).length;
      flat = Math.max(flat, Math.ceil(f / CAP));
      none = Math.max(none, Math.ceil(n / CAP));
    });
    return { flat, none };
  }, [policies, points]);

  const rowsFor = (axisW: number, flatRight: number, beyondLeft: number): Row[] => {
    const x = scaleLinear().domain([0, max]).range([0, axisW]);
    return policies.map((p) => ({ key: p.key, label: p.label, marks: layoutRow(points, p.key, (v) => x(v), flatRight, beyondLeft) }));
  };

  // The frame's own width, read outside the plot: under MIN_WIDTH the plot scrolls sideways.
  const [boxRef, boxWidth] = useWidth<HTMLDivElement>();
  const scrolls = boxWidth > 0 && boxWidth < MIN_WIDTH;

  const ROW_H = CAP * PITCH + 46;
  const margin = { top: scrolls ? 58 : 46, right: 8, bottom: scrolls ? 20 : 40, left: 112 };
  const height = margin.top + policies.length * ROW_H + margin.bottom - 20;

  const exactRows = policies.map((p) => {
    const s = data.frontier.summary[p.key];
    return {
      policy: p.label,
      flat: s?.flatPathFailure,
      found: s?.converged,
      unsettled: s?.unconverged,
      negligible: s?.negligibleOnly,
      none: s?.noFailureFound,
      median: s?.median,
      smallest: s?.smallest,
      largest: s?.largest,
    };
  });

  return (
    <ChartFrame
      title="Every funding point on the severity scale"
      reading="Each square is one funding point, placed at the least severe failing shock found there; piles count points with alike shocks."
      level={3}
      minWidth={MIN_WIDTH}
      height={height}
      controls={<div ref={boxRef}>{scrolls && <p className="mbc-scroll-hint">Scroll sideways to see the whole chart.</p>}</div>}
      note={scrolls ? AXIS_TITLE : undefined}
      readout={<RulerReadout data={data} active={active} />}
      exact={{
        caption: "Funding points by result and policy, reference fund, shock over five days",
        columns: [
          { key: "policy", header: "Policy" },
          { key: "flat", header: "Fails with no market shock", align: "right" },
          { key: "found", header: "Least severe shock found, search settled", align: "right" },
          { key: "unsettled", header: "Search not settled", align: "right" },
          { key: "negligible", header: "Negligible failure only", align: "right" },
          { key: "none", header: "No failure found within the searched range", align: "right" },
          { key: "median", header: "Median severity", align: "right" },
          { key: "smallest", header: "Smallest severity", align: "right" },
          { key: "largest", header: "Largest severity", align: "right" },
        ],
        rows: exactRows,
      }}
    >
      {({ width, height: h, readoutId }) => {
        const inner = width - margin.left - margin.right;
        const flatW = blockCols.flat * PITCH;
        const noneW = blockCols.none * PITCH;
        const gap = 22;
        const axisLeft = flatW + gap;
        const axisW = Math.max(160, inner - flatW - noneW - gap * 2);
        const beyondLeft = axisLeft + axisW + gap;
        const rows = rowsFor(axisW, 0, 0).map((r) => ({
          ...r,
          marks: r.marks.map((m) =>
            m.kind === "flat_path_failure"
              ? { ...m, x: m.x + flatW }
              : m.sortX >= 100000
                ? { ...m, x: m.x + beyondLeft }
                : { ...m, x: m.x + axisLeft },
          ),
        }));
        const x = scaleLinear().domain([0, max]).range([axisLeft, axisLeft + axisW]);
        const ticks = x.ticks(Math.min(8, Math.max(4, Math.floor(axisW / 60)))).filter((t) => Number.isInteger(t));
        const base = (i: number) => i * ROW_H + CAP * PITCH + 6;
        const selRow = policies.findIndex((p) => p.key === policyKey);
        /* A row without a median carries the published note in words across the scale. That note
           speaks of failures under a shock; when the only failures in the row need no shock, it is
           put in those terms, so it never contradicts the pile under "No shock". */
        // While the plot scrolls, the words start at the left of the scale and wrap within the
        // part of it on screen before any scrolling, so none of them is cut at the edge.
        const wordsAvail = Math.min(axisLeft + axisW, boxWidth - margin.left) - axisLeft - 20;
        const wordsX = scrolls ? axisLeft + 10 : axisLeft + axisW / 2;
        const words = rows.map((r) => {
          const s = data.frontier.summary[r.key];
          if (!s || s.median.status === "computed" || !s.median.note) return null;
          const onScale = r.marks.some((m) => m.kind !== "flat_path_failure" && m.sortX < 100000);
          const noShock = r.marks.some((m) => m.kind === "flat_path_failure");
          const base = !onScale && noShock ? ["No failing shock found on the scale.", "Each failure here needs no market shock."] : [s.median.note];
          const lines = scrolls ? wrapWords(base.join(" "), Math.max(100, wordsAvail)) : base;
          return { lines, onScale, lead: (lines.length - 1) * 8, width: Math.max(...lines.map((l) => textWidth(l, 12))) + 16 };
        });

        const idxOf = (a: { row: number; key: string } | null) => (a ? (rows[a.row]?.marks.findIndex((m) => m.point.key === a.key) ?? -1) : -1);
        const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
          const cur = active ? { row: active.row, idx: idxOf(active) } : { row: Math.max(0, selRow), idx: -1 };
          const row = rows[cur.row];
          if (!row) return;
          let next = cur;
          if (e.key === "ArrowRight") next = { row: cur.row, idx: Math.min(row.marks.length - 1, cur.idx + 1) };
          else if (e.key === "ArrowLeft") next = { row: cur.row, idx: Math.max(0, cur.idx - 1) };
          else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            const r = Math.max(0, Math.min(rows.length - 1, cur.row + (e.key === "ArrowDown" ? 1 : -1)));
            const from = row.marks[Math.max(0, cur.idx)]?.x ?? 0;
            const target = rows[r].marks;
            let best = 0;
            target.forEach((m, i) => {
              if (Math.abs(m.x - from) < Math.abs(target[best].x - from)) best = i;
            });
            next = { row: r, idx: best };
          } else if (e.key === "Home") next = { row: cur.row, idx: 0 };
          else if (e.key === "End") next = { row: cur.row, idx: row.marks.length - 1 };
          else if (e.key === "Escape") {
            setActive(null);
            return;
          } else if ((e.key === "Enter" || e.key === " ") && cur.idx >= 0) {
            e.preventDefault();
            onSelectPoint(row.marks[cur.idx].point.key);
            return;
          } else return;
          e.preventDefault();
          const mark = rows[next.row]?.marks[Math.max(0, next.idx)];
          if (mark) setActive({ row: next.row, key: mark.point.key });
        };

        const pointer = (px: number, py: number) => {
          let best: { row: number; idx: number; d: number } | null = null;
          rows.forEach((r, ri) => {
            r.marks.forEach((m, mi) => {
              const cx = m.x + MARK / 2;
              const cy = base(ri) + m.y + MARK / 2;
              const d = Math.hypot(cx - px, cy - py);
              if (d < 9 && (!best || d < best.d)) best = { row: ri, idx: mi, d };
            });
          });
          const b = best as { row: number; idx: number; d: number } | null;
          setActive(b ? { row: b.row, key: rows[b.row].marks[b.idx].point.key } : null);
        };

        const activeMark = active ? rows[active.row]?.marks[idxOf(active)] : undefined;

        return (
          <>
            <PlotSvg
              width={width}
              height={h}
              margin={margin}
              label="Every funding point on the severity scale. Arrow keys move between points; Enter shows a point on the map."
              describedBy={readoutId}
              focusable
              onKeyDown={keyDown}
              onPointer={(px, py, ev) => {
                pointer(px, py);
                if (ev.type === "pointerdown") {
                  const b = rows.flatMap((r, ri) => r.marks.map((m) => ({ m, ri }))).find(
                    ({ m, ri }) => Math.hypot(m.x + MARK / 2 - px, base(ri) + m.y + MARK / 2 - py) < 9,
                  );
                  if (b) onSelectPoint(b.m.point.key);
                }
              }}
              onLeave={() => setActive(null)}
              defs={
                <pattern id={hatch} width="3" height="3" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                  <line x1="0" x2="0" y1="0" y2="3" className="reverse-hatch" />
                </pattern>
              }
            >
              {() => (
                <>
                  {/* Searched range: the scale from zero to its edge, with the zones either side. */}
                  {ticks.map((t) => (
                    <g key={t} transform={`translate(${x(t)},0)`}>
                      <line className="reverse-ruler__grid" y1={-8} y2={policies.length * ROW_H - 40} />
                      <text className="mbc-tick mb-figure" y={policies.length * ROW_H - 26} textAnchor="middle">
                        {formatSeverity(t, 0)}
                      </text>
                    </g>
                  ))}
                  <line className="reverse-ruler__edge" x1={x(max)} x2={x(max)} y1={-26} y2={policies.length * ROW_H - 40} {...sourceAttrs(radius)} />
                  {scrolls ? (
                    <text className="reverse-ruler__zone" y={-44} textAnchor="end">
                      <tspan x={x(max)}>Edge of the</tspan>
                      <tspan x={x(max)} dy={12}>
                        searched range
                      </tspan>
                    </text>
                  ) : (
                    <text className="reverse-ruler__zone" x={x(max)} y={-32} textAnchor="end">
                      Edge of the searched range
                    </text>
                  )}
                  <text className="reverse-ruler__zone" x={flatW / 2} y={-32} textAnchor="middle">
                    No shock
                  </text>
                  <text className="reverse-ruler__zone" x={beyondLeft + noneW / 2} y={-32} textAnchor="middle">
                    None found
                  </text>
                  {!scrolls && (
                    <text className="reverse-ruler__axis" x={axisLeft + axisW / 2} y={policies.length * ROW_H - 8} textAnchor="middle">
                      {AXIS_TITLE}
                    </text>
                  )}

                  {/* Clears the gridlines behind a row's words (page colour), outside the dimmed row
                      groups so the knockout is whole; only where no square sits on the scale. */}
                  {words.map((wd, ri) =>
                    wd && !wd.onScale ? (
                      <rect
                        key={ri}
                        className="reverse-ruler__knock"
                        x={scrolls ? wordsX - 7 : wordsX - wd.width / 2}
                        y={base(ri) - CAP * PITCH / 2 - wd.lead - 11}
                        width={wd.width}
                        height={wd.lead * 2 + 22}
                      />
                    ) : null,
                  )}
                  {rows.map((r, ri) => {
                    const s = data.frontier.summary[r.key];
                    const slug = slugOfPolicy(r.key);
                    const y0 = base(ri);
                    const isSel = ri === selRow;
                    return (
                      <g key={r.key} transform={`translate(0,${y0})`} className={`reverse-ruler__row${isSel ? " is-selected" : ""}`}>
                        <line className="reverse-ruler__base" x1={0} x2={beyondLeft + noneW} y1={1.5} y2={1.5} />
                        {slug && <path className={POLICY_MARKER[slug] === "ring" ? "reverse-ruler__marker is-ring" : "reverse-ruler__marker"} d={markerPath(POLICY_MARKER[slug], -margin.left + 8, -CAP * PITCH / 2, 5)} />}
                        <text className="reverse-ruler__label" x={-margin.left + 20} y={-CAP * PITCH / 2} dy="0.35em">
                          {r.label}
                        </text>
                        {r.marks.map((m) => (
                          <g
                            key={m.point.key}
                            transform={`translate(${m.x},${m.y})`}
                            {...(m.fig ? sourceAttrs(m.fig) : {})}
                            className={m.point.key === selectedPoint && isSel ? "reverse-ruler__m is-picked" : "reverse-ruler__m"}
                          >
                            <Square m={m} hatch={hatch} />
                          </g>
                        ))}
                        {s?.median.status === "computed" && s.median.value !== null && (
                          <g transform={`translate(${x(s.median.value)},${-CAP * PITCH - 6})`} {...sourceAttrs(s.median)}>
                            <line className="reverse-ruler__tick" y1={0} y2={-6} />
                            <text className="reverse-ruler__note" y={-9} textAnchor="middle">
                              median <tspan className="mb-figure">{formatSeverity(s.median.value, 2)}</tspan>
                            </text>
                          </g>
                        )}
                        {s?.smallest.status === "computed" && s.smallest.value !== null && (
                          <g transform={`translate(${x(s.smallest.value)},${-CAP * PITCH - 6})`} {...sourceAttrs(s.smallest)}>
                            <line className="reverse-ruler__tick" y1={0} y2={-6} />
                            <text className="reverse-ruler__note" y={-9} textAnchor="start" x={-4}>
                              smallest <tspan className="mb-figure">{formatSeverity(s.smallest.value, 2)}</tspan>
                            </text>
                          </g>
                        )}
                        {words[ri] && (
                          <text
                            className="reverse-ruler__words"
                            x={wordsX}
                            y={-CAP * PITCH / 2 - words[ri]!.lead}
                            textAnchor={scrolls ? "start" : "middle"}
                            {...sourceAttrs(s!.median)}
                          >
                            {words[ri]!.lines.map((l, i) => (
                              <tspan key={i} x={wordsX} dy={i === 0 ? "0.35em" : 16}>
                                {l}
                              </tspan>
                            ))}
                          </text>
                        )}
                      </g>
                    );
                  })}
                  {activeMark && active && (
                    <rect
                      className="reverse-ruler__focus"
                      x={activeMark.x - 2}
                      y={base(active.row) + activeMark.y - 2}
                      width={MARK + 4}
                      height={MARK + 4}
                      rx={2}
                    />
                  )}
                </>
              )}
            </PlotSvg>
          </>
        );
      }}
    </ChartFrame>
  );
}

function RulerReadout({ data, active }: { data: ReverseData; active: { row: number; key: string } | null }) {
  const policy = active ? data.frontier.policies[active.row] : undefined;
  const point = active ? data.frontier.points.find((p) => p.key === active.key) : undefined;
  if (!active || !policy || !point) return <span className="mbc-readout__hint">Point at a square, or use the arrow keys, to read one funding point.</span>;
  const m = { point, ...sevOf(point, policy.key) };
  const r = point.results[policy.key];
  return (
    <>
      <strong>{policy.label}</strong>
      <span className="mbc-bm-terms">{m.point.named ? `${m.point.named.label}: ${m.point.label}` : m.point.label}</span>
      <span className={m.kind === "failure_found" || m.kind === "flat_path_failure" ? "is-ember" : undefined}>{r ? r.outcome.label : KIND_TEXT[m.kind]}</span>
      {m.fig && m.fig.value !== null && (
        <span>
          severity{" "}
          <span className="mb-figure" {...sourceAttrs(m.fig)}>
            {formatSeverity(m.fig.value, 2)}
          </span>
        </span>
      )}
    </>
  );
}
