/*
  The principal finding: wherever a payment was missed, the failing trials still had positive net
  asset value. Drawn as distance from insolvency: one scale from zero net asset value (ember, the
  insolvency line) to past the opening value, where the medians of every published condition
  sit in a tight cluster; a second, magnified scale spreads that cluster out, one mark per
  condition (policy by marker shape; the selected fund in full ink).
  Feeds: institution.solvency (counts and the lowest and highest median), institution
  .configurations[].resilience[].policies[].solvency (one mark each), institution.failure_definition.
*/
import type { KeyboardEvent } from "react";
import type { Selection } from "../../app/selection";
import { AxisX, ChartFrame, Marker, PlotSvg, policyStyle, stepKey, useActive } from "../../charts";
import type { Figure } from "../../data/core";
import type { InstitutionData } from "../../data/institution";
import { Num, Section, formatValue, fundLabel, policyLabel, sourceAttrs } from "../../ui";
import { FUND_SLUG, POLICY_SLUG, lowerFirst } from "./model";

type Mark = {
  key: string;
  fund: string;
  current: boolean;
  condition: string;
  policyKey: string;
  median: Figure;
  positive: Figure;
};

function marksOf(data: InstitutionData, selection: Selection): Mark[] {
  const out: Mark[] = [];
  data.configurations.forEach((c) => {
    const fundSlug = FUND_SLUG[c.key];
    c.resilience.forEach((r) => {
      r.policies.forEach((p) => {
        if (!p.solvency || p.solvency.nav_ratio_median.value === null) return;
        const pol = POLICY_SLUG[p.policy.key];
        out.push({
          key: `${c.key}-${r.funding.key}-${r.market.key}-${p.policy.key}`,
          fund: fundSlug ? fundLabel(fundSlug) : c.label,
          current: fundSlug === selection.fund,
          condition: `${r.funding.label.replace(/ funding$/i, "")} lending, ${lowerFirst(r.market.label)}, ${lowerFirst(pol ? policyLabel(pol) : p.policy.label)} policy`,
          policyKey: p.policy.key,
          median: p.solvency.nav_ratio_median,
          positive: p.solvency.positive_nav_share,
        });
      });
    });
  });
  return out.sort((a, b) => (a.median.value ?? 0) - (b.median.value ?? 0));
}

const STEP = 9;

/** Column stacking for the magnified scale: marks closer than one step share a column. */
function stackMarks(marks: Mark[], x: (v: number) => number) {
  const placed: { mark: Mark; cx: number; level: number }[] = [];
  let colX = -Infinity;
  let level = 0;
  marks.forEach((m) => {
    const px = x(m.median.value ?? 0);
    if (px - colX < STEP) {
      level += 1;
    } else {
      colX = px;
      level = 0;
    }
    placed.push({ mark: m, cx: colX, level });
  });
  return placed;
}

function Chart({ data, selection }: { data: InstitutionData; selection: Selection }) {
  const marks = marksOf(data, selection);
  const s = data.solvency;
  const lo = s.nav_ratio_median_lowest.value ?? 0.99;
  const hi = s.nav_ratio_median_highest.value ?? 1.06;
  const pad = (hi - lo) * 0.08;
  const zLo = lo - pad;
  const zHi = hi + pad;
  const [active, setActive] = useActive(marks.length);
  const focus = active !== null ? marks[active] : null;

  const layout = (width: number) => {
    const narrow = width < 560;
    const margin = {
      top: 34,
      right: narrow ? 10 : 24,
      bottom: 52,
      left: narrow ? 10 : 24,
    };
    const w = Math.max(10, width - margin.left - margin.right);
    const zx = (v: number) => ((v - zLo) / (zHi - zLo)) * w;
    const placed = stackMarks(marks, zx);
    const maxLevel = Math.max(0, ...placed.map((p) => p.level));
    // Headroom above the tallest column keeps the "Opening value" label clear of its marks.
    const zoomH = (maxLevel + 1) * STEP + 24;
    const tier1 = 40;
    const gap = narrow ? 62 : 70;
    const height = margin.top + tier1 + gap + zoomH + margin.bottom;
    return { narrow, margin, w, zx, placed, zoomH, tier1, gap, height };
  };

  const readout = focus ? (
    <>
      <span className="mbc-readout__name">
        <strong>{focus.fund}</strong>
      </span>
      <span>{focus.condition}</span>
      <span>
        Median net asset value at failure{" "}
        <span className="mb-figure" {...sourceAttrs(focus.median)}>
          {formatValue(focus.median.value ?? 0, "ratio", { digits: 3 })}
        </span>{" "}
        times opening
      </span>
      <span>
        Positive in{" "}
        <span className="mb-figure" {...sourceAttrs(focus.positive, "count")}>
          {focus.positive.events !== undefined && focus.positive.trials !== undefined
            ? `${formatValue(focus.positive.events, "count")} of ${formatValue(focus.positive.trials, "count")}`
            : formatValue(focus.positive.value ?? 0, "share")}
        </span>{" "}
        failing trials
      </span>
    </>
  ) : (
    <span className="mbc-readout__hint">Point at a mark, or use the arrow keys, for the fund, condition and exact figures.</span>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const next = stepKey(e, active, marks.length);
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title="Net asset value when the payment was missed"
      reading={`Median of the failing trials in each published condition, as a multiple of opening net asset value. Brighter marks: ${fundLabel(selection.fund).toLowerCase()}.`}
      readout={readout}
      height={(w) => layout(w).height}
      note="Zero is insolvency. Every mark sits close to the opening value, far from that line."
      exact={{
        caption: "Net asset value of failing trials, by fund and condition",
        columns: [
          { key: "fund", header: "Fund" },
          { key: "condition", header: "Condition" },
          {
            key: "positive",
            header: "Failing trials with positive net asset value",
            align: "right",
            num: { count: true },
          },
          {
            key: "median",
            header: "Median at failure, times opening",
            align: "right",
            num: { digits: 3, interval: true },
          },
        ],
        rows: marks.map((m) => ({
          fund: m.fund,
          condition: m.condition,
          positive: m.positive,
          median: m.median,
        })),
      }}
    >
      {({ width, height, readoutId }) => {
        const { narrow, margin, w, zx, placed, zoomH, tier1, gap } = layout(width);
        const fullMax = 1.2;
        const fx = (v: number) => (v / fullMax) * w;
        const zoomTop = tier1 + gap;
        const base = zoomTop + zoomH;
        const zTicks = [1, ...[0.99, 1.02, 1.05].filter((t) => t > zLo && t < zHi && t !== 1)].sort();
        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label="Median net asset value at failure for each condition. Left and right arrows move between marks."
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(px, py) => {
              if (py < zoomTop - 8) return;
              let best = -1;
              let bestD = Infinity;
              placed.forEach((p, i) => {
                const d = Math.hypot(p.cx - px, base - 6 - p.level * STEP - py);
                if (d < bestD) {
                  bestD = d;
                  best = i;
                }
              });
              setActive(bestD < 24 ? best : null);
            }}
            onLeave={() => setActive(null)}
          >
            {() => (
              <>
                {/* Whole scale: zero net asset value to past the opening value */}
                <line className="mbc-baseline" x1={0} x2={w} y1={tier1} y2={tier1} />
                {[0, 0.5, 1].map((t) => (
                  <g key={t}>
                    <line className="overview-tick" x1={fx(t)} x2={fx(t)} y1={tier1} y2={tier1 + 6} />
                    <text className="mbc-tick mb-figure" x={fx(t)} y={tier1 + 20} textAnchor={t === 0 ? "start" : "middle"}>
                      {t === 1 ? "1.0" : t}
                    </text>
                  </g>
                ))}
                <line className="overview-insolvent" x1={fx(0)} x2={fx(0)} y1={-22} y2={tier1} />
                <text className="mbc-label is-ember" x={fx(0) + 8} y={-12}>
                  {narrow ? "Insolvency" : "Insolvency: net asset value at zero"}
                </text>
                <rect
                  className="overview-cluster"
                  x={fx(lo)}
                  y={tier1 - 9}
                  width={Math.max(3, fx(hi) - fx(lo))}
                  height={9}
                  {...sourceAttrs(s.nav_ratio_median_lowest)}
                />
                <text className="mbc-label is-strong" x={fx(hi)} y={-12} textAnchor="end">
                  {narrow ? "Failing trials" : "Where failing trials stood"}
                </text>
                <line className="overview-leader" x1={fx((lo + hi) / 2)} x2={fx((lo + hi) / 2)} y1={-6} y2={tier1 - 12} />

                {/* Magnifier: the cluster spread out */}
                <path
                  className="overview-lens"
                  d={`M${fx(lo)},${tier1 + 26}L0,${zoomTop - 4}M${fx(hi)},${tier1 + 26}L${w},${zoomTop - 4}`}
                />
                <line className="mbc-baseline" x1={0} x2={w} y1={base} y2={base} />
                {zTicks.map((t) => (
                  <g key={t}>
                    <line className={t === 1 ? "overview-open" : "mbc-grid"} x1={zx(t)} x2={zx(t)} y1={zoomTop} y2={base} />
                    <text className="mbc-tick mb-figure" x={zx(t)} y={base + 18} textAnchor="middle">
                      {formatValue(t, "ratio", { digits: 2 })}
                    </text>
                  </g>
                ))}
                {!narrow && (
                  <text className="mbc-annot" x={zx(1) + 6} y={zoomTop + 8}>
                    Opening value
                  </text>
                )}
                {placed.map((p, i) => {
                  const st = policyStyle(p.mark.policyKey);
                  const on = active === i;
                  return (
                    <g
                      key={p.mark.key}
                      className={p.mark.current || on ? "overview-mark is-on" : "overview-mark"}
                      {...sourceAttrs(p.mark.median)}
                    >
                      <Marker shape={st.shape} x={p.cx} y={base - 6 - p.level * STEP} size={on ? 9 : 7} />
                    </g>
                  );
                })}
                {active !== null && placed[active] && (
                  <circle className="overview-focus" cx={placed[active].cx} cy={base - 6 - placed[active].level * STEP} r={8} />
                )}
                <AxisX scale={zx} ticks={[]} y={base} width={w} title="Median net asset value at failure, times opening (magnified)" />
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

export function Solvency({ data, selection }: { data: InstitutionData; selection: Selection }) {
  const s = data.solvency;
  return (
    <Section
      id="solvent"
      layout="aside"
      className="overview-solvency"
      title="Cash ran short while net asset value held"
      reading={data.failure_definition}
      side={
        <div className="overview-finding">
          <p className="overview-finding__figure">
            <span className="mb-figure" {...sourceAttrs(s.cells_all_failures_solvent)}>
              {formatValue(s.cells_all_failures_solvent.value ?? 0, "count")}
            </span>
            <span className="overview-finding__of">of</span>
            <span className="mb-figure" {...sourceAttrs(s.cells_with_failures)}>
              {formatValue(s.cells_with_failures.value ?? 0, "count")}
            </span>
          </p>
          <div className="overview-finding__words">
            <p>Modelled conditions with a missed payment in which every failing trial still had positive net asset value.</p>
            <p className="overview-finding__range">
              Median net asset value at failure: <Num figure={s.nav_ratio_median_lowest} digits={2} /> to{" "}
              <Num figure={s.nav_ratio_median_highest} digits={2} /> times opening.
            </p>
          </div>
        </div>
      }
    >
      <Chart data={data} selection={selection} />
    </Section>
  );
}
