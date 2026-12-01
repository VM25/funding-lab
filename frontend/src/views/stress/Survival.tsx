import { scaleBand, scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import type { StressCell } from "../../data/stress";
import { useSelection } from "../../app/selection";
import { AxisLeft, ChartFrame, HeadroomRule, MarkerPath, POLICY_STYLE, PolicyMarker } from "../../charts";
import { DataTable, exactDecimals, figureText, formatValue, Num, POLICIES, sourceAttrs, STATUS_TEXT, type PolicyKey } from "../../ui";
import { asDecimal, NotComputedMark } from "./parts";
import { fundLong, fundingText, marketText, type StressIndex } from "./model";

type PolicyCell = { policy: PolicyKey; label: string; cell: StressCell | undefined };

function policyCells(index: StressIndex, selection: ReturnType<typeof useSelection>["selection"]): PolicyCell[] {
  return POLICIES.map((p) => ({ policy: p.value, label: p.label, cell: index.cell({ ...selection, policy: p.value }) }));
}

export function Survival({ index }: { index: StressIndex }) {
  const { selection } = useSelection();
  const cell = index.cell(selection);
  const rows = policyCells(index, selection);
  const { survivalCurve, failureDays, horizonDays } = index.data;

  return (
    <section className="mb-stack stress__section" aria-labelledby="stress-surv-h">
      <h2 id="stress-surv-h" className="mb-h2">
        How long does the fund keep paying?
      </h2>
      {cell ? (
        <div className="stress__pair">
          <div>
            <p className="stress__label">Trials with no missed payment to the horizon</p>
            <Num figure={cell.survival.atHorizon} size="large" interval />
          </div>
          <div>
            <p className="stress__label">Mean business days without a missed payment, out of <Num figure={horizonDays} bare /></p>
            <Num figure={asDecimal(cell.survival.meanDays)} size="large" interval digits={2} />
          </div>
        </div>
      ) : (
        <NotComputedMark>{index.reason(selection)}</NotComputedMark>
      )}
      <ul className="stress__nclist">
        <li>
          <strong>Day-by-day survival curve</strong> <NotComputedMark>{survivalCurve.note}</NotComputedMark>
        </li>
        <li>
          <strong>Distribution of failure days</strong> <NotComputedMark>{failureDays.note}</NotComputedMark>
        </li>
      </ul>
      <DataTable
        caption="Survival by policy"
        rowKey="key"
        columns={[
          { key: "label", header: "Policy" },
          {
            key: "atHorizon",
            header: "No missed payment to the horizon",
            align: "right",
            render: (r) => (r.cell ? <Num figure={r.cell.survival.atHorizon} interval /> : <NotComputedMark />),
          },
          {
            key: "meanDays",
            header: "Mean business days paying",
            align: "right",
            render: (r) => (r.cell ? <Num figure={asDecimal(r.cell.survival.meanDays)} digits={2} interval /> : <NotComputedMark />),
          },
        ]}
        rows={rows.map((r) => ({ ...r, key: r.policy, atHorizon: "", meanDays: "" }))}
        note={`${fundLong(selection.fund)}, ${fundingText(selection.funding)} funding, ${marketText(selection.market)} market. Fat-tailed daily market moves. Intervals are 95%.`}
      />
      <HeadroomChart rows={rows} note={index.data.notes.headroom} selected={selection.policy} />
    </section>
  );
}

const QUANTS = [
  { key: "median", label: "Median", size: 13 },
  { key: "q05", label: "Lowest 5%", size: 10 },
  { key: "q01", label: "Lowest 1%", size: 8 },
] as const;

const hasHeadroom = (c: StressCell | undefined) => !!c && QUANTS.some((q) => c.headroom[q.key].status === "computed");

function HeadroomChart({ rows, note, selected }: { rows: PolicyCell[]; note: string; selected: PolicyKey }) {
  const figs: Figure[] = rows.flatMap((r) => (r.cell ? QUANTS.map((q) => r.cell!.headroom[q.key]) : []));
  const vals = figs.flatMap((f) => (f.status === "computed" && f.value !== null ? [f.value, f.lower ?? f.value, f.upper ?? f.value] : []));
  const yMin = Math.min(0, ...vals);
  const yMax = Math.max(0, ...vals);
  const pad = (yMax - yMin) * 0.08 || 1;

  const table = (
    <DataTable
      caption="Lowest headroom over the horizon by policy"
      hideCaption
      rowKey="key"
      columns={[
        { key: "label", header: "Policy" },
        ...QUANTS.map((q) => ({
          key: q.key,
          header: `${q.label}, USD millions`,
          align: "right" as const,
          render: (r: PolicyCell & { key: string }) => (r.cell ? <Num figure={r.cell.headroom[q.key]} interval bare /> : <NotComputedMark />),
        })),
        {
          key: "mean",
          header: "Mean, USD millions",
          align: "right",
          render: (r) => (r.cell ? <Num figure={r.cell.headroom.mean} interval bare /> : <NotComputedMark />),
        },
      ]}
      rows={rows.map((r) => ({ ...r, key: r.policy }))}
    />
  );

  return (
    <ChartFrame
      title="Lowest headroom over the horizon"
      reading={`${note} Markers show the median trial and the lowest 5% and 1% of trials for each policy, with 95% intervals; below the payment line is shortfall.`}
      height={(w) => Math.min(460, Math.max(320, w * 0.36))}
      margin={{ top: 24, right: 24, bottom: 56, left: 72 }}
      minWidth={560}
      table={table}
      keys={
        <span className="mb-keys">
          {QUANTS.map((q) => (
            <span key={q.key} className="mb-key">
              <svg width={16} height={16} aria-hidden="true" focusable="false">
                <MarkerPath shape={q.key === "median" ? "circle" : "ring"} x={8} y={8} size={q.size} color="var(--ink)" />
              </svg>
              {q.label}
            </span>
          ))}
        </span>
      }
    >
      {({ innerWidth, innerHeight }) => {
        const y = scaleLinear().domain([yMin - pad, yMax + pad]).range([innerHeight, 0]).nice();
        const x = scaleBand<string>().domain(rows.map((r) => r.policy)).range([0, innerWidth]).padding(0.3);
        const zero = y(0);
        return (
          <>
            <rect className="stress__shortfall-zone" x={0} y={zero} width={innerWidth} height={Math.max(0, innerHeight - zero)} />
            <AxisLeft
              scale={y}
              grid
              format={(v) => formatValue(v, "usd_m", { bare: true, digits: exactDecimals(v, 2) })}
              label="Lowest headroom, USD millions"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
            <HeadroomRule y={zero} x2={innerWidth} label="Payment line" />
            {innerHeight - zero > 18 && (
              <text className="stress__zone-label" x={6} y={zero + 16}>
                Shortfall
              </text>
            )}
            {rows.map((r) => {
              const cx = (x(r.policy) ?? 0) + x.bandwidth() / 2;
              const style = POLICY_STYLE[r.policy];
              const isSel = r.policy === selected;
              return (
                <g key={r.policy} className={`stress__hq${isSel ? " is-selected" : ""}`}>
                  <text className="stress__hq-name" x={cx} y={innerHeight + 20} textAnchor="middle">
                    {r.label}
                  </text>
                  {!hasHeadroom(r.cell) ? (
                    <>
                      <rect className="stress__hq-none" x={cx - x.bandwidth() / 2} y={0} width={x.bandwidth()} height={innerHeight} />
                      <text className="stress__hq-nonetext" x={cx} y={innerHeight / 2} textAnchor="middle">
                        {STATUS_TEXT.not_computed}
                      </text>
                    </>
                  ) : (
                    QUANTS.map((q, qi) => {
                      const f = r.cell!.headroom[q.key];
                      const labelY = f.value !== null ? y(f.value) : 0;
                      // The median label sits left of its marker, the two lower quantities to the right of
                      // theirs; a label is left out when it would sit on another label on the same side.
                      const prev = qi === 2 ? r.cell!.headroom[QUANTS[1].key].value : null;
                      const crowded = prev !== null && Math.abs(y(prev) - labelY) < 13;
                      // Keep the value off the payment line: move it clear by half a line of text.
                      const nearLine = Math.abs(labelY - zero) < 8;
                      const textY = nearLine ? (labelY <= zero ? zero - 9 : zero + 9) : labelY;
                      if (f.status !== "computed" || f.value === null) {
                        return (
                          <text key={q.key} className="stress__hq-nonetext" x={cx} y={20 + qi * 16} textAnchor="middle">
                            {STATUS_TEXT.not_computed}
                          </text>
                        );
                      }
                      const off = (qi - 1) * Math.min(14, x.bandwidth() / 5);
                      const px = cx + off;
                      return (
                        <g key={q.key} {...sourceAttrs(f)} role="img" aria-label={`${r.label}, ${q.label}: ${figureText(f, { interval: true })}`}>
                          {f.lower !== undefined && f.upper !== undefined && (
                            <line x1={px} x2={px} y1={y(f.lower)} y2={y(f.upper)} stroke={style.color} strokeWidth={2} />
                          )}
                          {q.key === "median" ? (
                            <PolicyMarker policy={r.policy} x={px} y={y(f.value)} size={q.size} />
                          ) : (
                            <MarkerPath shape="ring" x={px} y={y(f.value)} size={q.size} color={style.color} />
                          )}
                          {isSel && !crowded && (
                            <text
                              className="stress__hq-val"
                              x={q.key === "median" ? px - q.size / 2 - 4 : px + q.size / 2 + 4}
                              y={textY}
                              dy="0.32em"
                              textAnchor={q.key === "median" ? "end" : "start"}
                              {...sourceAttrs(f)}
                            >
                              {formatValue(f.value, "usd_m", { bare: true })}
                            </text>
                          )}
                        </g>
                      );
                    })
                  )}
                </g>
              );
            })}
          </>
        );
      }}
    </ChartFrame>
  );
}
