/*
  Survival through the 30 business days: the share of trials still meeting every payment at the
  horizon for each policy (no day-by-day curve is published, so the days before the horizon are
  drawn as Not computed), the mean days paid, and what the surviving trials hold at the horizon.
*/
import type { StressOutcomesData } from "../../data/stress-outcomes";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { SurvivalCurves, type SurvivalRow } from "../../charts";
import { DatasetGate, Metric, Note, Num, POLICIES, Section, Unavailable, formatCount, sourceAttrs } from "../../ui";
import { asDecimal, cellKey, policyText, type StressIndex } from "./model";

function Horizon({ index }: { index: StressIndex }) {
  const state = useDataset<StressOutcomesData>("stress-outcomes");
  const { selection } = useSelection();
  return (
    <DatasetGate state={state} shape="lines">
      {(data) => {
        const out = data.cells.find((c) => c.key === cellKey(selection));
        if (!out || out.status !== "computed") {
          return (
            <div className="stress-horizon">
              <h3 className="stress-h3">What the surviving trials hold at the horizon</h3>
              <p className="stress-quiet">Not computed. {out?.reason ?? index.reason(selection) ?? ""}</p>
            </div>
          );
        }
        const t = out.terminalLiquidity;
        const n = out.nav;
        return (
          <div className="stress-horizon">
            <h3 className="stress-h3">What the surviving trials hold at the horizon</h3>
            <dl className="stress-facts">
              {t && (
                <>
                  <div>
                    <dt>Mean free cash</dt>
                    <dd>
                      <Num figure={t.gross} interval />
                    </dd>
                  </div>
                  <div>
                    <dt>Mean free cash net of new financing</dt>
                    <dd>
                      <Num figure={t.net} interval />
                    </dd>
                  </div>
                  <div>
                    <dt>Took new financing on the last day</dt>
                    <dd>
                      <Num figure={t.withNewFinancing} count />
                    </dd>
                  </div>
                </>
              )}
              {n && (
                <>
                  <div>
                    <dt>Mean net asset value at the horizon</dt>
                    <dd>
                      <Num figure={n.horizonNavSurvivors} interval />
                    </dd>
                  </div>
                  <div>
                    <dt>Median largest fall from peak, share of opening value</dt>
                    <dd>
                      <Num figure={n.drawdownMedian} interval />
                    </dd>
                  </div>
                  <div>
                    <dt>Largest fall from peak, worst 1% of trials</dt>
                    <dd>
                      <Num figure={n.drawdown99} interval />
                    </dd>
                  </div>
                </>
              )}
            </dl>
            <p className="stress-quiet">{data.notes.terminal}</p>
          </div>
        );
      }}
    </DatasetGate>
  );
}

export function Survival({ index }: { index: StressIndex }) {
  const { selection, setSelection } = useSelection();
  const cell = index.cell(selection);
  const horizon = index.data.horizonDays;
  const H = horizon.value ?? 30;

  const combo = index.row(selection);
  if (!combo || combo.status !== "computed") return null;
  const all: SurvivalRow[] = POLICIES.flatMap((p) => {
    const c = index.cell({ ...selection, policy: p.value });
    return c ? [{ key: p.value, label: p.label, policy: c.policy.key, end: c.survival.atHorizon }] : [];
  });
  // Only policies with a published share at the horizon are drawn; a policy without one would
  // otherwise carry a label at the top of the scale with no mark beside it.
  const rows = all.filter((r) => r.end && r.end.status === "computed" && r.end.value !== null);
  // The selected policy's reason already sits beside the chart.
  const missing = all.filter((r) => !rows.includes(r) && r.key !== selection.policy);

  const side = cell ? (
    <div className="stress-side">
      <Metric
        tone="plain"
        label={
          <>
            Still meeting every payment at day <span {...sourceAttrs(horizon)}>{formatCount(H)}</span>, {policyText(selection.policy).toLowerCase()}
          </>
        }
        figure={cell.survival.atHorizon}
      />
      <Metric
        tone="plain"
        label="Mean business days without a missed payment"
        figure={asDecimal(cell.survival.meanDays)}
        digits={2}
        gloss={`out of ${formatCount(H)} business days`}
      />
    </div>
  ) : (
    <Unavailable>{index.reason(selection)}</Unavailable>
  );

  return (
    <Section
      layout="aside"
      id="stress-survival"
      title="How long the fund keeps paying"
      reading="Survival is published at the horizon only, as the share of trials with no missed payment and the mean days paid."
      side={side}
    >
      {rows.length > 0 ? (
        <SurvivalCurves
          title="Trials still meeting every payment at the horizon"
          reading={`Each mark is one policy at day ${formatCount(H)} with a 95% interval; the days before are not published day by day.`}
          horizon={H}
          rows={rows}
          notComputed={index.data.survivalCurve}
          selectedKey={selection.policy}
          onSelect={(key) => setSelection({ policy: key as (typeof POLICIES)[number]["value"] })}
        />
      ) : (
        <Unavailable height={260}>{index.reason(selection)}</Unavailable>
      )}
      {missing.map((r) =>
        r.end ? (
          <Note key={r.key} lead={r.label}>
            <span {...sourceAttrs(r.end)}>Not computed</span>
            {r.end.note ? <>. {r.end.note}</> : " for these conditions."}
          </Note>
        ) : null,
      )}
      <Note lead="Day of failure">{index.data.failureDays.note}</Note>
      <Horizon index={index} />
    </Section>
  );
}
