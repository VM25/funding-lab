/*
  Hidden reference page at /_system: every token, control, state and chart primitive with
  sample values. Not linked from navigation; marked noindex. See src/ui/USAGE.md.
*/
import { useState } from "react";
import "./system.css";
import { SelectionBar, useSelection } from "../../app/selection";
import {
  DayTimeline,
  Distribution,
  HeatGrid,
  IntervalDotPlot,
  PolicyKey,
  ResourceBars,
  SmallMultiples,
  StateKeys,
  SurvivalCurve,
} from "../../charts";
import {
  Band,
  DataTable,
  Disclosure,
  Empty,
  HeadroomLine,
  LoadError,
  Notice,
  Num,
  Placeholder,
  POLICIES,
  Segmented,
  Select,
  Statement,
  Swatch,
  Unavailable,
  fundLabel,
  fundingLabel,
  marketLabel,
  policyLabel,
} from "../../ui";
import * as F from "./fixtures";

const COLOURS = [
  ["--ground", "Ground"],
  ["--ground-deep", "Ground, deep band"],
  ["--ink", "Ink"],
  ["--ink-soft", "Ink, secondary text"],
  ["--field", "Field band"],
  ["--state-free", "Free resources"],
  ["--state-owed", "Obligations"],
  ["--state-fail", "Shortfall, failure, headroom line"],
  ["--state-fail-text", "Failure text"],
  ["--policy-never", "Never sells"],
  ["--policy-waterfall", "Waterfall"],
  ["--policy-buffer", "Buffer"],
  ["--policy-borrowed", "Borrowed buffer"],
  ["--policy-optimising", "Optimising"],
] as const;

const TYPE = [
  ["Poster figure", "mb-figure-type", "var(--text-figure)"],
  ["Statement", "mb-statement-type", "var(--text-2xl)"],
  ["Section heading", "mb-statement-type", "var(--text-xl)"],
  ["Wordmark", "mb-wordmark-type", "var(--text-lg)"],
  ["Dense label", "mb-label-type", "var(--text-sm)"],
] as const;

function SectionTitle({ children }: { children: string }) {
  return <h2 className="mb-h2">{children}</h2>;
}

export default function SystemView() {
  const { selection } = useSelection();
  const [seg, setSeg] = useState("waterfall");
  const [sel, setSel] = useState("reference");

  return (
    <div className="mb-page sys">
      <meta name="robots" content="noindex, nofollow" />
      <Statement
        question="Visual system"
        answer={<Num figure={F.incidenceTightened.waterfall} size="poster" count />}
        caption="Waterfall policy, reference fund, tightened funding, rate-stressed market: trials ending in a missed payment."
      >
        <p>Reference page for the shared parts of the site. Samples marked illustrative are invented shapes for layout only.</p>
      </Statement>

      <section className="sys__section" aria-labelledby="sys-colour">
        <h2 id="sys-colour" className="mb-h2">
          Colour means state
        </h2>
        <div className="sys__swatches">
          {COLOURS.map(([token, name]) => (
            <div key={token} className="sys__swatch">
              <span className="sys__chip" style={{ background: `var(${token})` }} />
              <span>
                <strong>{name}</strong>
                <span className="mb-small sys__token">{token}</span>
              </span>
            </div>
          ))}
        </div>
        <p className="mb-small" style={{ marginTop: "var(--space-4)" }}>
          State keys
        </p>
        <StateKeys states={["free", "pledged", "owed", "fail", "none"]} labels={{ free: "Free", pledged: "Pledged, hatched", owed: "Obligation", fail: "Shortfall", none: "Not computed" }} />
        <p className="mb-small" style={{ marginTop: "var(--space-4)" }}>
          Policy series: hue, line and marker
        </p>
        <span className="mb-keys">
          {POLICIES.map((p) => (
            <PolicyKey key={p.value} policy={p.value} line />
          ))}
        </span>
      </section>

      <section className="sys__section" aria-labelledby="sys-type">
        <h2 id="sys-type" className="mb-h2">
          Type
        </h2>
        <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
          {TYPE.map(([name, cls, size]) => (
            <div key={name} className="sys__type">
              <span className="mb-small">{name}</span>
              <span className={cls} style={{ fontSize: size }}>
                {name === "Poster figure" ? <Num figure={F.opening.nav} /> : "Repo rolls at half on day five"}
              </span>
            </div>
          ))}
        </div>
      </section>

      <SectionTitle>The headroom line</SectionTitle>
      <HeadroomLine
        label="Payment line"
        above={
          <div className="sys__hl">
            <Num figure={F.opening.freeCash} size="large" />
            <p>Free cash at the open, before any margin is called.</p>
          </div>
        }
        below={
          <div className="sys__hl">
            <Num figure={F.opening.repo} size="large" />
            <p>Repo borrowing secured on the Treasury pool.</p>
          </div>
        }
      />
      <div style={{ height: "var(--space-6)" }} />
      <HeadroomLine
        crossed
        label="Payment missed"
        aboveLabel="Resources"
        belowLabel="Shortfall"
        above={<p className="mb-small">Crossed treatment: the obligation region turns to shortfall.</p>}
        below={
          <div className="sys__hl">
            <Num figure={F.incidenceTightened.never} size="large" count />
            <p>Never sells, reference fund, tightened funding.</p>
          </div>
        }
      />

      <section className="sys__section" aria-labelledby="sys-num">
        <h2 id="sys-num" className="mb-h2">
          Figures in every state
        </h2>
        <dl className="sys__nums">
          <dt>Share with count</dt>
          <dd>
            <Num figure={F.incidenceTightened.never} count />
          </dd>
          <dt>Share with interval</dt>
          <dd>
            <Num figure={F.incidenceTightened.optimising} interval />
          </dd>
          <dt>Difference in percentage points</dt>
          <dd>
            <Num figure={F.ppDifference} interval />
          </dd>
          <dt>Interval spanning zero</dt>
          <dd>
            <Num figure={F.ppNotDistinct} interval />
          </dd>
          <dt>No failure observed</dt>
          <dd>
            <Num figure={F.incidenceNormal.waterfall} />
          </dd>
          <dt>Not computed</dt>
          <dd>
            <Num figure={F.incidenceNormal.optimising} />
          </dd>
          <dt>Not applicable</dt>
          <dd>
            <Num figure={F.notApplicable} />
          </dd>
          <dt>No settled result</dt>
          <dd>
            <Num figure={F.unconverged} />
          </dd>
          <dt>USD millions</dt>
          <dd>
            <Num figure={F.opening.nav} />
          </dd>
          <dt>Leverage</dt>
          <dd>
            <Num figure={F.opening.leverage} digits={1} suffix="x" />
          </dd>
          <dt>Horizon</dt>
          <dd>
            <Num figure={F.opening.horizon} />
          </dd>
          <dt>Shock severity</dt>
          <dd>
            <Num figure={F.severityMedian} />
          </dd>
        </dl>
        <div className="sys__row">
          <Num figure={F.incidenceTightened.never} size="large" count />
          <Num figure={F.incidenceNormal.buffer} size="large" />
          <Num figure={F.incidenceNormal.optimising} size="large" />
        </div>
      </section>

      <section className="sys__section" aria-labelledby="sys-controls">
        <h2 id="sys-controls" className="mb-h2">
          Controls
        </h2>
        <p className="mb-small">Shared selection with example availability. Unavailable options read "Not computed".</p>
        <SelectionBar availability={F.exampleAvailability} />
        <p className="mb-small">
          Current: {fundLabel(selection.fund)}; {fundingLabel(selection.funding)} funding; {marketLabel(selection.market)} market;{" "}
          {policyLabel(selection.policy)}.
        </p>
        <div className="sys__controls">
          <Segmented
            legend="Policy"
            name="sys-seg"
            value={seg}
            onChange={setSeg}
            options={POLICIES.map((p) => ({ value: p.value, label: p.label, disabled: p.value === "optimising", note: p.value === "optimising" ? "Not computed" : undefined }))}
          />
          <Select
            label="Fund"
            value={sel}
            onChange={setSel}
            options={[
              { value: "reference", label: fundLabel("reference") },
              { value: "leverage-6.4", label: fundLabel("leverage-6.4") },
              { value: "cash-20", label: fundLabel("cash-20"), disabled: true, note: "Not computed" },
            ]}
          />
          <button type="button" className="mb-button mb-press">
            Show data table
          </button>
        </div>
        <div style={{ marginTop: "var(--space-5)" }}>
          <Disclosure summary="How a missed payment is counted">
            <p>
              A liquidity failure is the first contractual payment or delivery the fund cannot make at its deadline. Insolvency is
              recorded separately and does not stop the trial.
            </p>
          </Disclosure>
          <Disclosure summary="What the interval means">
            <p>Intervals are two-sided 95% intervals for each figure on its own, not jointly across figures shown together.</p>
          </Disclosure>
        </div>
        <div className="mb-stack" style={{ marginTop: "var(--space-5)", ["--stack-gap" as string]: "var(--space-3)" }}>
          <Notice title="Conditional result">Every figure is for the synthetic fund under the stated funding regime, market and policy.</Notice>
          <Notice tone="fail" title="Liquidity, not solvency">Every failing trial had positive net asset value when the payment was missed.</Notice>
        </div>
      </section>

      <section className="sys__section" aria-labelledby="sys-states">
        <h2 id="sys-states" className="mb-h2">
          Loading, empty and unavailable
        </h2>
        <div className="sys__states">
          <Placeholder shape="statement" />
          <Placeholder shape="chart" />
          <Placeholder shape="table" />
          <Placeholder shape="lines" />
          <Unavailable>No result was published for this combination of fund, funding and policy.</Unavailable>
          <Empty>No failing trials to show for this selection.</Empty>
          <LoadError />
        </div>
      </section>

      <section className="sys__section" aria-labelledby="sys-table">
        <h2 id="sys-table" className="mb-h2">
          Table
        </h2>
        <DataTable
          caption="Failure incidence, reference fund, tightened funding, rate-stressed market"
          rowKey="key"
          columns={[
            { key: "label", header: "Policy" },
            { key: "figure", header: "Trials with a missed payment", align: "right", num: { count: true } },
            { key: "interval", header: "95% interval", align: "right" },
          ]}
          rows={[
            { key: "n", label: "Never sells", figure: F.incidenceTightened.never, interval: "" },
            { key: "w", label: "Waterfall", figure: F.incidenceTightened.waterfall, interval: "" },
            { key: "b", label: "Buffer", figure: F.incidenceTightened.buffer, interval: "" },
            { key: "bb", label: "Borrowed buffer", figure: F.incidenceTightened.borrowed, interval: "" },
            { key: "o", label: "Optimising", figure: F.incidenceTightened.optimising, interval: <Num figure={F.incidenceTightened.optimising} interval intervalLabel="" /> },
          ]}
          note="Simulated outcomes over the horizon, counted as trials with a missed payment."
        />
      </section>

      <Band tone="field" label="Charts on the field band">
        <h2 className="mb-h2">Band</h2>
        <p>
          Full-bleed field band for grouping. Text, rules and keys switch to the light set automatically:{" "}
          <Swatch state="fail" />
          shortfall stays vermilion.
        </p>
      </Band>

      <section className="sys__section sys__charts" aria-labelledby="sys-charts">
        <h2 id="sys-charts" className="mb-h2">
          Charts
        </h2>
        <IntervalDotPlot
          title="Failure incidence by policy"
          reading="Buffer policies miss a payment least often; the optimising policy sits between waterfall and buffer."
          xLabel="Trials with a missed payment, % of trials"
          rows={[
            { key: "n", label: "Never sells", policy: "never-sells", figure: F.incidenceTightened.never },
            { key: "w", label: "Waterfall", policy: "waterfall", figure: F.incidenceTightened.waterfall },
            { key: "b", label: "Buffer", policy: "buffer", figure: F.incidenceTightened.buffer },
            { key: "bb", label: "Borrowed buffer", policy: "borrowed-buffer", figure: F.incidenceTightened.borrowed },
            { key: "o", label: "Optimising", policy: "optimising", figure: F.incidenceTightened.optimising },
          ]}
        />
        <IntervalDotPlot
          title="Normal funding: no failure observed"
          reading="No rule policy missed a payment; each dashed line runs to the one-sided 95% upper bound."
          xLabel="Trials with a missed payment, % of trials"
          rows={[
            { key: "n", label: "Never sells", policy: "never-sells", figure: F.incidenceNormal.never },
            { key: "w", label: "Waterfall", policy: "waterfall", figure: F.incidenceNormal.waterfall },
            { key: "b", label: "Buffer", policy: "buffer", figure: F.incidenceNormal.buffer },
            { key: "bb", label: "Borrowed buffer", policy: "borrowed-buffer", figure: F.incidenceNormal.borrowed },
            { key: "o", label: "Optimising", policy: "optimising", figure: F.incidenceNormal.optimising },
          ]}
        />
        <ResourceBars
          title="Opening position"
          reading="At the open, free and pledged assets sit above the payment line and repo borrowing below it."
          bars={[
            {
              key: "open",
              label: "Treasuries and cash",
              above: [
                { key: "cash", label: "Free cash", state: "free", figure: F.opening.freeCash },
                { key: "tf", label: "Unencumbered Treasuries", state: "free", figure: F.opening.treasuriesFree },
                { key: "tp", label: "Treasuries in the repo pool", state: "pledged", figure: F.opening.treasuriesPool },
                { key: "ti", label: "Treasuries posted as independent amount", state: "pledged", figure: F.opening.treasuriesIa },
              ],
              below: [{ key: "repo", label: "Repo borrowing", state: "owed", figure: F.opening.repo }],
            },
            {
              key: "eq",
              label: "Equities",
              above: [{ key: "eq", label: "Equity portfolio", state: "free", figure: F.opening.equities }],
              below: [],
            },
          ]}
        />
        <DayTimeline
          title="Headroom through the horizon (illustrative)"
          reading="Illustrative values, not a published result: headroom narrows after funding tightens and crosses the line at the second term maturity."
          horizon={F.opening.horizon.value as number}
          headroom={F.illHeadroom}
          flows={F.illFlows}
          deadlines={[
            { day: 5, label: "Funding tightens" },
            { day: 10, label: "Term repo due" },
            { day: 20, label: "Term repo due" },
          ]}
          failureDay={20}
        />
        <SurvivalCurve
          title="Trials still meeting every payment (illustrative)"
          reading="Illustrative values, not a published result: most failures fall in the days after funding tightens."
          horizon={F.opening.horizon.value as number}
          series={F.illSurvival}
          yDomain={[0.98, 1]}
        />
        <Distribution
          title="Smallest headroom in each trial (illustrative)"
          reading="Illustrative values, not a published result: trials left of the payment line miss a payment."
          bins={F.illBins}
          xUnit="usd_m"
          xLabel="Smallest headroom over the horizon, USD millions"
          threshold={0}
          markers={[{ label: "Median", figure: F.illMedian }]}
        />
        <HeatGrid
          title="Least severe failing shock found (illustrative)"
          reading="Illustrative values, not a published result: as funding tightens, a smaller market shock is enough to cause a missed payment."
          rows={F.illRows}
          cols={F.illCols}
          cells={F.illCells}
          rowTitle="Overnight rollover"
          colTitle="Repo haircut and term renewal"
        />
        <div>
          <h3 className="mb-h3">Small multiples</h3>
          <SmallMultiples
            label="Failure incidence by leverage, severe funding"
            minWidth={420}
            items={F.severeByLeverage.map((p) => ({
              key: p.key,
              content: (
                <IntervalDotPlot
                  title={`${p.title}, severe funding`}
                  reading="Share of trials with a missed payment."
                  xMax={1}
                  rows={[
                    { key: "w", label: "Waterfall", policy: "waterfall", figure: p.waterfall },
                    { key: "b", label: "Buffer", policy: "buffer", figure: p.buffer },
                    { key: "bb", label: "Borrowed buffer", policy: "borrowed-buffer", figure: p.borrowed },
                  ]}
                />
              ),
            }))}
          />
        </div>
      </section>
    </div>
  );
}
