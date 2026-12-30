/*
  Hidden reference page at /_system (not in navigation, noindex). Every kit component with real
  published figures, so each view can copy the usage. Nothing here is typed in: figures come from
  the stress and funding datasets.
*/
import { ArrowRightIcon } from "@phosphor-icons/react";
import { useEffect, useMemo, useState } from "react";
import { useSelection, type Selection, SelectionBar } from "../../app/selection";
import { useDataset } from "../../data/core";
import type { FundingData } from "../../data/funding";
import type { StressCell, StressData } from "../../data/stress";
import {
  Button,
  Comparison,
  DataTable,
  DatasetGate,
  Disclosure,
  Empty,
  LinkButton,
  Loading,
  LoadError,
  Metric,
  Note,
  Opening,
  Pick,
  POLICIES,
  POLICY_MARKER,
  Scrubber,
  Section,
  Switch,
  Swatch,
  Tally,
  Unavailable,
  formatUsdM,
  markerPath,
  policyStroke,
  sourceAttrs,
  type Column,
  type PolicyKey,
} from "../../ui";
import "./system.css";

/* Selection slugs to stress dataset keys (keys never reach the page). */
const FUND_KEY: Record<Selection["fund"], string> = {
  reference: "lev14-cash10",
  "leverage-2.4": "lev24-cash10",
  "leverage-4.4": "lev44-cash10",
  "leverage-6.4": "lev64-cash10",
  "cash-5": "lev14-cash5",
  "cash-20": "lev14-cash20",
};
const MARKET_KEY: Record<Selection["market"], string> = {
  "full-sample": "full",
  "rate-stressed": "rate_stressed",
  "equity-stressed": "equity_stressed",
};
const POLICY_KEY: Record<PolicyKey, string> = {
  "never-sells": "no_sales",
  waterfall: "waterfall",
  buffer: "buffer",
  "borrowed-buffer": "borrowed_buffer",
  optimising: "rolling_horizon",
};
const cellKey = (s: Selection) => `${FUND_KEY[s.fund]}|${s.funding}|${MARKET_KEY[s.market]}|student_t|${POLICY_KEY[s.policy]}`;

function useNoIndex() {
  useEffect(() => {
    const meta = document.createElement("meta");
    meta.name = "robots";
    meta.content = "noindex, nofollow";
    document.head.appendChild(meta);
    return () => meta.remove();
  }, []);
}

function Gallery({ stress, funding }: { stress: StressData; funding: FundingData }) {
  const { selection } = useSelection();
  const cells = useMemo(() => new Map(stress.cells.map((c) => [c.key, c])), [stress]);
  const available = (s: Selection) => cells.has(cellKey(s));
  const cell = cells.get(cellKey(selection));
  const at = (s: Partial<Selection>) => cells.get(cellKey({ ...selection, ...s }));

  // Fixed reference cases for the gallery: severe lending, rate-stressed market, reference fund.
  const ref = (policy: PolicyKey, funding: Selection["funding"] = "severe") =>
    cells.get(cellKey({ fund: "reference", funding, market: "rate-stressed", policy })) as StressCell;
  const severeWaterfall = ref("waterfall");
  const tightBuffer = ref("buffer", "tightened");
  const noFailure = cells.get(cellKey({ fund: "reference", funding: "tightened", market: "full-sample", policy: "buffer" })) as StressCell;

  const [policy, setPolicy] = useState<PolicyKey>("waterfall");
  const [regime, setRegime] = useState("severe");
  const [day, setDay] = useState(0);

  const timeline = funding.timelines.find((t) => t.funding.key === "severe" && t.policy.key === "no_sales");
  const days = timeline?.ledger?.days ?? [];
  const lastDay = days.length ? days[days.length - 1].day : 30;
  const firstDay = days[0]?.day ?? 0;
  const shownDay = Math.min(lastDay, Math.max(firstDay, day));
  const today = days.find((d) => d.day === shownDay) ?? days[0];
  const failureDay = timeline?.outcome.failure_day?.value ?? null;

  const lendingItems = (["normal", "tightened", "severe"] as const).flatMap((f) => {
    const c = at({ funding: f });
    return c ? [{ label: `${f.charAt(0).toUpperCase()}${f.slice(1)} lending`, figure: c.failure.contractual, current: f === selection.funding, id: f }] : [];
  });

  const policyItems = POLICIES.map((p) => {
    const c = ref(p.value);
    return c ? { label: p.label, figure: c.failure.contractual, current: p.value === policy, id: p.value } : null;
  }).filter((x): x is NonNullable<typeof x> => x !== null);

  type Row = { policy: string; key: string } & Record<string, unknown>;
  const rows: Row[] = POLICIES.map((p) => {
    const c = ref(p.value);
    return {
      key: p.value,
      policy: p.label,
      incidence: c?.failure.contractual,
      survival: c?.survival.atHorizon,
      q05: c?.headroom.q05,
    };
  }).filter((r) => r.incidence) as Row[];
  const columns: Column<Row>[] = [
    { key: "policy", header: "Policy" },
    { key: "incidence", header: "Payment missed, share of trials" },
    { key: "survival", header: "No failure through day 30" },
    { key: "q05", header: "Lowest headroom, 1 trial in 20 (USD m)", num: { bare: true } },
  ];

  return (
    <>
      <Opening
        title="How often does the fund miss a payment?"
        lede="Reference fund under severe lending in a rate-stressed market. Each mark is one in 1,000 modelled 30-day outcomes."
        actions={
          <>
            <LinkButton to="/stress" variant="primary">
              Stress results
              <ArrowRightIcon size={16} weight="bold" aria-hidden />
            </LinkButton>
            <LinkButton to="/funding">How a day settles</LinkButton>
          </>
        }
        answer={
          <Metric
            size="lead"
            label="Payment or delivery missed within 30 business days, waterfall policy"
            figure={severeWaterfall.failure.contractual}
            tally
            compare={<Comparison title="Same conditions, other policies" items={policyItems} />}
          />
        }
      />

      <Section
        title="Metrics in every status"
        reading="A computed share, a share under 1 in 1,000, no failure observed, an amount, and a combination that was not computed."
        layout="wide"
      >
        <div className="sys-metrics">
          <Metric label="Payment missed, tightened lending, buffer policy" figure={tightBuffer.failure.contractual} tally />
          <Metric label="Payment missed, full-sample market, buffer policy" figure={noFailure.failure.contractual} tally />
          <Metric
            label="Lowest headroom, 1 trial in 20 ends lower"
            figure={severeWaterfall.headroom.q05}
            gloss="Lowest point of free cash less overdue payments over 30 days"
          />
          <Metric label="Day-by-day survival curve" figure={stress.survivalCurve} />
        </div>
      </Section>

      <Section
        title="Conditions shared by every view"
        reading="Fund, lender behaviour, market and policy travel in the address bar. Combinations without results read Not computed."
        layout="aside"
        side={<Note lead="Under 768px">The conditions fold into one line of plain words with a Change button.</Note>}
      >
        <div className="sys-stack">
          <SelectionBar availability={available} />
          {cell ? (
            <Metric
              label="Payment missed within 30 business days"
              figure={cell.failure.contractual}
              compare={<Comparison title="Same fund, market and policy" items={lendingItems} />}
            />
          ) : (
            <Unavailable height={200}>No published result for these conditions. The button above moves to the nearest computed conditions.</Unavailable>
          )}
        </div>
      </Section>

      <Section title="Choices" reading="Switch for a few short options, Pick for long lists. Unavailable options stay visible and cannot be chosen." layout="split">
        <div className="sys-stack">
          <Switch
            legend="Lender behaviour"
            value={regime}
            onChange={setRegime}
            options={[
              { value: "normal", label: "Normal" },
              { value: "tightened", label: "Tightened" },
              { value: "severe", label: "Severe" },
            ]}
          />
          <Switch
            legend="Policy"
            value={policy}
            onChange={(v) => setPolicy(v as PolicyKey)}
            options={POLICIES.map((p) => ({ value: p.value, label: p.label, disabled: !ref(p.value) }))}
          />
        </div>
        <div className="sys-stack">
          <Pick
            label="Policy"
            value={policy}
            onChange={(v) => setPolicy(v as PolicyKey)}
            options={POLICIES.map((p) => ({ value: p.value, label: p.label, disabled: p.value === "optimising" && !ref(p.value) }))}
          />
          <div className="sys-row">
            <Button variant="primary">Primary action</Button>
            <Button>Quiet</Button>
            <Button variant="plain">Plain</Button>
            <Button disabled>Unavailable</Button>
          </div>
        </div>
      </Section>

      <Section
        title="Day by day"
        reading="The scrubber steps through a flat-market case: reference fund, severe lending, a policy that never sells."
        layout="aside"
        side={
          today && (
            <Metric
              label={`Free cash at the close of day ${today.day}`}
              figure={today.free_cash}
              tone="liquid"
              gloss={failureDay !== null && today.day >= failureDay ? "Payment missed on this day" : "All payments met so far"}
            />
          )
        }
      >
        <Scrubber
          value={shownDay}
          min={firstDay}
          max={lastDay}
          onChange={setDay}
          markers={failureDay !== null ? [{ day: failureDay, label: "Payment missed", tone: "stress" }] : []}
        />
        {timeline?.outcome.unmet_amount && (
          <p className="sys-inline">
            Short by{" "}
            <span className="mb-figure sys-ember" {...sourceAttrs(timeline.outcome.unmet_amount)}>
              {formatUsdM(timeline.outcome.unmet_amount.value ?? 0)}
            </span>{" "}
            on day {failureDay}.
          </p>
        )}
      </Section>

      <Section title="Countable shares" reading="Per 100 for large shares, per 1,000 otherwise. Outlined marks reach the upper end of the interval." layout="split">
        <Tally figure={ref("never-sells").failure.contractual} per={100} />
        <Tally figure={tightBuffer.failure.contractual} />
      </Section>

      <Section title="Exact figures" reading="Every chart keeps an accessible table, usually inside a Disclosure." layout="stack">
        <DataTable caption="Severe lending, rate-stressed market, reference fund" columns={columns} rows={rows} rowKey="key" current={policy} note="Shares of 8,000 trials or the stated sample; 95% intervals in the stress view." />
        <Disclosure>
          <DataTable caption="Same figures, caption hidden" hideCaption columns={columns} rows={rows} rowKey="key" />
        </Disclosure>
        <Disclosure summary="How a failure is counted">
          <p>A failure is a contractual payment or collateral delivery not met by the deadline. A liquidity failure, not insolvency.</p>
        </Disclosure>
      </Section>

      <Section title="Series, states and severity" reading="Policies by dash and marker, emphasis by ink; pledged collateral hatched; reverse-stress severity in five steps." layout="wide">
        <div className="sys-tokens">
          <svg viewBox="0 0 420 170" className="sys-series" role="img" aria-label="Line styles of the five policies">
            {POLICIES.map((p, i) => {
              const y = 18 + i * 32;
              const on = p.value === policy;
              return (
                <g key={p.value}>
                  <path d={`M8,${y}H250`} fill="none" style={policyStroke(p.value, on)} />
                  <path
                    d={markerPath(POLICY_MARKER[p.value], 250, y)}
                    fill={POLICY_MARKER[p.value] === "ring" ? "var(--bg)" : on ? "var(--series-on)" : "var(--series-off)"}
                    stroke={on ? "var(--series-on)" : "var(--series-off)"}
                    strokeWidth={1.5}
                  />
                  <text x={266} y={y} dy="0.32em" className={on ? "sys-label is-on" : "sys-label"}>
                    {p.label}
                  </text>
                </g>
              );
            })}
          </svg>
          <ul className="sys-keys">
            <li>
              <Swatch state="free" />
              Free to use
            </li>
            <li>
              <Swatch state="pledged" />
              Pledged
            </li>
            <li>
              <Swatch state="owed" />
              Obligation due
            </li>
            <li>
              <Swatch state="fail" />
              Shortfall
            </li>
            <li>
              <Swatch state="none" />
              Not computed
            </li>
          </ul>
          <div className="sys-ramp" role="img" aria-label="Severity from most fragile to most resilient">
            {[1, 2, 3, 4, 5].map((n) => (
              <span key={n} style={{ background: `var(--sev-${n})` }} />
            ))}
            <p>
              <span>Most fragile</span>
              <span>Most resilient</span>
            </p>
          </div>
        </div>
      </Section>

      <Section title="Loading, empty and error" reading="Placeholders keep the shape of the content they stand in for and hold still." layout="split">
        <Loading shape="metric" />
        <div className="sys-stack">
          <Empty>No failure to show for these conditions.</Empty>
          <LoadError />
          <Note tone="stress" lead="Every trial fails">With a policy that never sells and severe lending, every trial misses a payment.</Note>
        </div>
      </Section>
    </>
  );
}

export default function System() {
  useNoIndex();
  const stress = useDataset<StressData>("stress");
  const funding = useDataset<FundingData>("funding");
  const both = {
    loading: stress.loading || funding.loading,
    error: stress.error ?? funding.error,
    data: stress.data && funding.data ? { stress: stress.data, funding: funding.data } : undefined,
  };
  return (
    <div className="sys">
      <DatasetGate state={both} shape="opening">
        {(d) => <Gallery stress={d.stress} funding={d.funding} />}
      </DatasetGate>
    </div>
  );
}
