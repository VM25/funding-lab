/*
  A published scenario followed day by day under every policy: the market move on top, each
  policy's headroom below against the payment line, one day cursor across both, a scrubber with
  play, and the position of every policy at the close of the chosen day.
*/
import { useMemo, useState, type ReactNode } from "react";
import type { Replay, StressScenariosData } from "../../data/stress-scenarios";
import type { Figure } from "../../data/core";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { PathLines, PolicySwatch, useWidth } from "../../charts";
import { DatasetGate, DataTable, Note, Scrubber, Section, formatDay, sourceAttrs, NEGLIGIBLE_TEXT, type ScrubberMarker } from "../../ui";
import { dayFigure, POLICY_KEY, POLICY_SLUG } from "./model";

const lowerFirst = (t: string) => (t ? t.charAt(0).toLowerCase() + t.slice(1) : t);

function firstFailure(r: Replay): number | undefined {
  const days = r.policies.flatMap((p) => (p.outcome.failed && p.outcome.failureDay?.value != null ? [p.outcome.failureDay.value] : []));
  return days.length ? Math.min(...days) : undefined;
}

function Cases({ sd, value, onChange }: { sd: StressScenariosData; value: string; onChange: (key: string) => void }) {
  return (
    <fieldset className="stress-cases">
      <legend className="mb-control-label">Scenario</legend>
      {sd.replays.map((r) => {
        const missed = r.policies.filter((p) => p.outcome.failed);
        return (
          <label key={r.key} className={`stress-case${r.key === value ? " is-checked" : ""}`}>
            <input type="radio" name="stress-case" value={r.key} checked={r.key === value} onChange={() => onChange(r.key)} />
            <span className="stress-case__name">{r.scenario.label}</span>
            <span className="stress-case__ctx">
              {r.fund.label}, {r.funding.label.toLowerCase()}, {lowerFirst(r.standby.label).replace(/USD /g, "USD\u00a0")}
            </span>
            <span className="stress-case__out">
              {missed.length === 0
                ? "No policy misses a payment"
                : missed.map((p, i) => (
                    <span key={p.key}>
                      {i > 0 ? "; " : "Missed: "}
                      {p.label}
                      {p.outcome.failureDay && p.outcome.failureDay.value !== null && (
                        <>
                          {" "}
                          on <span {...sourceAttrs(p.outcome.failureDay)}>{formatDay(p.outcome.failureDay.value).toLowerCase()}</span>
                        </>
                      )}
                    </span>
                  ))}
            </span>
          </label>
        );
      })}
    </fieldset>
  );
}

function DayTable({ replay, day }: { replay: Replay; day: number }) {
  const rows = useMemo(
    () =>
      replay.policies.map((p) => {
        const fdFig: Figure | undefined = p.outcome.failed ? p.outcome.failureDay : undefined;
        const fd = fdFig?.value ?? undefined;
        let status: ReactNode = "Paying";
        if (fd !== undefined && day === fd)
          status = `Missed: ${[p.outcome.obligation?.label, p.outcome.party?.label].filter(Boolean).join(" to ")}${p.outcome.numericalScale ? `, ${NEGLIGIBLE_TEXT.toLowerCase()}` : ""}`;
        else if (fdFig && fd !== undefined && day > fd)
          status = (
            <>
              Failed on <span {...sourceAttrs(fdFig)}>{formatDay(fd).toLowerCase()}</span>
            </>
          );
        return {
          key: p.key,
          label: p.label,
          freeCash: dayFigure(p.freeCash, day),
          headroom: dayFigure(p.headroom, day),
          nav: dayFigure(p.nav, day),
          status,
          failing: fd !== undefined && day >= fd,
        };
      }),
    [replay, day],
  );
  return (
    <DataTable
      caption={`Position at the close of ${formatDay(day).toLowerCase()}, USD millions`}
      rowKey="key"
      columns={[
        {
          key: "label",
          header: "Policy",
          render: (r) => (
            <span className="stress-pol">
              <PolicySwatch policy={r.key} />
              {r.label}
            </span>
          ),
        },
        { key: "freeCash", header: "Free cash", align: "right", num: { bare: true } },
        { key: "headroom", header: "Headroom", align: "right", num: { bare: true } },
        { key: "nav", header: "Net asset value", align: "right", num: { bare: true } },
        { key: "status", header: "Status", render: (r) => <span className={r.failing ? "stress-daystatus is-ember" : "stress-daystatus"}>{r.status}</span> },
      ]}
      rows={rows}
      note="After a missed payment nothing further settles, so later days read Not applicable."
    />
  );
}

function Explorer({ sd, horizon }: { sd: StressScenariosData; horizon: number }) {
  const { selection, setSelection } = useSelection();
  const [key, setKey] = useState(sd.replays[0].key);
  const replay = sd.replays.find((r) => r.key === key) ?? sd.replays[0];
  const scenario = sd.scenarios.find((s) => s.key === replay.scenario.key);
  const onset = scenario?.onsetDay.value ?? undefined;
  const fail = firstFailure(replay);
  const [day, setDay] = useState<number>(fail ?? onset ?? 0);

  const choose = (k: string) => {
    setKey(k);
    const next = sd.replays.find((r) => r.key === k);
    if (next) setDay(firstFailure(next) ?? onset ?? 0);
  };

  const [wrap, width] = useWidth<HTMLDivElement>();
  const stressDays: number[] = [];
  for (const p of replay.policies) {
    const d = p.outcome.failed ? p.outcome.failureDay?.value : null;
    if (d != null && !stressDays.includes(d)) stressDays.push(d);
  }
  // Marker labels need about 110px apart on the rail; the start of the move gives way to a
  // missed payment when they would collide (the chart below still marks it).
  const pxPerDay = width > 0 ? width / Math.max(1, horizon) : 0;
  const clear = (d: number) => stressDays.every((s) => Math.abs(s - d) * pxPerDay >= 110);
  const markers: ScrubberMarker[] = [];
  if (onset !== undefined && clear(onset)) markers.push({ day: onset, label: "Move begins", tone: "plain" });
  for (const d of stressDays) markers.push({ day: d, label: "Payment missed", tone: "stress" });

  return (
    <div className="stress-paths" ref={wrap}>
      <div className="stress-paths__top">
        <Cases sd={sd} value={replay.key} onChange={choose} />
        {scenario && <p className="stress-paths__desc">{scenario.description}</p>}
      </div>
      <Scrubber value={day} max={horizon} onChange={setDay} markers={markers} />
      <PathLines
        title="Market move and headroom"
        reading={`${replay.scenario.label}. Market move above; each policy's headroom below, ending in an ember mark where a payment is missed.`}
        market={[
          { key: "eq", label: "Equity index, change since the opening close, %", series: replay.market.equityChange },
          { key: "r5", label: "Five-year Treasury zero rate, %", series: replay.market.fiveYearRate },
        ]}
        lines={replay.policies.map((p) => ({
          key: p.key,
          label: p.label,
          policy: p.key,
          series: p.headroom,
          failureDay: p.outcome.failed ? (p.outcome.failureDay ?? null) : null,
        }))}
        liquidityTitle="Headroom, USD millions"
        events={onset !== undefined ? [{ day: onset, label: "Move begins" }] : []}
        selectedKey={POLICY_KEY[selection.policy]}
        onSelect={(k) => {
          const slug = POLICY_SLUG[k];
          if (slug) setSelection({ policy: slug });
        }}
        day={day}
        onDayChange={(d) => d !== null && setDay(d)}
        note={sd.notes.headroom}
      />
      <DayTable replay={replay} day={day} />
      <Note lead="Optimising policy">{sd.notes.optimising}</Note>
    </div>
  );
}

export function Paths({ horizon }: { horizon: number }) {
  const state = useDataset<StressScenariosData>("stress-scenarios");
  return (
    <Section layout="wide" id="stress-paths" title="How one scenario unfolds, day by day" className="stress-paths-section">
      <DatasetGate state={state} shape="chart">
        {(sd) => (sd.replays.length ? <Explorer sd={sd} horizon={horizon} /> : <p className="stress-quiet">Not computed.</p>)}
      </DatasetGate>
    </Section>
  );
}
