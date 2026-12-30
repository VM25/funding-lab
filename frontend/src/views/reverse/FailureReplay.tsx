/*
  A reported failing shock followed day by day to the missed payment. The kit's Runway draws
  free cash and the obligations falling due; a scrubber steps through the days; under the chart
  the chosen day is read out (the market, what fell due, what the policy did), and the deadline
  itself sets what was available against what was owed. The full record is behind a disclosure.
*/
import { useEffect, useState } from "react";
import { Runway } from "../../charts";
import type { Figure } from "../../data/core";
import type { Replay, ReplayDay, ReverseData } from "../../data/reverse";
import {
  DataTable,
  Disclosure,
  NEGLIGIBLE_TEXT,
  Num,
  Pick,
  Scrubber,
  formatDay,
  isNegligibleUnmet,
  sourceAttrs,
} from "../../ui";
import { usdDigits } from "./model";

type Props = {
  data: ReverseData;
  horizon: Figure;
  selected: string;
  onSelect: (key: string) => void;
};

function Usd({ figure }: { figure: Figure }) {
  return <Num figure={figure} digits={usdDigits(figure.value)} />;
}

function DayRead({ day }: { day: ReplayDay }) {
  return (
    <div className="reverse-replay__day">
      <h4 className="reverse-replay__h">
        <span className="mb-figure" {...sourceAttrs(day.day)}>
          {formatDay(day.day.value ?? 0)}
        </span>
        {day.failureDay && <span className="reverse-replay__flag"> payment missed</span>}
      </h4>
      <dl className="reverse-replay__facts">
        <div>
          <dt>Free cash at the close</dt>
          <dd className="is-liquid">
            <Usd figure={day.freeCash} />
          </dd>
        </div>
        <div>
          <dt>Net asset value</dt>
          <dd>
            <Num figure={day.nav} />
          </dd>
        </div>
        <div>
          <dt>Equity index since the opening</dt>
          <dd>
            <Num figure={day.equityChange} digits={2} />
          </dd>
        </div>
        <div>
          <dt>3-month and 10-year rates</dt>
          <dd>
            <Num figure={day.rate3m} digits={2} />, <Num figure={day.rate10y} digits={2} />
          </dd>
        </div>
      </dl>
    </div>
  );
}

function DueRead({ day }: { day: ReplayDay }) {
  return (
    <div className="reverse-replay__due">
      <h4 className="reverse-replay__h">Falling due</h4>
      <ul className="reverse-replay__list">
        {day.obligations.map((o, i) => (
          <li key={i} className={o.met ? undefined : "is-missed"}>
            <span>
              {o.kind.label}, {o.counterparty.label}
            </span>
            <span className="reverse-replay__amt">
              <Usd figure={o.amount} />
              {o.met ? "" : " missed"}
            </span>
          </li>
        ))}
      </ul>
      <h4 className="reverse-replay__h reverse-replay__h--gap">Policy actions</h4>
      <p className="reverse-replay__acts">{day.decisions.length ? day.decisions.map((d) => d.label).join(", ") : "None"}</p>
    </div>
  );
}

function Deadline({ replay }: { replay: Replay }) {
  const f = replay.failure;
  const solvent = f.nav.value !== null && f.nav.value > 0;
  const negligible = isNegligibleUnmet(f.unmet.value);
  return (
    <div className="reverse-replay__deadline">
      <h4 className="reverse-replay__h">At the deadline</h4>
      <p className="reverse-replay__owed">
        {f.obligation.label} to {f.counterparty.label}
      </p>
      <dl className="reverse-replay__ledger">
        <div>
          <dt>Owed</dt>
          <dd>
            <Usd figure={f.amount} />
          </dd>
        </div>
        <div>
          <dt>Free cash on hand</dt>
          <dd className="is-liquid">
            <Usd figure={f.freeCash} />
          </dd>
        </div>
        <div>
          <dt>Free securities after haircut</dt>
          <dd>
            <Usd figure={f.freeInventory} />
          </dd>
        </div>
        <div className="is-short">
          <dt>Short</dt>
          <dd>{negligible ? <span {...sourceAttrs(f.unmet)}>{NEGLIGIBLE_TEXT}</span> : <Usd figure={f.unmet} />}</dd>
        </div>
      </dl>
      <p className="reverse-replay__nav">
        Net asset value at the failure <Num figure={f.nav} />
        {solvent ? ". A missed payment while net asset value is positive: a liquidity failure, not insolvency." : "."}
      </p>
    </div>
  );
}

export function FailureReplay({ data, horizon, selected, onSelect }: Props) {
  const replay = data.replays.find((r) => r.key === selected) ?? data.replays[0];
  const failDay = replay?.failure.day.value ?? 1;
  const firstDay = replay?.days[0]?.day.value ?? 1;
  const [day, setDay] = useState<number>(failDay);
  useEffect(() => setDay(failDay), [replay?.key, failDay]);

  if (!replay) return <p className="mb-empty">No failure path is published for this view.</p>;

  const onset = data.domain.text.flatMap((p) => Object.entries(p.figures)).find(([k]) => k === "onset")?.[1];
  const shocked = (replay.severity.value ?? 0) > 0;
  const current = replay.days.find((d) => d.day.value === day) ?? replay.days[replay.days.length - 1];
  const hz = horizon.value ?? 30;

  const obligations = replay.days.flatMap((d) =>
    d.obligations.map((o, i) => ({
      key: `${d.day.value}-${i}`,
      day: d.day.value ?? 0,
      amount: o.amount,
      label: o.kind.label,
      party: o.counterparty.label,
      status: o.met ? "met" : "failed",
      statusLabel: o.met ? "Met" : "Missed",
    })),
  );

  return (
    <div className="reverse-replay">
      <div className="reverse-replay__pick">
        <Pick label="Failure path" value={replay.key} onChange={onSelect} options={data.replays.map((r) => ({ value: r.key, label: r.label }))} />
        <p className="reverse-replay__case">
          {replay.fund.label}, {replay.policy.label} policy, shock {replay.ramp.label.toLowerCase()}, severity <Num figure={replay.severity} />.{" "}
          <span className="reverse-replay__terms">Funding terms: {replay.funding.label}.</span>
        </p>
      </div>

      <Runway
        title="Free cash until the missed payment"
        reading={`Free cash at each close, from the opening to ${formatDay(failDay).toLowerCase()}, when ${replay.failure.obligation.label.toLowerCase()} to ${replay.failure.counterparty.label} was missed.`}
        level={3}
        horizon={hz}
        days={replay.days.map((d) => ({ day: d.day.value ?? 0, cash: d.freeCash }))}
        obligations={obligations}
        failure={{
          day: failDay,
          due: replay.failure.amount,
          cash: replay.failure.freeCash,
          unmet: replay.failure.unmet,
          label: replay.failure.obligation.label,
          party: replay.failure.counterparty.label,
        }}
        events={shocked && onset?.value != null ? [{ day: onset.value, label: "Shock begins" }] : []}
        day={day}
        onDayChange={(d) => d !== null && setDay(Math.max(firstDay, Math.min(failDay, d)))}
        note={replay.statement}
      />

      {/* Local wrapper: a 2px inline inset keeps the scrubber's end carriage inside the column. */}
      <div className="reverse-replay__scrub">
        <Scrubber
          value={day}
          min={firstDay}
          max={failDay}
          onChange={setDay}
          markers={[
            ...(shocked && onset?.value != null && onset.value <= failDay ? [{ day: onset.value, label: "Shock begins" }] : []),
            { day: failDay, label: "Payment missed", tone: "stress" as const },
          ]}
        />
      </div>

      <div className="reverse-replay__read">
        {current && <DayRead day={current} />}
        {current && <DueRead day={current} />}
        <Deadline replay={replay} />
      </div>

      <Disclosure summary="Day-by-day record">
        <DataTable
          caption="Day-by-day record of the selected failure path"
          hideCaption
          rowKey="key"
          current={String(day)}
          columns={[
            { key: "day", header: "Business day", num: { bare: true } },
            { key: "cash", header: "Free cash, USD m", align: "right", num: { bare: true } },
            { key: "nav", header: "Net asset value, USD m", align: "right", num: { bare: true } },
            { key: "eq", header: "Equity change", align: "right" },
            { key: "r3", header: "3-month rate", align: "right" },
            { key: "r10", header: "10-year rate", align: "right" },
            {
              key: "due",
              header: "Payments due",
              render: (r) => (
                <ul className="reverse-replay__cell">
                  {(r.d as ReplayDay).obligations.map((o, i) => (
                    <li key={i} className={o.met ? undefined : "is-missed"}>
                      {o.kind.label}, {o.counterparty.label}: <Usd figure={o.amount} />
                      {o.met ? "" : ", missed"}
                    </li>
                  ))}
                </ul>
              ),
            },
            { key: "dec", header: "Policy actions", render: (r) => (r.d as ReplayDay).decisions.map((x) => x.label).join(", ") },
          ]}
          rows={replay.days.map((d) => ({
            key: String(d.day.value),
            day: d.day,
            cash: d.freeCash,
            nav: d.nav,
            eq: d.equityChange,
            r3: d.rate3m,
            r10: d.rate10y,
            d,
          }))}
          note="USD millions; rates are zero rates at the close; the equity change is measured from the opening."
        />
      </Disclosure>
    </div>
  );
}
