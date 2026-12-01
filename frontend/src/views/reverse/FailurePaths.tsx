/*
  A reported failing shock followed day by day to the missed payment: free cash through the
  horizon, the failure read across the headroom line, and the daily record.
*/
import { scaleLinear } from "d3-scale";
import { area, curveStepAfter, line } from "d3-shape";
import { AxisBottom, AxisLeft, ChartFrame, HeadroomRule } from "../../charts";
import type { Figure } from "../../data/core";
import type { Replay, ReplayDay, ReverseData } from "../../data/reverse";
import { DataTable, Disclosure, Num, Select, formatDay, formatValue, sourceAttrs } from "../../ui";

type Props = {
  data: ReverseData;
  horizon: Figure;
  selected: string;
  onSelect: (key: string) => void;
  headingId: string;
};

const usdDigits = (v: number | null) => (v !== null && Math.abs(v) < 0.1 ? 4 : 2);

function FreeCashChart({ replay, horizon, onset }: { replay: Replay; horizon: number; onset: Figure | undefined }) {
  const days = replay.days.filter((d) => d.day.value !== null && d.freeCash.value !== null);
  const failDay = replay.failure.day.value;
  const max = Math.max(1, ...days.map((d) => d.freeCash.value as number));
  type P = { day: number; v: number; d: ReplayDay };
  const pts: P[] = days.map((d) => ({ day: d.day.value as number, v: d.freeCash.value as number, d }));
  const ext = pts.length ? [...pts, { ...pts[pts.length - 1], day: pts[pts.length - 1].day + 1 }] : [];
  return (
    <ChartFrame
      title="Free cash until the missed payment"
      reading="Free cash at each close from the opening to the day of the missed payment, against the line of zero free cash; the record ends on the failure day."
      height={(w) => Math.min(380, Math.max(260, w * 0.34))}
      margin={{ top: 36, right: 16, bottom: 52, left: 60 }}
      minWidth={520}
      table={
        <DataTable
          caption="Free cash at each close, USD millions"
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day", num: { bare: true } },
            { key: "cash", header: "Free cash, USD millions", align: "right", num: { bare: true } },
            { key: "nav", header: "NAV, USD millions", align: "right", num: { bare: true } },
          ]}
          rows={days.map((d) => ({ key: String(d.day.value), day: d.day, cash: d.freeCash, nav: d.nav }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear().domain([1, horizon + 1]).range([0, innerWidth]);
        const y = scaleLinear().domain([0, max]).range([innerHeight, 0]).nice();
        const step = innerWidth / horizon;
        const a = area<P>().x((p) => x(p.day)).y0(y(0)).y1((p) => y(p.v)).curve(curveStepAfter)(ext) ?? "";
        const l = line<P>().x((p) => x(p.day)).y((p) => y(p.v)).curve(curveStepAfter)(ext) ?? "";
        const ticks = x.ticks(Math.min(horizon, 10)).filter((d) => d >= 1 && d <= horizon && Number.isInteger(d));
        const onsetDay = onset?.value ?? null;
        return (
          <>
            <AxisLeft scale={y} ticks={y.ticks(5)} format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })} label="Free cash, USD millions" innerWidth={innerWidth} innerHeight={innerHeight} grid />
            {onsetDay !== null && (
              <g className="mb-tl__deadline" {...(onset ? sourceAttrs(onset) : {})}>
                <line x1={x(onsetDay)} x2={x(onsetDay)} y1={-10} y2={innerHeight} />
                <text x={x(onsetDay) + 4} y={-14}>
                  Shock begins
                </text>
              </g>
            )}
            <path className="reverse-path__area" d={a} />
            <path className="mb-tl__line" d={l} />
            {pts.map((p) => (
              <rect key={p.day} {...sourceAttrs(p.d.freeCash)} className="mb-tl__hit" x={x(p.day)} width={step} y={0} height={innerHeight}>
                <title>{`${formatDay(p.day)}: free cash ${formatValue(p.v, "usd_m")}`}</title>
              </rect>
            ))}
            <HeadroomRule y={y(0)} x2={innerWidth} label="No free cash" />
            {failDay !== null && (
              <g className="mb-tl__fail" {...sourceAttrs(replay.failure.day)}>
                <line x1={x(failDay) + step / 2} x2={x(failDay) + step / 2} y1={0} y2={innerHeight} />
                <text x={x(failDay) + step / 2 + (failDay > horizon / 2 ? -6 : 6)} y={14} textAnchor={failDay > horizon / 2 ? "end" : "start"}>
                  {`Payment missed, ${formatDay(failDay).toLowerCase()}`}
                </text>
              </g>
            )}
            <AxisBottom
              scale={Object.assign((d: number) => x(d) + step / 2, { ticks: x.ticks, range: x.range })}
              ticks={ticks}
              format={(d) => String(d)}
              label="Business day"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}

function FailureAcross({ replay }: { replay: Replay }) {
  const f = replay.failure;
  const solvent = f.nav.value !== null && f.nav.value > 0;
  return (
    <div className="reverse-fail" aria-label="The missed payment against available resources">
      <div className="reverse-fail__above">
        <p className="reverse-fail__side">Available at the deadline</p>
        <dl className="reverse-fail__list">
          <div>
            <dt>Free cash</dt>
            <dd>
              <Num figure={f.freeCash} size="large" />
            </dd>
          </div>
          <div>
            <dt>Free securities after haircut</dt>
            <dd>
              <Num figure={f.freeInventory} size="large" />
            </dd>
          </div>
        </dl>
      </div>
      <div className="reverse-detail__line is-crossed reverse-fail__line">
        <span>Payment line crossed</span>
      </div>
      <div className="reverse-fail__below">
        <p className="reverse-fail__side">
          {f.obligation.label} to {f.counterparty.label}, business day <Num figure={f.day} bare />
        </p>
        <dl className="reverse-fail__list">
          <div>
            <dt>Amount due</dt>
            <dd>
              <Num figure={f.amount} size="large" digits={usdDigits(f.amount.value)} />
            </dd>
          </div>
          <div>
            <dt>Unmet at the deadline</dt>
            <dd>
              <Num figure={f.unmet} size="large" digits={usdDigits(f.unmet.value)} />
            </dd>
          </div>
        </dl>
      </div>
      <p className="reverse-fail__nav">
        NAV at failure <Num figure={f.nav} />
        {solvent ? ": a liquidity failure while the fund is solvent, not insolvency." : "."}
      </p>
    </div>
  );
}

export function FailurePaths({ data, horizon, selected, onSelect, headingId }: Props) {
  const replay = data.replays.find((r) => r.key === selected) ?? data.replays[0];
  const onset = data.domain.text.flatMap((p) => Object.entries(p.figures)).find(([k]) => k === "onset")?.[1];
  if (!replay) return <p className="mb-empty">No failure path is published for this view.</p>;
  return (
    <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-6)" }}>
      <div className="reverse-path__select">
        <Select label="Failure path" value={replay.key} options={data.replays.map((r) => ({ value: r.key, label: r.label }))} onChange={onSelect} />
      </div>
      <div className="reverse-path__context">
        <p className="reverse-path__case" id={`${headingId}-case`}>
          {replay.fund.label}, {replay.policy.label} policy, shock {replay.ramp.label.toLowerCase()}, severity <Num figure={replay.severity} />
        </p>
        <p className="mb-small">Funding terms: {replay.funding.label}.</p>
        <p className="mb-small">{replay.statement}</p>
      </div>
      <div className="mb-split">
        <FreeCashChart replay={replay} horizon={horizon.value ?? replay.days.length} onset={onset} />
        <FailureAcross replay={replay} />
      </div>
      <Disclosure summary="Day-by-day record">
        <DataTable
          caption="Day-by-day record of the selected failure path"
          hideCaption
          rowKey="key"
          columns={[
            { key: "day", header: "Business day", num: { bare: true } },
            { key: "cash", header: "Free cash, USD m", align: "right", num: { bare: true } },
            { key: "nav", header: "NAV, USD m", align: "right", num: { bare: true } },
            { key: "eq", header: "Equity change", align: "right" },
            { key: "r3", header: "3-month rate", align: "right" },
            { key: "r10", header: "10-year rate", align: "right" },
            {
              key: "due",
              header: "Payments due",
              render: (r) => (
                <ul className="reverse-path__due">
                  {(r.d as ReplayDay).obligations.map((o, i) => (
                    <li key={i} className={o.met ? undefined : "is-missed"}>
                      {o.kind.label}, {o.counterparty.label}: <Num figure={o.amount} digits={usdDigits(o.amount.value)} />
                      {o.met ? "" : ", missed"}
                    </li>
                  ))}
                </ul>
              ),
            },
            { key: "dec", header: "Decisions", render: (r) => (r.d as ReplayDay).decisions.map((x) => x.label).join(", ") },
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
          note="USD millions; rates are zero rates at the close; equity change is measured from the opening."
        />
      </Disclosure>
    </div>
  );
}
