/*
  The opening answer: the month as a cash runway, then the selected day as a clock.
  One day state drives both: the scrubber (with play), the pointer or the arrow keys on the
  runway. The day panel shows free cash before and after the day, and on the day of the missed
  payment what was due against what was in hand.
*/
import { useMemo, useState } from "react";
import { DayClock, Runway, type RunwayFailure } from "../../charts";
import type { Figure } from "../../data/core";
import type { FundingData, Timeline } from "../../data/funding";
import { Empty, Note, Scrubber, formatDay, formatValue, sourceAttrs, type ScrubberMarker } from "../../ui";
import { dayEvents, ledgerDays, policyOf, runwayObligations, type LedgerDay } from "./model";

/**
 * Small amounts (interest, fees) keep four decimals so they do not read as zero. A balance that
 * is zero up to rounding noise (below half of the fourth decimal) keeps two, like any other zero.
 */
export function usdText(f: Figure): string {
  const v = f.value ?? 0;
  const small = Math.abs(v) >= 0.00005 && Math.abs(v) < 0.01;
  return formatValue(v, "usd_m", { digits: small ? 4 : 2 });
}

export function Usd({ figure, className }: { figure: Figure; className?: string }) {
  if (figure.status !== "computed" || figure.value === null) {
    return (
      <span className="funding-none" {...sourceAttrs(figure)}>
        Not computed
      </span>
    );
  }
  return (
    <span className={["mb-figure", className].filter(Boolean).join(" ")} {...sourceAttrs(figure)}>
      {usdText(figure)}
    </span>
  );
}

type Props = { data: FundingData; timeline: Timeline };

export function DayView({ data, timeline }: Props) {
  const days = useMemo(() => (timeline.ledger ? ledgerDays(data, timeline.ledger) : []), [data, timeline]);
  const o = timeline.outcome;
  const failureDay = o.failed ? (o.failure_day?.value ?? undefined) : undefined;
  const lowest = days.reduce<LedgerDay | undefined>((best, d) => (!best || (d.headroom.value ?? 0) < (best.headroom.value ?? 0) ? d : best), undefined);
  const [day, setDay] = useState<number>(failureDay ?? lowest?.day ?? 1);
  const horizon = data.horizon.days.value ?? 30;

  if (!timeline.ledger || days.length === 0) {
    return (
      <Note lead="Outcome only">
        Day-by-day detail is not available for these conditions; the outcome above stands without the path.
      </Note>
    );
  }

  const first = days[0].day;
  const last = days[days.length - 1].day;
  const clamp = (d: number) => Math.min(last, Math.max(first, d));
  const beyond = day > last;
  const current = days.find((d) => d.day === clamp(day)) ?? days[0];
  const previous = days.find((d) => d.day === current.day - 1);
  const raf = timeline.resources_at_failure;
  const isFailureDay = failureDay !== undefined && current.day === failureDay;
  const stressStart = data.horizon.stress_start_day.value;
  const tightens = timeline.funding.key !== "normal" && stressStart !== null;

  const failure: RunwayFailure | null =
    o.failed && failureDay !== undefined && raf && o.unmet_amount
      ? {
          day: failureDay,
          due: raf.amount_due,
          cash: raf.free_cash,
          unmet: o.unmet_amount,
          label: o.obligation?.label,
          party: o.counterparty?.label,
        }
      : null;

  const markers: ScrubberMarker[] = [];
  if (failureDay !== undefined) markers.push({ day: failureDay, label: "Payment missed", tone: "stress" });
  for (const t of data.repo.tranches) {
    const m = t.maturity_day?.value;
    // Short enough that the two maturities, ten days apart, keep clear of each other at 375px.
    if (m && m <= last && m !== failureDay) markers.push({ day: m, label: "Term repo due" });
  }

  const policyWord = timeline.policy.label.toLowerCase();
  const fundingWord = timeline.funding.label.toLowerCase();
  const reading = failure
    ? `${timeline.funding.label}, ${policyWord} policy: free cash steps down until the ${o.obligation?.label.toLowerCase()} on day ${failure.day} cannot be met in full.`
    : `${timeline.funding.label}, ${policyWord} policy: free cash covers every payment through day ${horizon}.`;

  const events = dayEvents(data, current);
  const failedEvent = events.find((e) => e.status === "failed");

  return (
    <div className="funding-answer">
      <div className="funding-runway">
        <Runway
          title="Free cash by business day"
          reading={reading}
          level={2}
          horizon={horizon}
          days={days.map((d) => ({ day: d.day, cash: d.freeCash }))}
          obligations={runwayObligations(days)}
          failure={failure}
          events={tightens ? [{ day: stressStart as number, label: "Lending tightens" }] : []}
          day={current.day}
          onDayChange={(d) => d !== null && setDay(clamp(d))}
          yTitle="Free cash after the day's settlements, USD millions"
        />
        <div className="funding-scrub">
          <Scrubber value={Math.min(horizon, Math.max(first, day))} min={first} max={horizon} onChange={(d) => setDay(Math.min(horizon, Math.max(first, d)))} markers={markers} />
        </div>
      </div>

      {beyond ? (
        <div className="funding-day funding-day--after">
          <p className="funding-day__name">
            <span className="mb-figure">{formatDay(day)}</span>
          </p>
          <Empty>{`No ledger after the missed payment on ${formatDay(last).toLowerCase()}: each case ends at the first liquidity failure.`}</Empty>
        </div>
      ) : (
        <div className="funding-day">
          <div className="funding-day__facts">
            <p className="funding-day__name">
              <span className="mb-figure">{formatDay(current.day)}</span>
              {failure && isFailureDay && <span className="funding-day__flag">Payment missed</span>}
            </p>
            <dl className="funding-facts">
              {previous && (
                <div>
                  <dt>Free cash at the previous close</dt>
                  <dd>
                    <Usd figure={previous.freeCash} />
                  </dd>
                </div>
              )}
              {isFailureDay && raf ? (
                <>
                  <div>
                    <dt>Due at the missed deadline</dt>
                    <dd>
                      <Usd figure={raf.amount_due} />
                    </dd>
                  </div>
                  <div>
                    <dt>Free cash at that deadline</dt>
                    <dd>
                      <Usd figure={raf.free_cash} className="is-liquid" />
                    </dd>
                  </div>
                  {o.unmet_amount && (
                    <div className="is-stress">
                      <dt>Unmet</dt>
                      <dd>
                        <Usd figure={o.unmet_amount} className="is-ember" />
                      </dd>
                    </div>
                  )}
                  <div>
                    <dt>Free securities, market value</dt>
                    <dd>
                      <Usd figure={raf.free_inventory_value} />
                    </dd>
                  </div>
                  <div>
                    <dt>Net asset value at that deadline</dt>
                    <dd>
                      <Usd figure={raf.nav} />
                    </dd>
                  </div>
                </>
              ) : (
                <div>
                  <dt>Free cash after the day's settlements</dt>
                  <dd>
                    <Usd figure={current.freeCash} className="is-liquid" />
                  </dd>
                </div>
              )}
            </dl>
            {isFailureDay && raf && (
              <p className="funding-day__why">
                Securities are not cash on the day: a sale settles after{" "}
                <span className="mb-figure" {...sourceAttrs(data.sales.settlement_lag)}>
                  {formatValue(data.sales.settlement_lag.value ?? 0, "days", { bare: true })}
                </span>{" "}
                {data.sales.settlement_lag.value === 1 ? "business day" : "business days"}
                .{" "}
                {(raf.nav.value ?? 0) > 0
                  ? "Net asset value stays positive: a liquidity failure, not insolvency."
                  : "Net asset value is not positive: insolvent as well."}
              </p>
            )}
          </div>

          <div className="funding-day__clock">
            {events.length === 0 ? (
              <Empty>{`Nothing falls due and no funding action is taken on ${formatDay(current.day).toLowerCase()}.`}</Empty>
            ) : (
              <DayClock
                key={current.day}
                title={`${formatDay(current.day)}, deadline by deadline`}
                reading={
                  failedEvent
                    ? `${o.obligation?.label ?? "A payment"} falls due by ${failedEvent.time} New York time with too little free cash.`
                    : "Funding actions sit above the line of the day and payments due sit below, by New York time."
                }
                level={3}
                dayLabel={formatDay(current.day)}
                events={events}
              />
            )}
          </div>
        </div>
      )}

      <div className="funding-answer__notes">
        <Note lead="Flat market">
          {`Prices and rates hold still for all ${horizon} business days under ${fundingWord}, so the path shows the timing of cash, not how likely a failure is.`}
        </Note>
        {(policyOf(timeline.policy) === "optimising" || timeline.disclosure) && (
          <Note lead="Optimising policy">{timeline.disclosure ?? data.optimising_disclosure}</Note>
        )}
      </div>
    </div>
  );
}
