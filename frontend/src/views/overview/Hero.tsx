/*
  The opening answer: free cash of the reference fund, day by day, on a market held flat, for a
  chosen lender behaviour and policy. Runway (chart kit) draws the cash and the payments falling
  due; the scrubber plays the days; the receipt beside the copy itemises the missed payment
  with the same marks the chart uses (ember rule for the amount due, liquid dot for the cash on
  hand, ember hatching for the shortfall). Every figure is from the published flat-market cases.
*/
import type { Figure } from "../../data/core";
import type { Timeline } from "../../data/funding";
import type { Horizon } from "../../data/institution";
import { Runway, type RunwayObligation } from "../../charts";
import {
  Comparison,
  NEGLIGIBLE_TEXT,
  Pick,
  Scrubber,
  Switch,
  formatDay,
  formatValue,
  isNegligibleUnmet,
  policyLabel,
  sourceAttrs,
  type FundingKey,
  type PolicyKey,
} from "../../ui";
import { FUNDING_ORDER, POLICY_ORDER, lowerFirst } from "./model";

const FUNDING_WORDS: Record<FundingKey, string> = {
  normal: "Normal",
  tightened: "Tightened",
  severe: "Severe",
};

export function HeroControls({
  funding,
  policy,
  onChange,
}: {
  funding: FundingKey;
  policy: PolicyKey;
  onChange: (patch: { funding?: FundingKey; policy?: PolicyKey }) => void;
}) {
  return (
    <div className="overview-controls">
      <Switch
        legend="Lender behaviour"
        value={funding}
        stack="never"
        options={FUNDING_ORDER.map((f) => ({
          value: f,
          label: FUNDING_WORDS[f],
        }))}
        onChange={(v) => onChange({ funding: v as FundingKey })}
      />
      <Pick
        label="Policy"
        value={policy}
        options={POLICY_ORDER.map((p) => ({ value: p, label: policyLabel(p) }))}
        onChange={(v) => onChange({ policy: v as PolicyKey })}
      />
    </div>
  );
}

function obligationsOf(timeline: Timeline, statusLabel: (key: string) => string | undefined): RunwayObligation[] {
  const out: RunwayObligation[] = [];
  // Two term repo tranches share a kind and a lender, so the group and entry positions keep keys unique.
  timeline.ledger?.obligations.forEach((group, gi) => {
    group.entries.forEach((e, ei) => {
      out.push({
        key: `${group.kind.key}-${group.counterparty.key}-${gi}-${ei}`,
        day: e.day,
        amount: e.amount,
        label: group.kind.label,
        party: group.counterparty.label,
        status: e.status?.key,
        statusLabel: e.status ? (statusLabel(e.status.key) ?? e.status.label) : undefined,
      });
    });
  });
  return out;
}

type ChartProps = {
  timeline: Timeline;
  horizon: Horizon;
  opening?: Figure;
  statuses: { key: string; label: string }[];
  day: number | null;
  onDay: (day: number | null) => void;
  period: string;
};

export function HeroChart({ timeline, horizon, opening, statuses, day, onDay, period }: ChartProps) {
  const ledger = timeline.ledger;
  const h = horizon.days.value ?? 30;
  const failed = timeline.outcome.failed;
  const at = timeline.resources_at_failure;
  const failDay = timeline.outcome.failure_day?.value ?? null;
  const stressDay = horizon.stress_start_day.value ?? 0;
  const stressed = timeline.funding.key !== "normal";
  const lastDay = ledger?.days[ledger.days.length - 1]?.day ?? h;
  const conditions = `${timeline.funding.label.replace(/ funding$/i, "")} lending, ${lowerFirst(timeline.policy.label)} policy`;

  const failure =
    failed && at && failDay !== null && timeline.outcome.unmet_amount
      ? {
          day: failDay,
          due: at.amount_due,
          cash: at.free_cash,
          unmet: timeline.outcome.unmet_amount,
          label: timeline.outcome.obligation?.label,
          party: timeline.outcome.counterparty?.label,
        }
      : null;

  const reading = failure
    ? `${conditions}: cash on hand falls short of the ${lowerFirst(failure.label ?? "payment")} due on ${formatDay(failure.day).toLowerCase()}.`
    : `${conditions}: every payment is met through day ${h}.`;

  if (!ledger) {
    return (
      <p className="overview-empty">
        The day-by-day ledger of this case could not be confirmed, so only the outcome is shown beside the headline.
      </p>
    );
  }

  return (
    <div className="overview-stage">
      <Scrubber
        value={day ?? (failure ? failure.day : lastDay)}
        min={0}
        max={lastDay}
        onChange={(d) => onDay(d)}
        label="Business day of the ledger"
        markers={[
          ...(stressed && stressDay <= lastDay ? [{ day: stressDay, label: "Terms change" }] : []),
          ...(failure
            ? [
                {
                  day: failure.day,
                  label: "Payment missed",
                  tone: "stress" as const,
                },
              ]
            : []),
        ]}
      />
      {failure && <p className="overview-stage__end">The ledger stops at the missed payment: no later day is modelled for this case.</p>}
      <Runway
        title="Free cash by business day"
        reading={reading}
        level={2}
        horizon={h}
        days={ledger.days.map((d) => ({ day: d.day, cash: d.free_cash }))}
        opening={opening}
        obligations={obligationsOf(timeline, (k) => statuses.find((s) => s.key === k)?.label)}
        failure={failure}
        events={stressed ? [{ day: stressDay, label: "Lender terms change" }] : []}
        day={day}
        onDayChange={onDay}
        note={`Reference fund on a market held flat, ${period}. USD millions.${timeline.disclosure ? ` ${timeline.disclosure}` : ""}`}
      />
    </div>
  );
}

function Glyph({ kind }: { kind: "due" | "cash" | "short" | "nav" }) {
  return <span className={`overview-glyph overview-glyph--${kind}`} aria-hidden="true" />;
}

function Line({
  glyph,
  label,
  figure,
  digits,
}: {
  glyph: "due" | "cash" | "short" | "nav";
  label: string;
  figure: Figure;
  digits?: number;
}) {
  const value = figure.value ?? 0;
  return (
    <div className={`overview-receipt__row overview-receipt__row--${glyph}`}>
      <dt>
        <Glyph kind={glyph} />
        {label}
      </dt>
      <dd className="mb-figure" {...sourceAttrs(figure)}>
        {formatValue(value, figure.unit, { digits })}
      </dd>
    </div>
  );
}

/** The missed payment itemised, or the case's lowest headroom when every payment is met. */
export function HeroReceipt({ timeline, openingNav, hint }: { timeline: Timeline; openingNav?: Figure; hint?: string }) {
  const { outcome, resources_at_failure: at } = timeline;
  if (outcome.failed && at && outcome.failure_day && outcome.unmet_amount) {
    const negligible = isNegligibleUnmet(outcome.unmet_amount.value ?? 0);
    return (
      <div className="overview-receipt" aria-label="The missed payment">
        <p className="overview-receipt__head">
          <span className="overview-receipt__day mb-figure" {...sourceAttrs(outcome.failure_day)}>
            {formatDay(outcome.failure_day.value ?? 0)}
          </span>
          <span className="overview-receipt__what">
            {outcome.obligation?.label ?? "Payment"}
            {outcome.counterparty ? ` to the ${lowerFirst(outcome.counterparty.label)}` : ""}
            {outcome.deadline ? `, deadline ${outcome.deadline.time}` : ""}
          </span>
        </p>
        <dl className="overview-receipt__lines">
          <Line glyph="due" label="Due" figure={at.amount_due} />
          <Line glyph="cash" label="Cash on hand" figure={at.free_cash} />
          <Line glyph="short" label={negligible ? NEGLIGIBLE_TEXT : "Short by"} figure={outcome.unmet_amount} />
        </dl>
        <p className="overview-receipt__aside">
          Free securities still held, not yet turned into cash:{" "}
          <span className="mb-figure" {...sourceAttrs(at.free_inventory_value)}>
            {formatValue(at.free_inventory_value.value ?? 0, "usd_m")}
          </span>
        </p>
        <div className="overview-receipt__nav">
          <p className="overview-receipt__navlabel">Net asset value</p>
          <Comparison
            items={[
              ...(openingNav ? [{ id: "open", label: "Opening close", figure: openingNav }] : []),
              {
                id: "fail",
                label: "At the missed payment",
                figure: at.nav,
                current: true,
              },
            ]}
          />
          <p className="overview-receipt__note">Positive throughout: a liquidity failure, not insolvency.</p>
        </div>
      </div>
    );
  }
  return (
    <div className="overview-receipt" aria-label="Outcome of this case">
      <p className="overview-receipt__head">
        <span className="overview-receipt__day overview-receipt__day--met">No payment missed</span>
        <span className="overview-receipt__what">Every contractual payment and delivery met through the horizon.</span>
      </p>
      <dl className="overview-receipt__lines">
        <Line glyph="cash" label="Lowest headroom" figure={outcome.min_headroom} />
        {outcome.terminal_free_cash && <Line glyph="cash" label="Free cash at the last close" figure={outcome.terminal_free_cash} />}
        {outcome.terminal_free_cash_net && (
          <Line glyph="nav" label="Same, net of financing taken that day" figure={outcome.terminal_free_cash_net} />
        )}
      </dl>
      {hint && <p className="overview-receipt__note">{hint}</p>}
    </div>
  );
}
