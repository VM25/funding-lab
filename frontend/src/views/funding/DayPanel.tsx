/*
  Day stepper and the selected day on the headroom line: resources and funding actions above,
  obligations due below. Keyboard: previous and next buttons, or the range input with arrow keys.
*/
import { useId } from "react";
import type { Figure } from "../../data/core";
import type { Timeline } from "../../data/funding";
import { HeadroomLine, Num, formatDay } from "../../ui";
import { drawsOnResources, type LedgerDay } from "./model";

type StepperProps = {
  day: number;
  first: number;
  last: number;
  horizon: Figure;
  onChange: (day: number) => void;
};

export function DayStepper({ day, first, last, horizon, onChange }: StepperProps) {
  const id = useId();
  return (
    <div className="funding__stepper" role="group" aria-labelledby={`${id}-l`}>
      <span id={`${id}-l`} className="funding__stepper-label">
        Step through the days
      </span>
      <div className="funding__stepper-row">
        <button type="button" className="mb-button mb-press" onClick={() => onChange(day - 1)} disabled={day <= first}>
          Previous day
        </button>
        <label className="funding__range">
          <span className="mb-visually-hidden">Business day</span>
          <input
            type="range"
            min={first}
            max={last}
            step={1}
            value={day}
            aria-valuetext={formatDay(day)}
            onChange={(e) => onChange(Number(e.target.value))}
          />
        </label>
        <button type="button" className="mb-button mb-press" onClick={() => onChange(day + 1)} disabled={day >= last}>
          Next day
        </button>
        <output className="funding__stepper-out" aria-live="polite">
          <strong>{formatDay(day)}</strong> of <Num figure={horizon} bare />
        </output>
      </div>
    </div>
  );
}

/** Small amounts (interest, fees) keep four decimals so they do not read as zero. */
export function amountDigits(f: Figure) {
  const v = Math.abs(f.value ?? 0);
  return v > 0 && v < 0.01 ? 4 : 2;
}

type PanelProps = {
  day: LedgerDay;
  timeline: Timeline;
};

export function DayPanel({ day, timeline }: PanelProps) {
  const failed = timeline.outcome.failed && timeline.outcome.failure_day?.value === day.day;
  const raf = failed ? timeline.resources_at_failure : null;
  const due = day.obligations;

  return (
    <div className="funding__panel" data-day={day.day}>
      <HeadroomLine
        crossed={failed}
        label={failed ? `${formatDay(day.day)}: payment missed` : `${formatDay(day.day)}: headroom line`}
        aboveLabel={`Resources, ${formatDay(day.day)}`}
        belowLabel={`Obligations due, ${formatDay(day.day)}`}
        above={
          <div className="funding__panel-above">
            <div className="funding__panel-lead">
              <span className="funding__panel-k">Free cash after settlements</span>
              <Num figure={day.freeCash} size="large" />
            </div>
            {raf && (
              <dl className="funding__facts">
                <div>
                  <dt>Amount due at the missed deadline</dt>
                  <dd>
                    <Num figure={raf.amount_due} />
                  </dd>
                </div>
                <div>
                  <dt>Free cash at the deadline</dt>
                  <dd>
                    <Num figure={raf.free_cash} />
                  </dd>
                </div>
                <div>
                  <dt>Free securities, market value</dt>
                  <dd>
                    <Num figure={raf.free_inventory_value} />
                  </dd>
                </div>
                <div>
                  <dt>NAV at the missed deadline</dt>
                  <dd>
                    <Num figure={raf.nav} />
                  </dd>
                </div>
              </dl>
            )}
            <div className="funding__actions">
              <h3 className="funding__panel-h">Funding actions that day</h3>
              {day.decisions.length === 0 ? (
                <p className="mb-small">None.</p>
              ) : (
                <ul className="funding__list">
                  {day.decisions.map((d) => (
                    <li key={d.key}>
                      <span>
                        {d.kind.label}
                        {d.asset ? `, ${d.asset.label}` : ""}
                      </span>
                      {d.amount ? <Num figure={d.amount} digits={amountDigits(d.amount)} /> : <span className="funding__muted">Stated in quantity, not in USD</span>}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        }
        below={
          <div className="funding__panel-below">
            <h3 className="funding__panel-h">Obligations due</h3>
            {due.length === 0 ? (
              <p className="mb-small">No contractual payment or delivery due.</p>
            ) : (
              <ul className="funding__list funding__list--due">
                {due.map((o) => (
                  <li key={o.key} className={o.status?.key === "failed" ? "is-failed" : drawsOnResources(o) ? undefined : "is-quiet"}>
                    <span className="funding__due-what">
                      <strong>{o.kind.label}</strong>
                      <span>
                        {o.counterparty.label}
                        {o.deadline ? `, due by ${o.deadline}` : ""}
                        {o.form ? `, in ${o.form.label.toLowerCase()}` : ""}
                      </span>
                      <span className="funding__due-status">{o.status ? o.status.label : "Paid in full"}</span>
                    </span>
                    <Num figure={o.amount} digits={amountDigits(o.amount)} />
                  </li>
                ))}
              </ul>
            )}
            {failed && timeline.outcome.unmet_amount && (
              <p className="funding__unmet-line">
                Unmet at the deadline <Num figure={timeline.outcome.unmet_amount} size="large" />
              </p>
            )}
          </div>
        }
      />
    </div>
  );
}
