/*
  The verdict beside the question: when the payment is missed, by how much and with what net
  asset value, or that none is missed; then the same lender behaviour under the other four
  policies, each one a button that moves the whole view to that policy.
*/
import { PolicySwatch } from "../../charts";
import type { FundingData, Timeline } from "../../data/funding";
import { formatCount, formatDay, policyLabel, sourceAttrs, type PolicyKey } from "../../ui";
import { Usd } from "./DayView";

export function Verdict({ timeline }: { timeline: Timeline }) {
  const o = timeline.outcome;
  const raf = timeline.resources_at_failure;
  if (o.failed && o.failure_day) {
    return (
      <div className="funding-verdict">
        <dl className="funding-verdict__figures">
          <div className="is-stress">
            <dt>Payment missed</dt>
            <dd className="mb-figure" {...sourceAttrs(o.failure_day)}>
              {formatDay(o.failure_day.value ?? 0)}
            </dd>
          </div>
          {o.unmet_amount && (
            <div className="is-stress">
              <dt>Short by</dt>
              <dd>
                <Usd figure={o.unmet_amount} />
              </dd>
            </div>
          )}
          {o.nav_at_failure && (
            <div>
              <dt>Net asset value then</dt>
              <dd>
                <Usd figure={o.nav_at_failure} />
              </dd>
            </div>
          )}
        </dl>
        <p className="funding-verdict__reading">
          {o.obligation?.label} owed to the {o.counterparty?.label.toLowerCase()} is missed at the {o.deadline?.time} deadline
          {raf && (
            <>
              : <Usd figure={raf.amount_due} /> due, <Usd figure={raf.free_cash} /> of free cash in hand
            </>
          )}
          . {(o.nav_at_failure?.value ?? 0) > 0 ? "A liquidity failure while solvent." : "Insolvent as well."}
        </p>
      </div>
    );
  }
  return (
    <div className="funding-verdict">
      <dl className="funding-verdict__figures">
        <div>
          <dt>Payments missed</dt>
          <dd className="funding-verdict__words">None</dd>
        </div>
        <div>
          <dt>Lowest headroom</dt>
          <dd>
            <Usd figure={o.min_headroom} />
          </dd>
        </div>
        {o.terminal_free_cash && (
          <div>
            <dt>Free cash at the final close</dt>
            <dd>
              <Usd figure={o.terminal_free_cash} className="is-liquid" />
            </dd>
          </div>
        )}
      </dl>
      <p className="funding-verdict__reading">
        Cash covers every payment to the end of the horizon on the flat market.
        {o.terminal_free_cash_net && o.terminal_free_cash && o.terminal_free_cash_net.value !== o.terminal_free_cash.value && (
          <>
            {" "}
            Net of borrowing taken on the last day, free cash ends at <Usd figure={o.terminal_free_cash_net} />.
          </>
        )}
      </p>
    </div>
  );
}

type Sibling = { policy: PolicyKey; timeline: Timeline };

export function PolicyRow({ data, siblings, current, onPick }: { data: FundingData; siblings: Sibling[]; current: PolicyKey; onPick: (p: PolicyKey) => void }) {
  if (siblings.length === 0) return null;
  const funding = siblings[0].timeline.funding.label;
  return (
    <div className="funding-policies" role="group" aria-label={`${funding}, each policy on the flat market`}>
      <p className="funding-policies__title">Each policy under the same lender behaviour</p>
      <ul className="funding-policies__list">
        {siblings.map(({ policy, timeline }) => {
          const o = timeline.outcome;
          const on = policy === current;
          const desc = data.policies.find((p) => p.key === timeline.policy.key)?.description;
          return (
            <li key={policy}>
              <button
                type="button"
                className={on ? "funding-policy is-current" : "funding-policy"}
                aria-pressed={on}
                title={desc}
                onClick={() => onPick(policy)}
              >
                <PolicySwatch policy={policy} muted={!on} />
                <span className="funding-policy__name">{policyLabel(policy)}</span>
                {o.failed && o.failure_day ? (
                  <span className="funding-policy__out is-ember" {...sourceAttrs(o.failure_day)}>
                    Missed on day {formatCount(o.failure_day.value ?? 0)}
                  </span>
                ) : (
                  <span className="funding-policy__out">None missed</span>
                )}
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
