/*
  The funding contracts as a compact reference. Left: the fixed clock of every business day,
  New York time, deadlines set in weight. Right: the repo tranches drawn against the 30-day
  horizon, then the terms grouped by contract with figures in mono.
*/
import type { ReactNode } from "react";
import type { Figure } from "../../data/core";
import type { FundingData } from "../../data/funding";
import { DataTable, Disclosure, Num, formatValue, sourceAttrs } from "../../ui";
import { scheduleOfDay } from "./model";

const DATE = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const formatDate = (iso: string) => DATE.format(new Date(`${iso}T00:00:00Z`));

/** A business-day figure as "2 business days". */
function BDays({ figure }: { figure: Figure }) {
  return (
    <>
      <Num figure={figure} bare /> {figure.value === 1 ? "business day" : "business days"}
    </>
  );
}

function Term({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div className="funding-term">
      <dt>{k}</dt>
      <dd>{children}</dd>
    </div>
  );
}

export function DaySchedule({ data }: { data: FundingData }) {
  const groups = scheduleOfDay(data);
  return (
    <div className="funding-schedule">
      <h3 className="funding-sub">Every business day, New York time</h3>
      <ol className="funding-schedule__list">
        {groups.map((g) => (
          <li key={g.time} className={g.deadline ? "is-deadline" : undefined}>
            <span className="funding-schedule__time mb-figure">{g.time}</span>
            <ul>
              {g.items.map((i) => (
                <li key={i}>{i}</li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
      <p className="funding-schedule__foot">A payment or delivery not made by the deadline is a liquidity failure.</p>
    </div>
  );
}

function Tranches({ data }: { data: FundingData }) {
  const horizon = data.horizon.days.value ?? 30;
  return (
    <ul className="funding-tranches" aria-label="Repo tranches at the opening">
      {data.repo.tranches.map((t) => {
        const m = t.maturity_day?.value ?? null;
        return (
          <li key={t.key} className="funding-tranche">
            <span className="funding-tranche__name">{t.label}</span>
            <span className="funding-tranche__principal">
              <Num figure={t.principal} />
            </span>
            <span className="funding-tranche__track" aria-hidden="true">
              {m === null ? (
                <span className="funding-tranche__daily" />
              ) : (
                <span className="funding-tranche__bar" style={{ width: `${(m / horizon) * 100}%` }} />
              )}
            </span>
            <span className="funding-tranche__when">
              {m !== null && t.maturity_day && t.maturity_date ? (
                <>
                  Matures day <span className="mb-figure" {...sourceAttrs(t.maturity_day)}>{formatValue(m, "days", { bare: true })}</span>,{" "}
                  {formatDate(t.maturity_date)}
                </>
              ) : (
                "Rolls each morning, at the lender's choice"
              )}
              <span className="funding-tranche__spread">
                , spread <Num figure={t.spread} /> over overnight SOFR
              </span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}

export function ContractTerms({ data }: { data: FundingData }) {
  const { repo, standby, uncommitted, sales } = data;
  return (
    <div className="funding-contracts">
      <div className="funding-group">
        <h3 className="funding-sub">Repo</h3>
        <Tranches data={data} />
        <p className="funding-group__note">
          {repo.eligible_collateral}. Interest: {repo.interest}.
        </p>
        <dl className="funding-terms">
          <Term k="Haircut on the pool">
            <Num figure={repo.haircut} />
          </Term>
          <Term k="Notice before a term tranche is not renewed">
            <BDays figure={repo.renewal_notice} />
          </Term>
          <Term k="Term of a renewed tranche">
            <BDays figure={repo.renewal_term} />, spread <Num figure={repo.renewal_spread} />
          </Term>
          <Term k="A haircut change takes effect after">
            <BDays figure={repo.haircut_change_lag} />
          </Term>
          <Term k="Sale of a pledged Treasury settles after">
            <BDays figure={repo.unwind_settlement} />
          </Term>
        </dl>
      </div>

      <div className="funding-group">
        <h3 className="funding-sub">Two daily coverage checks</h3>
        <dl className="funding-terms">
          <Term k={`Repo pool, ${repo.coverage_test_time}`}>
            {repo.coverage_requirement}, marked at the {repo.coverage_marks.toLowerCase()}; no call below <Num figure={repo.call_threshold} />
          </Term>
          {data.margin.map((m) => (
            <Term key={m.dealer.key} k={`Independent amount, ${m.dealer.label}, ${m.independent_amount.test_time}`}>
              Required <Num figure={m.independent_amount.required} />, posted <Num figure={m.independent_amount.posted} />; no call below{" "}
              <Num figure={m.independent_amount.call_threshold} />
            </Term>
          ))}
        </dl>
      </div>

      <div className="funding-group">
        <h3 className="funding-sub">Standby facility</h3>
        <dl className="funding-terms">
          <Term k="Committed limit">
            <Num figure={standby.limit} />, to {formatDate(standby.commitment_end)}
          </Term>
          <Term k="Haircuts on collateral">
            Treasuries <Num figure={standby.treasury_haircut} />, equities <Num figure={standby.equity_haircut} />
          </Term>
          <Term k="Largest share of a draw secured by equities">
            <Num figure={standby.equity_max_share} />
          </Term>
          <Term k="Net asset value floor, share of opening">
            <Num figure={standby.nav_floor} />
          </Term>
          <Term k="Commitment fee and drawn spread, per year">
            <Num figure={standby.commitment_fee} /> and <Num figure={standby.drawn_spread} />
          </Term>
          <Term k="Term of each draw">
            <BDays figure={standby.tenor} />; requested {standby.request_time}, cash at {standby.settlement_time}
          </Term>
        </dl>
        <p className="funding-group__note">{standby.ends_when}</p>
      </div>

      <div className="funding-group">
        <h3 className="funding-sub">Uncommitted borrowing</h3>
        <dl className="funding-terms">
          <Term k="Line above opening repo principal">
            <Num figure={uncommitted.headroom} />
          </Term>
          <Term k="Spread and term">
            <Num figure={uncommitted.spread} />, <BDays figure={uncommitted.tenor} />
          </Term>
          <Term k="Timing">
            Availability stated {uncommitted.availability_notice_time}, requested {uncommitted.request_time}, cash at {uncommitted.settlement_time}
          </Term>
          <Term k="Collateral">{uncommitted.collateral}</Term>
        </dl>
      </div>

      <div className="funding-group">
        <h3 className="funding-sub">Sales</h3>
        <p className="funding-group__note">
          Decided {sales.decision_time}, executed at the close {sales.execution_time}, settled after <BDays figure={sales.settlement_lag} />; proceeds
          arrive {sales.cash_arrival_time}.
        </p>
        <Disclosure summary="Sale costs by schedule">
          <DataTable
            caption="Sale costs by schedule"
            hideCaption
            rowKey="key"
            columns={[
              { key: "label", header: "Schedule" },
              { key: "treasury_cost", header: "Treasuries, share of proceeds", align: "right" },
              { key: "equity_cost", header: "Equities, share of proceeds", align: "right" },
              {
                key: "equity_daily_limit",
                header: "Equity sold per day, share of opening position",
                align: "right",
                render: (r) => (r.equity_daily_limit ? <Num figure={r.equity_daily_limit} /> : "No limit"),
              },
            ]}
            rows={sales.costs.map((c) => ({ ...c }))}
          />
        </Disclosure>
      </div>
    </div>
  );
}
