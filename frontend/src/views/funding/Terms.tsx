/*
  Funding terms: the settlement clock of a business day, repo tranches, the two daily coverage
  tests, standby facility, uncommitted borrowing, sale costs and the three funding regimes.
*/
import type { ReactNode } from "react";
import type { Figure } from "../../data/core";
import type { FundingData, Regime } from "../../data/funding";
import { DataTable, Num, type FundingKey } from "../../ui";

const DATE = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const formatDate = (iso: string) => DATE.format(new Date(`${iso}T00:00:00Z`));

/* ---------- The business day ---------- */

type ClockEvent = { time: string; what: string };

function clockEvents(data: FundingData): { time: string; items: string[] }[] {
  const ev: ClockEvent[] = [
    { time: data.repo.rollover_notice_time, what: "Repo lender states how much overnight repo is rolled" },
    { time: data.repo.coverage_test_time, what: "Repo pool coverage test" },
    ...data.margin.map((m) => ({ time: m.independent_amount.test_time, what: "Independent amount test with each dealer" })),
    ...data.margin.map((m) => ({ time: m.variation_margin.call_time, what: "Dealers call variation margin" })),
    { time: data.uncommitted.availability_notice_time, what: "Uncommitted line availability announced" },
    { time: data.repo.haircut_change_notice_time, what: "Repo haircut changes announced" },
    { time: data.standby.request_time, what: "Standby draw requested" },
    { time: data.uncommitted.request_time, what: "Uncommitted borrowing requested" },
    { time: data.sales.decision_time, what: "Sales decided" },
    { time: data.standby.settlement_time, what: "Borrowed cash arrives" },
    { time: data.uncommitted.settlement_time, what: "Borrowed cash arrives" },
    { time: data.sales.cash_arrival_time, what: "Proceeds of earlier sales arrive" },
    ...data.obligation_kinds.map((k) => {
      const form = k.form.label.toLowerCase();
      return { time: k.deadline.time, what: k.label.toLowerCase().includes(form) ? k.label : `${k.label}, in ${form}` };
    }),
    { time: data.sales.execution_time, what: "Sales execute at the close" },
  ];
  const groups = new Map<string, string[]>();
  for (const e of ev) {
    const list = groups.get(e.time) ?? [];
    if (!list.includes(e.what)) list.push(e.what);
    groups.set(e.time, list);
  }
  return [...groups.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([time, items]) => ({ time, items }));
}

export function DayClock({ data }: { data: FundingData }) {
  const groups = clockEvents(data);
  const deadlines = new Set(data.deadlines.map((d) => d.time));
  return (
    <section className="funding__clock" aria-labelledby="funding-clock-h">
      <h2 id="funding-clock-h" className="mb-h2">
        When each payment falls due in the day
      </h2>
      <p className="mb-lede">
        Every business day runs to the same clock, New York time. A payment not made by the deadline is a liquidity failure.
      </p>
      <ol className="funding__clock-list">
        {groups.map((g) => (
          <li key={g.time} className={deadlines.has(g.time) ? "is-deadline" : undefined}>
            <span className="funding__clock-time">{g.time}</span>
            {deadlines.has(g.time) && <span className="funding__clock-flag">Deadline</span>}
            <ul>
              {g.items.map((i) => (
                <li key={i}>{i}</li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </section>
  );
}

/* ---------- Contract terms ---------- */

/** A business-day figure as "2 business days" through the shared Num. */
function BDays({ figure }: { figure: Figure }) {
  return (
    <>
      <Num figure={figure} bare /> {figure.value === 1 ? "business day" : "business days"}
    </>
  );
}

function Term({ k, children }: { k: string; children: ReactNode }) {
  return (
    <div>
      <dt>{k}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function Cluster({ title, children, note }: { title: string; children: ReactNode; note?: ReactNode }) {
  return (
    <div className="funding__cluster">
      <h3 className="mb-h3">{title}</h3>
      <dl className="funding__terms">{children}</dl>
      {note && <p className="mb-small funding__cluster-note">{note}</p>}
    </div>
  );
}

export function ContractTerms({ data }: { data: FundingData }) {
  const { repo, standby, uncommitted, sales } = data;
  const tranches = repo.tranches.map((t) => ({ ...t }));
  return (
    <section className="mb-section funding__section" aria-labelledby="funding-terms-h">
      <h2 id="funding-terms-h" className="mb-h2">
        The funding contracts behind the timeline
      </h2>
      <p className="mb-lede">Reference fund terms. Amounts in USD millions; times New York.</p>

      <div className="funding__repo">
        <DataTable
          caption="Repo tranches at the opening"
          rowKey="key"
          columns={[
            { key: "label", header: "Tranche" },
            { key: "principal", header: "Principal", align: "right" },
            { key: "commitment", header: "Lender commitment", render: (t) => t.commitment.label },
            {
              key: "maturity_day",
              header: "Matures",
              render: (t) =>
                t.maturity_day && t.maturity_date ? (
                  <>
                    Day <Num figure={t.maturity_day} bare />, {formatDate(t.maturity_date)}
                  </>
                ) : (
                  "Each morning"
                ),
            },
            { key: "spread", header: "Spread over overnight SOFR", align: "right" },
          ]}
          rows={tranches}
          note={`${repo.eligible_collateral}. Interest: ${repo.interest}.`}
        />
      </div>

      <div className="funding__clusters">
        <Cluster title="Repo pool">
          <Term k="Haircut on the pool">
            <Num figure={repo.haircut} />
          </Term>
          <Term k="Notice before a term tranche is not renewed">
            <BDays figure={repo.renewal_notice} />
          </Term>
          <Term k="Term of a renewed tranche">
            <BDays figure={repo.renewal_term} />, spread <Num figure={repo.renewal_spread} />
          </Term>
          <Term k="Haircut change takes effect after">
            <BDays figure={repo.haircut_change_lag} />
          </Term>
          <Term k="Sale of a pledged Treasury settles after">
            <BDays figure={repo.unwind_settlement} />
          </Term>
        </Cluster>

        <Cluster title="Two daily coverage tests">
          <Term k={`Repo pool, ${repo.coverage_test_time}`}>
            {repo.coverage_requirement}, marked at {repo.coverage_marks.toLowerCase()}; no call below <Num figure={repo.call_threshold} />
          </Term>
          {data.margin.map((m) => (
            <Term key={m.dealer.key} k={`Independent amount, ${m.dealer.label}, ${m.independent_amount.test_time}`}>
              Required <Num figure={m.independent_amount.required} />, posted <Num figure={m.independent_amount.posted} />; no call below{" "}
              <Num figure={m.independent_amount.call_threshold} />
            </Term>
          ))}
        </Cluster>

        <Cluster title="Standby facility" note={standby.ends_when}>
          <Term k="Committed limit">
            <Num figure={standby.limit} />, to {formatDate(standby.commitment_end)}
          </Term>
          <Term k="Haircuts on collateral">
            Treasuries <Num figure={standby.treasury_haircut} />, equities <Num figure={standby.equity_haircut} />
          </Term>
          <Term k="Largest share of a draw secured by equities">
            <Num figure={standby.equity_max_share} />
          </Term>
          <Term k="NAV floor, share of opening NAV">
            <Num figure={standby.nav_floor} />
          </Term>
          <Term k="Commitment fee and drawn spread, per year">
            <Num figure={standby.commitment_fee} /> and <Num figure={standby.drawn_spread} />
          </Term>
          <Term k="Term of each draw">
            <BDays figure={standby.tenor} />; requested {standby.request_time}, settles {standby.settlement_time}
          </Term>
        </Cluster>

        <Cluster title="Uncommitted borrowing">
          <Term k="Line above opening repo principal">
            <Num figure={uncommitted.headroom} />
          </Term>
          <Term k="Spread and term">
            <Num figure={uncommitted.spread} />, <BDays figure={uncommitted.tenor} />
          </Term>
          <Term k="Timing">
            Availability stated {uncommitted.availability_notice_time}, requested {uncommitted.request_time}, settles {uncommitted.settlement_time}
          </Term>
          <Term k="Collateral">{uncommitted.collateral}</Term>
        </Cluster>
      </div>

      <div className="funding__sales">
        <DataTable
          caption="Sale costs by schedule"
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
          note={
            <>
              Sales are decided at {sales.decision_time}, execute at {sales.execution_time} and settle after <BDays figure={sales.settlement_lag} />.
            </>
          }
        />
      </div>
    </section>
  );
}

/* ---------- Funding regimes ---------- */

export function Regimes({ data, selected }: { data: FundingData; selected: FundingKey }) {
  const current = data.regimes.find((r) => r.key === selected) ?? data.regimes[0];
  type Row = { key: string; term: string } & Record<string, unknown>;
  const cell = (pick: (r: Regime) => unknown) => Object.fromEntries(data.regimes.map((r) => [r.key, pick(r)]));
  const rows: Row[] = [
    { key: "roll", term: "Overnight repo rolled on the first stress day", ...cell((r) => r.overnight_rollover) },
    { key: "haircut", term: "Repo haircut from the next day", ...cell((r) => r.repo_haircut) },
    { key: "unc", term: "Uncommitted line available", ...cell((r) => r.uncommitted_availability) },
    { key: "term", term: "Term repo renewed at maturity", ...cell((r) => (r.term_renewal ? "Renewed" : "Not renewed")) },
    {
      key: "ia",
      term: "Independent amounts, multiple of the agreement",
      ...cell((r) => <Num figure={r.independent_amount_multiplier} suffix="x" digits={1} />),
    },
    { key: "costs", term: "Sale cost schedule", ...cell((r) => r.sale_costs) },
  ];
  return (
    <div className="funding__regimes">
      <h2 id="funding-regimes-h" className="mb-h2">
        How the lender tightens funding
      </h2>
      <p className="mb-lede funding__regime-lede">
        <strong>{current.label}.</strong> {current.description}
      </p>
      <p className="mb-small">
        Stress starts on day <Num figure={data.horizon.stress_start_day} bare /> in every stressed regime. The selected regime is marked.
      </p>
      <DataTable
        caption="Lender and dealer behaviour by funding regime"
        hideCaption
        rowKey="key"
        columns={[
          { key: "term", header: "Term" },
          ...data.regimes.map((r) => ({
            key: r.key,
            header: r.key === selected ? `${r.label} (selected)` : r.label,
            align: "right" as const,
          })),
        ]}
        rows={rows}
      />
    </div>
  );
}
