import { Link } from "react-router";
import { SelectionBar, useSelection } from "../../app/selection";
import { IntervalDotPlot, type IntervalRow } from "../../charts";
import { useDataset } from "../../data/core";
import type { ConfigurationProfile, InstitutionData, ResilienceRow } from "../../data/institution";
import type { MetaData } from "../../data/meta";
import {
  Band,
  DataTable,
  DatasetGate,
  Disclosure,
  Notice,
  Num,
  Statement,
  Unavailable,
  formatDay,
  formatOutOf,
  formatValue,
  fundLabel,
  fundingLabel,
  marketLabel,
  policyLabel,
  sourceAttrs,
  type FundKey,
  type FundingKey,
} from "../../ui";
import {
  balanceSides,
  configFor,
  fundingOf,
  marketAvailable,
  openingPieces,
  plainDate,
  policyOf,
  reasonText,
  rowsFor,
} from "./model";
import { OpeningPosition } from "./OpeningPosition";
import { RepoSchedule } from "./RepoSchedule";
import "./overview.css";

const ONWARD = [
  { path: "/funding", view: "Funding", question: "Which funding terms cause a missed payment?" },
  { path: "/counterparty", view: "Counterparty", question: "Does a dealer default cause a missed payment?" },
  { path: "/collateral", view: "Collateral", question: "Which collateral policy keeps the fund paying?" },
  { path: "/stress", view: "Stress", question: "How often does the fund fail under stress?" },
  { path: "/reverse-stress", view: "Reverse stress", question: "What is the least severe failing shock found?" },
  { path: "/methodology", view: "Methodology", question: "What do these results assume?" },
];

export default function OverviewView() {
  const state = useDataset<InstitutionData>("institution");
  return (
    <div className="mb-page overview">
      <DatasetGate state={state} shape="statement">
        {(data) => <Overview data={data} />}
      </DatasetGate>
    </div>
  );
}

function Overview({ data }: { data: InstitutionData }) {
  const meta = useDataset<MetaData>("meta");
  const { selection, search } = useSelection();
  const config = configFor(data, selection.fund);
  const s = data.solvency;
  const h = data.horizon;

  return (
    <>
      <Statement
        question="Can a solvent fund still miss a payment?"
        answer={
          <div className="overview-answer">
            <p className="overview-answer__word">Yes.</p>
            <p className="overview-answer__finding">
              In <Num figure={s.cells_all_failures_solvent} /> of <Num figure={s.cells_with_failures} /> modelled conditions with a
              missed payment, every failing trial still had positive net asset value when the payment was missed.
            </p>
          </div>
        }
        caption={
          <>
            Median net asset value at failure, by condition: <Num figure={s.nav_ratio_median_lowest} digits={2} /> to{" "}
            <Num figure={s.nav_ratio_median_highest} digits={2} /> times opening net asset value.
          </>
        }
      >
        <p>{data.failure_definition}</p>
        <p className="overview-standing">
          {meta.data ? `${meta.data.statements.synthetic} ` : "Synthetic fund, modelled results. "}
          Horizon <Num figure={h.days} bare /> business days, {plainDate(h.first_day)} to {plainDate(h.last_day)}. Amounts in USD
          millions.
        </p>
      </Statement>

      <section className="overview-block overview-opening" aria-labelledby="overview-opening-h">
        <h2 id="overview-opening-h" className="mb-h2">
          Opening position against the payment line
        </h2>
        <div className="overview-controls">
          <SelectionBar dims={["fund"]} label="Fund shown on this page" />
        </div>
        {config ? <Opening config={config} asOf={h.as_of} fund={selection.fund} /> : <Unavailable>No opening position was published for this fund.</Unavailable>}
      </section>

      {config && <AtAGlance config={config} />}
      {config && <Owed config={config} data={data} />}
      {config && <Resilience data={data} config={config} />}

      <Band tone="field" labelledBy="overview-onward-h">
        <h2 id="overview-onward-h" className="mb-h2">
          Questions the other views answer
        </h2>
        <ul className="overview-onward">
          {ONWARD.map((o) => (
            <li key={o.path}>
              <Link className="overview-onward__link" to={{ pathname: o.path, search }}>
                <span className="overview-onward__q">{o.question}</span>
                <span className="overview-onward__view">{o.view}</span>
              </Link>
            </li>
          ))}
        </ul>
      </Band>
    </>
  );
}

function Opening({ config, asOf, fund }: { config: ConfigurationProfile; asOf: string; fund: FundKey }) {
  const { above, below } = openingPieces(config, (f) => formatDay(f.value ?? 0));
  return (
    <OpeningPosition
      title={`Opening position, ${plainDate(asOf)}`}
      reading={`${fundLabel(fund)} at the close. Free and pledged holdings sit above the payment line; repo principal owed to the lender hangs below the line, on the same scale.`}
      above={above}
      below={below}
    />
  );
}

function AtAGlance({ config }: { config: ConfigurationProfile }) {
  const { assets, liabilities, totals } = balanceSides(config);
  const l = config.liquidity;
  const e = config.encumbrance;
  const locations = config.inventory[0]?.locations ?? [];
  const invRows = config.inventory.map((r) => {
    const row: Record<string, unknown> = { key: r.asset.key, asset: r.asset.label, holding: r.holding };
    for (const loc of r.locations) row[loc.key] = loc.value;
    return row;
  });

  return (
    <section className="overview-block overview-glance" aria-labelledby="overview-glance-h">
      <h2 id="overview-glance-h" className="mb-h2">
        The fund at a glance
      </h2>
      <div className="overview-glance__grid">
        <div className="overview-glance__lead">
          <p className="overview-glance__label">Leverage, total assets to net asset value</p>
          <Num figure={config.balance_sheet.leverage} size="poster" digits={1} suffix="x" />
          <dl className="overview-facts">
            <div>
              <dt>Free cash</dt>
              <dd>
                <Num figure={l.free_cash} />
              </dd>
            </div>
            <div>
              <dt>Treasuries, unpledged</dt>
              <dd>
                <Num figure={l.unencumbered_treasuries} />
              </dd>
            </div>
            <div>
              <dt>Free cash and unpledged Treasuries</dt>
              <dd>
                <Num figure={l.cash_and_unencumbered_treasuries} />
              </dd>
            </div>
            <div>
              <dt>Equity, unpledged</dt>
              <dd>
                <Num figure={l.free_equity} />
              </dd>
            </div>
            <div>
              <dt>Uncommitted borrowing available, not drawn</dt>
              <dd>
                <Num figure={l.uncommitted_line} />
              </dd>
            </div>
            <div>
              <dt>Committed standby facility limit</dt>
              <dd>
                <Num figure={l.standby_limit} />
              </dd>
            </div>
          </dl>
        </div>

        <div className="overview-bs" role="group" aria-label="Balance sheet at the opening close, USD millions">
          <div>
            <h3 className="mb-h3">Assets</h3>
            <dl className="overview-bs__list">
              {assets.map((r) => (
                <div key={r.key} className={totals.has(r.key) ? "is-total" : undefined}>
                  <dt>{r.label}</dt>
                  <dd>
                    <Num figure={r.value} bare />
                  </dd>
                </div>
              ))}
            </dl>
          </div>
          <div>
            <h3 className="mb-h3">Liabilities and net asset value</h3>
            <dl className="overview-bs__list">
              {liabilities.map((r) => (
                <div key={r.key} className={`${totals.has(r.key) ? "is-total" : ""}${r.key === "nav" ? " is-nav" : ""}`.trim() || undefined}>
                  <dt>{r.label}</dt>
                  <dd>
                    <Num figure={r.value} bare />
                  </dd>
                </div>
              ))}
            </dl>
          </div>
          <p className="mb-small overview-bs__unit">Market value at the opening close, USD millions.</p>
        </div>
      </div>

      <div className="overview-inventory">
        <h3 className="mb-h3">Where each holding sits</h3>
        <p className="mb-small overview-inventory__lede">
          The repo lender requires cover of <Num figure={e.repo_coverage_required} />; the pledged pool provides{" "}
          <Num figure={e.repo_coverage_provided} /> after the haircut.
        </p>
        <DataTable
          caption="Holdings by location at the opening close"
          rowKey="key"
          note="USD millions, market value at the opening close."
          columns={[
            { key: "asset", header: "Holding" },
            { key: "holding", header: "Total", align: "right", num: { bare: true } },
            ...locations.map((loc) => ({ key: loc.key, header: loc.label, align: "right" as const, num: { bare: true } })),
          ]}
          rows={invRows}
        />
      </div>
    </section>
  );
}

function Owed({ config, data }: { config: ConfigurationProfile; data: InstitutionData }) {
  const h = data.horizon;
  const term = config.repo.filter((t) => t.maturity_day);
  const termDays = term.map((t) => formatDay(t.maturity_day?.value ?? 0)).join(" and ");
  const repoRows = config.repo.map((t) => ({
    key: t.key,
    tranche: t.label,
    principal: t.principal,
    commitment: t.commitment.label,
    due: t.maturity_day && t.maturity_date ? `${formatDay(t.maturity_day.value ?? 0)}, ${plainDate(t.maturity_date)}` : "Each business day unless renewed",
    spread: t.spread,
  }));

  return (
    <Band tone="deep" labelledBy="overview-owed-h">
      <h2 id="overview-owed-h" className="mb-h2">
        What is owed and when
      </h2>
      <div className="overview-owed">
        <RepoSchedule
          title="Repo principal falling due, by business day"
          reading={`The overnight tranche falls due every business day unless renewed by the lender, the term tranches on ${termDays}; under tightened and severe funding, stress starts on ${formatDay(h.stress_start_day.value ?? 0)}.`}
          horizon={h.days}
          stressStart={h.stress_start_day}
          tranches={config.repo}
        />
        <DataTable
          caption="Repo tranches at the opening close"
          rowKey="key"
          columns={[
            { key: "tranche", header: "Tranche" },
            { key: "principal", header: "Principal, USD millions", align: "right", num: { bare: true } },
            { key: "commitment", header: "Lender commitment" },
            { key: "due", header: "Falls due" },
            { key: "spread", header: "Spread over overnight SOFR, per year", align: "right" },
          ]}
          rows={repoRows}
        />

        <div className="overview-dealers">
          {config.derivatives.map((d) => (
            <div key={d.dealer.key} className="overview-dealer">
              <h3 className="mb-h3">{d.dealer.label}</h3>
              <ul className="overview-trades">
                {d.trades.map((t) => (
                  <li key={t.key}>
                    <span>{t.label}</span>
                    <span className="overview-trades__n">
                      <Num figure={t.notional} /> notional
                    </span>
                  </li>
                ))}
              </ul>
              <dl className="overview-facts overview-facts--tight">
                <div>
                  <dt>Variation margin</dt>
                  <dd>
                    Called at {d.variation_margin.call_time}, <Num figure={d.variation_margin.call_lag} /> after valuation, paid by{" "}
                    {d.variation_margin.settlement_time} in{" "}
                    {d.variation_margin.collateral.charAt(0).toLowerCase() + d.variation_margin.collateral.slice(1)}
                  </dd>
                </div>
                <div>
                  <dt>Threshold and minimum transfer</dt>
                  <dd>
                    <Num figure={d.variation_margin.threshold} /> and <Num figure={d.variation_margin.minimum_transfer} />
                  </dd>
                </div>
                <div>
                  <dt>Independent amount required</dt>
                  <dd>
                    <Num figure={d.independent_amount.required} />, tested at {d.independent_amount.test_time}
                  </dd>
                </div>
                <div>
                  <dt>Independent amount posted</dt>
                  <dd>
                    <Num figure={d.independent_amount.posted} /> in Treasuries, {d.independent_amount.custody.toLowerCase()}
                  </dd>
                </div>
              </dl>
            </div>
          ))}
        </div>
        <Notice title="Contractual position">
          Every payment and delivery here has a deadline in the business day. Missing any one in full is a liquidity failure,
          whatever the net asset value.
        </Notice>
      </div>
    </Band>
  );
}

const FUNDING_ORDER: FundingKey[] = ["normal", "tightened", "severe"];

function panelRows(row: ResilienceRow): IntervalRow[] {
  return row.policies.flatMap((p) => {
    const policy = policyOf(p);
    return policy ? [{ key: policy, label: policyLabel(policy), policy, figure: p.incidence }] : [];
  });
}

function listText(items: string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

function readingFor(rows: IntervalRow[], funding: string): string {
  const computed = rows.filter((r) => r.figure.status === "computed" && r.figure.value !== null);
  const none = rows.filter((r) => r.figure.status === "no_failure_observed").map((r) => r.label);
  const parts: string[] = [];
  if (computed.length > 0) {
    const values = computed.map((r) => r.figure.value ?? 0);
    const hiV = Math.max(...values);
    const loV = Math.min(...values);
    const hi = listText(computed.filter((r) => r.figure.value === hiV).map((r) => r.label));
    const lo = listText(computed.filter((r) => r.figure.value === loV).map((r) => r.label));
    parts.push(
      hiV === loV
        ? `the fund misses a payment equally often under ${hi}`
        : `the fund misses a payment most often under ${hi} and least often under ${lo}`,
    );
  }
  if (none.length > 0) parts.push(`no failure observed under ${listText(none)}, with trial count and upper bound stated below the chart`);
  if (parts.length === 0) return `Under ${funding} funding no policy has a published result in this market.`;
  return `Under ${funding} funding, ${parts.join("; ")}. Shares, counts and 95% intervals are in the chart and table.`;
}

/** Zero-failure rows stated with trial count and one-sided upper bound, each tagged with its figure. */
function NoFailureNote({ rows, funding }: { rows: IntervalRow[]; funding: string }) {
  const none = rows.filter((r) => r.figure.status === "no_failure_observed");
  if (none.length === 0) return null;
  return (
    <p className="mb-small overview-panel__nfo">
      Under {funding} funding,{" "}
      {none.map((r, i) => (
        <span key={r.key}>
          {i > 0 && "; "}
          {r.label}:{" "}
          <span {...sourceAttrs(r.figure)}>
            No failure observed
            {r.figure.trials != null ? `, ${formatOutOf(0, r.figure.trials)} trials` : ", trial count of the sample not published"}
            {r.figure.upper !== undefined && `, upper bound ${formatValue(r.figure.upper, r.figure.unit)}`}
          </span>
        </span>
      ))}
      .
    </p>
  );
}

function Resilience({ data, config }: { data: InstitutionData; config: ConfigurationProfile }) {
  const { selection } = useSelection();
  const available = (c: typeof selection) => marketAvailable(data, c);
  const rows = rowsFor(config, selection.market);
  const computed = rows.filter((r) => r.computed);
  const all = computed.flatMap(panelRows);
  const xMax = Math.max(0.0001, ...all.map((r) => Math.max(r.figure.upper ?? 0, r.figure.value ?? 0)));
  const optimisingShown = computed.some((r) =>
    r.policies.some((p) => policyOf(p) === "optimising" && p.incidence.status !== "not_computed"),
  );
  const sampleNote = computed
    .flatMap((r) => r.policies)
    .find((p) => policyOf(p) === "optimising" && p.incidence.status !== "not_computed")?.incidence.note;
  const solvencyRows = computed.flatMap((r) =>
    r.policies.flatMap((p) => {
      const policy = policyOf(p);
      const funding = fundingOf(r);
      if (!p.solvency || !policy || !funding) return [];
      return [
        {
          key: `${funding}-${policy}`,
          condition: `${fundingLabel(funding)} funding, ${policyLabel(policy)}`,
          positive: p.solvency.positive_nav_share,
          median: p.solvency.nav_ratio_median,
        },
      ];
    }),
  );

  return (
    <section className="overview-block overview-resilience" aria-labelledby="overview-res-h">
      <h2 id="overview-res-h" className="mb-h2">
        How often does each policy miss a payment?
      </h2>
      <div className="overview-controls">
        <SelectionBar availability={available} dims={["market"]} label="Market for the failure results" />
      </div>
      <p className="mb-lede overview-res__lede">
        {fundLabel(selection.fund)}, {marketLabel(selection.market).toLowerCase()} market. Share of trials ending in a missed payment
        within <Num figure={data.horizon.days} bare /> business days, with 95% intervals and counts, under each funding regime.
      </p>

      {!marketAvailable(data, selection) ? (
        <Unavailable>{reasonText(rows.find((r) => r.reason)?.reason) ?? "No result was published for this fund and market."}</Unavailable>
      ) : (
        <div className="overview-panels">
          {FUNDING_ORDER.map((f) => {
            const row = rows.find((r) => fundingOf(r) === f);
            const name = fundingLabel(f);
            if (!row || !row.computed) {
              return (
                <div key={f} className="overview-panel overview-panel--none">
                  <h3 className="mb-h3">{name} funding</h3>
                  <Unavailable>{reasonText(row?.reason) ?? "No result was published for this combination."}</Unavailable>
                </div>
              );
            }
            const pr = panelRows(row);
            return (
              <div key={f} className="overview-panel">
                <IntervalDotPlot
                  title={`${name} funding`}
                  reading={readingFor(pr, name.toLowerCase())}
                  rows={pr}
                  xLabel="Trials ending in a missed payment, % (square-root scale)"
                  xMax={xMax}
                  scale="sqrt"
                />
                <NoFailureNote rows={pr} funding={name.toLowerCase()} />
              </div>
            );
          })}
        </div>
      )}

      <div className="overview-notes">
        <Notice title="Conditional result">{data.conditioning}</Notice>
        <Notice title="Negligible failure">{data.numerical_scale}</Notice>
        {optimisingShown && (
          <Notice title="Optimising policy">
            {sampleNote ? `${sampleNote} ` : ""}
            {data.optimising_disclosure}
          </Notice>
        )}
      </div>

      {solvencyRows.length > 0 && (
        <Disclosure summary="Net asset value when the payment was missed">
          <DataTable
            caption="Solvency of failing trials"
            rowKey="key"
            columns={[
              { key: "condition", header: "Funding and policy" },
              { key: "positive", header: "Failing trials with positive NAV", align: "right", num: { count: true } },
              { key: "median", header: "Median NAV at failure, times opening NAV", align: "right", num: { digits: 2 } },
            ]}
            rows={solvencyRows}
            note={`${fundLabel(selection.fund)}, ${marketLabel(selection.market).toLowerCase()} market. Optimising policy results are estimated on a sample and carry no solvency figure.`}
          />
        </Disclosure>
      )}
    </section>
  );
}

