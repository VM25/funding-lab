/*
  The fund at a glance, at the opening close: what it holds and what of that is pledged and to
  whom (Inventory, hatched where pledged), how the balance sheet stacks up (two bars on one
  scale), what it owes and on which day (repo principal hanging from a payment line), and the
  margin terms with each dealer.
  Feeds: institution.configurations[]: balance_sheet, liquidity, inventory, encumbrance, repo,
  derivatives; institution.horizon; collateral.configurations[].capacity[].repo_lending_value.
*/
import type { KeyboardEvent } from "react";
import { SelectionBar, type Selection } from "../../app/selection";
import { ChartFrame, Inventory, PlotSvg, stepKey, useActive, type InventoryRow } from "../../charts";
import type { CollateralData } from "../../data/collateral";
import type { Figure } from "../../data/core";
import type { ConfigurationProfile, Horizon } from "../../data/institution";
import { DataTable, Disclosure, Metric, Note, Num, Section, formatDay, formatValue, fundingLabel, sourceAttrs } from "../../ui";
import { lendingFor, plainDate } from "./model";

const v = (f?: Figure | null) => (f && f.status === "computed" && f.value !== null ? f.value : 0);

/* ---------- Balance sheet: two bars on one scale ---------- */

const ASSET_KEYS = ["cash", "cash_independent_amount", "treasuries", "equity", "derivatives"];
const LIABILITY_KEYS = ["repo", "repo_accrued_interest", "uncommitted", "standby"];

function BalanceBars({ config }: { config: ConfigurationProfile }) {
  const rows = config.balance_sheet.rows;
  const total = rows.find((r) => r.key === "total_assets");
  const nav = rows.find((r) => r.key === "nav");
  const scale = Math.max(1e-9, v(total?.value));
  const assets = rows.filter((r) => ASSET_KEYS.includes(r.key) && v(r.value) > 0);
  const claims = [...rows.filter((r) => LIABILITY_KEYS.includes(r.key) && v(r.value) > 0), ...(nav ? [nav] : [])];
  const Bar = ({ label, parts }: { label: string; parts: typeof rows }) => (
    <div className="overview-bs__row">
      <p className="overview-bs__label">{label}</p>
      <div className="overview-bs__bar">
        {parts.map((p) => (
          <span
            key={p.key}
            className={`overview-bs__seg overview-bs__seg--${p.key}`}
            style={{ width: `${(v(p.value) / scale) * 100}%` }}
            {...sourceAttrs(p.value)}
          >
            {v(p.value) / scale >= 0.14 && (
              <>
                <span className="overview-bs__name">{p.label}</span>
                <span className="overview-bs__val mb-figure">{formatValue(v(p.value), "usd_m", { bare: true, digits: 0 })}</span>
              </>
            )}
          </span>
        ))}
      </div>
      {parts.some((p) => v(p.value) / scale < 0.14) && (
        <div className="overview-bs__small">
          {parts.map((p, k) => {
            const left = parts.slice(0, k).reduce((a, q) => a + v(q.value), 0) / scale;
            return v(p.value) / scale < 0.14 ? (
              <span key={p.key} style={left > 0.6 ? { right: `${(1 - left - v(p.value) / scale) * 100}%` } : { left: `${left * 100}%` }}>
                {p.label} <span className="mb-figure">{formatValue(v(p.value), "usd_m", { bare: true, digits: 0 })}</span>
              </span>
            ) : null;
          })}
        </div>
      )}
    </div>
  );
  return (
    <div className="overview-bs" role="group" aria-label="Balance sheet at the opening close, USD millions">
      <Metric
        label="Leverage: total assets to net asset value"
        figure={config.balance_sheet.leverage}
        digits={1}
        suffix="x"
        tone="plain"
        gloss={`${formatValue(v(config.balance_sheet.leverage), "ratio", { digits: 2 })} of assets held for each 1.00 of net asset value`}
      />
      <div className="overview-bs__bars">
        <Bar label="Assets" parts={assets} />
        <Bar label="Owed, then net asset value" parts={claims} />
        <p className="overview-bs__unit">Market value, USD millions.</p>
      </div>
    </div>
  );
}

/* ---------- What is owed and when ---------- */

function OwedCalendar({ config, horizon }: { config: ConfigurationProfile; horizon: Horizon }) {
  const n = horizon.days.value ?? 30;
  const days = Array.from({ length: n }, (_, i) => i + 1);
  const overnight = config.repo.filter((t) => t.maturity_day === null);
  const term = config.repo.filter((t) => t.maturity_day !== null);
  const dueOn = (d: number) => [...overnight, ...term.filter((t) => t.maturity_day?.value === d)];
  const maxDue = Math.max(1, ...days.map((d) => dueOn(d).reduce((a, t) => a + Math.abs(v(t.principal)), 0)));
  const stress = horizon.stress_start_day.value ?? 0;
  const [active, setActive] = useActive(n);
  const focusDay = active !== null ? days[active] : null;

  const readout =
    focusDay !== null ? (
      <>
        <strong>{formatDay(focusDay)}</strong>
        {dueOn(focusDay).map((t) => (
          <span key={t.key}>
            {t.label}{" "}
            <span className="mb-figure" {...sourceAttrs(t.principal)}>
              {formatValue(v(t.principal), "usd_m")}
            </span>
            {t.maturity_day === null ? " unless renewed" : " at maturity"}
          </span>
        ))}
      </>
    ) : (
      <span className="mbc-readout__hint">Point at a day, or use the arrow keys, to read what falls due.</span>
    );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    const next = stepKey(e, active, n);
    if (next !== undefined) setActive(next);
  };

  return (
    <ChartFrame
      title="Repo principal falling due, by business day"
      reading="The overnight tranche falls due every day unless the lender renews; each term tranche falls due once, at maturity."
      readout={readout}
      height={(w) => (w < 480 ? 230 : 250)}
      exact={{
        caption: "Repo tranches at the opening close",
        columns: [
          { key: "tranche", header: "Tranche" },
          { key: "principal", header: "Principal", align: "right" },
          { key: "commitment", header: "Lender commitment" },
          { key: "due", header: "Falls due" },
          { key: "spread", header: "Spread over overnight SOFR, per year", align: "right" },
        ],
        rows: config.repo.map((t) => ({
          tranche: t.label,
          principal: t.principal,
          commitment: t.commitment.label,
          due:
            t.maturity_day && t.maturity_date
              ? `${formatDay(t.maturity_day.value ?? 0)}, ${plainDate(t.maturity_date)}`
              : "Each business day unless renewed",
          spread: t.spread,
        })),
      }}
    >
      {({ width, height, readoutId }) => {
        const narrow = width < 480;
        const margin = { top: 34, right: 6, bottom: 44, left: 6 };
        const w = width - margin.left - margin.right;
        const h = height - margin.top - margin.bottom;
        const step = w / n;
        const bw = Math.max(2, step * (narrow ? 0.6 : 0.66));
        const x = (d: number) => (d - 1) * step + (step - bw) / 2;
        const y = (val: number) => (val / maxDue) * h;
        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label="Repo principal falling due on each business day. Left and right arrows move between days."
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(px) => setActive(Math.max(0, Math.min(n - 1, Math.floor(px / step))))}
            onLeave={() => setActive(null)}
          >
            {() => (
              <>
                {stress > 0 && (
                  <g {...sourceAttrs(horizon.stress_start_day)}>
                    <line className="overview-stressline" x1={(stress - 1) * step} x2={(stress - 1) * step} y1={-24} y2={h} />
                    <text className="mbc-annot" x={(stress - 1) * step + 6} y={-14}>
                      {narrow ? "Stressed lending from here" : "Under tightened or severe lending, terms change from here"}
                    </text>
                  </g>
                )}
                {days.map((d) => {
                  let run = 0;
                  const on = focusDay === d;
                  return (
                    <g key={d} className={on ? "overview-due is-on" : "overview-due"}>
                      {dueOn(d).map((t) => {
                        const y0 = y(run);
                        run += Math.abs(v(t.principal));
                        const isTerm = t.maturity_day !== null;
                        return (
                          <rect
                            key={t.key}
                            className={isTerm ? "overview-due__term" : "overview-due__overnight"}
                            x={x(d)}
                            y={y0}
                            width={bw}
                            height={Math.max(1, y(run) - y0 - 1)}
                            {...sourceAttrs(t.principal)}
                          />
                        );
                      })}
                      {term.some((t) => t.maturity_day?.value === d) && !narrow && (
                        <text className="mbc-annot" x={x(d) + bw + 5} y={y(run) - 4}>
                          Term
                        </text>
                      )}
                    </g>
                  );
                })}
                <line className="overview-payline" x1={0} x2={w} y1={0} y2={0} />
                <text className="mbc-annot" x={w} y={-6} textAnchor="end">
                  {narrow ? "" : "Payment line"}
                </text>
                {days
                  .filter((d) => d === 1 || d % 5 === 0)
                  .filter((d) => !narrow || d === 1 || d % 10 === 0)
                  .map((d) => (
                    <text key={d} className="mbc-tick mb-figure" x={x(d) + bw / 2} y={h + 18} textAnchor="middle">
                      {d}
                    </text>
                  ))}
                <text className="mbc-axis-title" x={0} y={h + 38}>
                  Business day; bar depth is principal due, USD millions
                </text>
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

/* ---------- Dealers ---------- */

function Dealers({ config }: { config: ConfigurationProfile }) {
  return (
    <div className="overview-dealers">
      {config.derivatives.map((d) => (
        <div key={d.dealer.key} className="overview-dealer">
          <h4 className="overview-dealer__name">{d.dealer.label}</h4>
          <ul className="overview-dealer__trades">
            {d.trades.map((t) => (
              <li key={t.key}>
                <span>{t.label}</span>
                <span className="overview-dealer__n">
                  <Num figure={t.notional} /> notional
                </span>
              </li>
            ))}
          </ul>
          <dl className="overview-dealer__terms">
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
              <dt>Independent amount</dt>
              <dd>
                <Num figure={d.independent_amount.required} /> required, tested at {d.independent_amount.test_time};{" "}
                <Num figure={d.independent_amount.posted} /> posted in Treasuries, {d.independent_amount.custody.toLowerCase()}
              </dd>
            </div>
          </dl>
        </div>
      ))}
    </div>
  );
}

/* ---------- Section ---------- */

export function Glance({
  config,
  horizon,
  collateral,
  selection,
}: {
  config: ConfigurationProfile | undefined;
  horizon: Horizon;
  collateral: CollateralData | undefined;
  selection: Selection;
}) {
  if (!config) return null;
  const l = config.liquidity;
  const e = config.encumbrance;
  const { map: lending } = lendingFor(collateral, selection.fund, selection.funding);
  const lendingLabel = `Lent against under ${fundingLabel(selection.funding).toLowerCase()} lending`;

  const cashPledged = e.independent_amounts
    .filter((ia) => v(ia.posted_cash) > 0)
    .map((ia) => ({ key: `ia-cash-${ia.dealer.key}`, label: `Posted to ${ia.dealer.label}`, value: ia.posted_cash }));

  const rows: InventoryRow[] = [
    {
      key: "cash",
      label: "Cash",
      // With no cash pledged, free cash is the whole holding, so the block carries its amount like the others.
      holding: cashPledged.length === 0 ? l.free_cash : undefined,
      free: l.free_cash,
      pledged: cashPledged,
      lending: l.free_cash,
      lendingLabel: "Usable directly",
    },
    ...config.inventory.map((r) => {
      const free = r.locations.find((loc) => loc.key === "free");
      return {
        key: r.asset.key,
        label: r.asset.label,
        holding: r.holding,
        free: free?.value ?? r.holding,
        pledged: r.locations.filter((loc) => loc.key !== "free").map((loc) => ({ key: loc.key, label: loc.label, value: loc.value })),
        lending: collateral ? (lending.has(r.asset.key) ? lending.get(r.asset.key) : undefined) : undefined,
        lendingLabel,
      };
    }),
  ];

  return (
    <Section
      id="at-a-glance"
      layout="split"
      className="overview-glance"
      title="What the fund holds, pledges and owes"
      reading={`Opening close of ${plainDate(horizon.as_of)}, before any stress. Pledged holdings are hatched and named by location.`}
    >
      <div className="overview-glance__col">
        <SelectionBar dims={["fund"]} label="Fund" />
        <BalanceBars config={config} />
        <Inventory
          title="Holdings, free and pledged"
          reading="One block per holding on one scale. A lender advances cash against the solid part; the open slice is the haircut."
          rows={rows}
          remaining={[
            { key: "uncommitted", label: "Uncommitted line, undrawn", figure: l.uncommitted_line },
            { key: "standby", label: "Standby facility limit", figure: l.standby_limit },
          ]}
          level={3}
        />
        <Disclosure summary="Liquidity and balance sheet, exact figures">
          <DataTable
            caption="Liquidity at the opening close"
            rowKey="key"
            columns={[
              { key: "label", header: "Resource" },
              { key: "figure", header: "USD millions", align: "right", num: { bare: true } },
            ]}
            rows={[
              { key: "cash", label: "Free cash", figure: l.free_cash },
              { key: "tsy", label: "Treasuries, unpledged", figure: l.unencumbered_treasuries },
              { key: "both", label: "Free cash and unpledged Treasuries", figure: l.cash_and_unencumbered_treasuries },
              { key: "eq", label: "Equity, unpledged", figure: l.free_equity },
              { key: "unc", label: "Uncommitted borrowing available, not drawn", figure: l.uncommitted_line },
              { key: "sb", label: "Committed standby facility limit", figure: l.standby_limit },
              { key: "req", label: "Repo cover required", figure: e.repo_coverage_required },
              { key: "prov", label: "Repo cover provided after the haircut", figure: e.repo_coverage_provided },
            ]}
          />
          <DataTable
            caption="Balance sheet at the opening close"
            rowKey="key"
            columns={[
              { key: "label", header: "Line" },
              { key: "value", header: "USD millions", align: "right", num: { bare: true } },
            ]}
            rows={config.balance_sheet.rows.map((r) => ({ key: r.key, label: r.label, value: r.value }))}
            note="Market value at the opening close."
          />
        </Disclosure>
      </div>
      <div className="overview-glance__col">
        <OwedCalendar config={config} horizon={horizon} />
        <Dealers config={config} />
        <Note lead="Contractual position">
          Every payment and delivery here has a deadline within the business day. Missing any one in full is a liquidity failure, whatever
          the net asset value.
        </Note>
      </div>
    </Section>
  );
}
