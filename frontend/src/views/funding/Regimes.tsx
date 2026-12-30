/*
  Lender behaviour: the three funding regimes side by side, term by term. Each share carries a
  short bone mark scaled within its row (no track), the largest share of the row at 6rem and the
  others in proportion on that same length, so the step from normal to severe reads at a glance. The selected regime is in full ink; a column heading is a button that selects it.
*/
import type { ReactNode } from "react";
import type { Figure } from "../../data/core";
import type { FundingData, Regime } from "../../data/funding";
import { formatValue, sourceAttrs, type FundingKey } from "../../ui";

/** Length of the largest share's mark in a row; a fixed length, so columns of different widths agree. */
const MARK_REM = 6;

function Share({ figure, max }: { figure: Figure; max: number }) {
  const v = figure.value ?? 0;
  return (
    <span className="funding-cell">
      <span className="mb-figure" {...sourceAttrs(figure)}>
        {formatValue(v, figure.unit)}
      </span>
      <span className="funding-cell__mark" style={{ width: `${max > 0 ? (v / max) * MARK_REM : 0}rem` }} aria-hidden="true" />
    </span>
  );
}

type Row = { key: string; term: string; cell: (r: Regime) => ReactNode };

export function Regimes({ data, selected, onSelect }: { data: FundingData; selected: FundingKey; onSelect: (f: FundingKey) => void }) {
  const regimes = data.regimes;
  const rowMax = (pick: (r: Regime) => Figure) => Math.max(0, ...regimes.map((r) => pick(r).value ?? 0));
  const costOf = (r: Regime) => data.sales.costs.find((c) => c.label === r.sale_costs);
  const stress = data.horizon.stress_start_day;
  const stressDay = stress.value !== null ? formatValue(stress.value, "days", { bare: true }) : "";

  const rows: Row[] = [
    {
      key: "roll",
      term: `Overnight repo rolled on day ${stressDay}`,
      cell: (r) => <Share figure={r.overnight_rollover} max={rowMax((x) => x.overnight_rollover)} />,
    },
    { key: "haircut", term: "Repo haircut from the next day", cell: (r) => <Share figure={r.repo_haircut} max={rowMax((x) => x.repo_haircut)} /> },
    {
      key: "unc",
      term: "Uncommitted line still available",
      cell: (r) => <Share figure={r.uncommitted_availability} max={rowMax((x) => x.uncommitted_availability)} />,
    },
    {
      key: "term",
      term: "Term repo at maturity",
      cell: (r) => <span className={r.term_renewal ? "funding-cell__word" : "funding-cell__word is-off"}>{r.term_renewal ? "Renewed" : "Not renewed"}</span>,
    },
    {
      key: "ia",
      term: "Independent amounts, multiple of the agreement",
      cell: (r) => (
        <span className="mb-figure" {...sourceAttrs(r.independent_amount_multiplier)}>
          {formatValue(r.independent_amount_multiplier.value ?? 0, "ratio", { digits: 1, suffix: "x" })}
        </span>
      ),
    },
    {
      key: "costs",
      term: "Cost of a sale, Treasuries and equities",
      cell: (r) => {
        const c = costOf(r);
        if (!c) return <span className="funding-cell__word">{r.sale_costs}</span>;
        return (
          <span className="funding-cell funding-cell--pair">
            <span className="mb-figure" {...sourceAttrs(c.treasury_cost)}>
              {formatValue(c.treasury_cost.value ?? 0, c.treasury_cost.unit)}
            </span>
            <span className="mb-figure" {...sourceAttrs(c.equity_cost)}>
              {formatValue(c.equity_cost.value ?? 0, c.equity_cost.unit)}
            </span>
          </span>
        );
      },
    },
    {
      key: "eqlimit",
      term: "Equity sold per day, share of the opening position",
      cell: (r) => {
        const lim = costOf(r)?.equity_daily_limit;
        return lim ? (
          <span className="mb-figure" {...sourceAttrs(lim)}>
            {formatValue(lim.value ?? 0, lim.unit)}
          </span>
        ) : (
          <span className="funding-cell__word">No limit</span>
        );
      },
    },
  ];

  return (
    <div className="funding-regimes" role="region" aria-label="Lender behaviour by term" tabIndex={0}>
      {/* Roles are stated because the rows are laid out as a grid on narrow screens. */}
      <table className="funding-regimes__table" role="table">
        <caption className="mb-visually-hidden">Lender and dealer behaviour under each lender behaviour, term by term</caption>
        <thead role="rowgroup">
          <tr role="row">
            <th scope="col" role="columnheader" className="funding-regimes__term">
              <span className="mb-visually-hidden">Term</span>
            </th>
            {regimes.map((r) => {
              const on = r.key === selected;
              return (
                <th key={r.key} scope="col" role="columnheader" className={on ? "is-current" : undefined}>
                  <button type="button" className="funding-regimes__pick" aria-pressed={on} onClick={() => onSelect(r.key as FundingKey)}>
                    {r.label.replace(/ funding$/, "")}
                  </button>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody role="rowgroup">
          {rows.map((row) => (
            <tr key={row.key} role="row">
              <th scope="row" role="rowheader" className="funding-regimes__term">
                {row.term}
              </th>
              {regimes.map((r) => (
                <td key={r.key} role="cell" className={r.key === selected ? "is-current" : undefined}>
                  {row.cell(r)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
