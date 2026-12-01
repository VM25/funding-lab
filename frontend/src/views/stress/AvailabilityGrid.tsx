import { useSelection, type Selection } from "../../app/selection";
import { figureText, FUNDING, FUNDS, MARKETS, sourceAttrs } from "../../ui";
import { hasFailures, fundShort, marketText, fundingText, policyText, type StressIndex } from "./model";
import { NotComputedMark, shortText } from "./parts";

/**
 * Every fund, funding and market combination of the stress design. A computed cell shows the
 * selected policy's failure incidence and selects that combination; a cell without a result
 * reads "Not computed" and is not a control.
 */
export function AvailabilityGrid({ index }: { index: StressIndex }) {
  const { selection, setSelection } = useSelection();
  const reasons = new Map<string, string>();
  for (const r of index.data.availability) {
    if (r.reason) reasons.set(r.reason, r.reason);
    for (const p of r.policies ?? []) if (p.status === "not_computed" && p.reason) reasons.set(p.reason, `${p.label}: ${p.reason}`);
  }
  const policyName = policyText(selection.policy);

  return (
    <div className="stress__grid-wrap">
      <h2 id="stress-grid-h" className="mb-h2">
        Which combinations have results?
      </h2>
      <p className="stress__lede">
        Each cell shows {policyName} failure incidence over the horizon. Selecting a cell sets the fund, funding and market above. Cells
        marked Not computed were not modelled.
      </p>
      <div className="stress__grid-scroll" role="region" aria-labelledby="stress-grid-cap" tabIndex={0}>
        <table className="stress__grid">
          <caption id="stress-grid-cap" className="mb-visually-hidden">
            Failure incidence of {policyName} by fund, funding regime and market regime; combinations not modelled read Not computed
          </caption>
          <thead>
            <tr>
              <th rowSpan={2} scope="col" className="stress__grid-corner">Fund</th>
              {FUNDING.map((f) => (
                <th key={f.value} scope="colgroup" colSpan={MARKETS.length} className="stress__grid-group">
                  {f.label} funding
                </th>
              ))}
            </tr>
            <tr>
              {FUNDING.flatMap((f) =>
                MARKETS.map((m) => (
                  <th key={`${f.value}${m.value}`} scope="col" className="stress__grid-col">
                    {m.short}
                  </th>
                )),
              )}
            </tr>
          </thead>
          <tbody>
            {FUNDS.map((fund) => (
              <tr key={fund.value}>
                <th scope="row" className="stress__grid-row">
                  {fund.short}
                </th>
                {FUNDING.flatMap((f) =>
                  MARKETS.map((m) => {
                    const s: Selection = { ...selection, fund: fund.value, funding: f.value, market: m.value };
                    const row = index.row(s);
                    const cell = index.cell(s);
                    const current = s.fund === selection.fund && s.funding === selection.funding && s.market === selection.market;
                    const k = `${fund.value}${f.value}${m.value}`;
                    if (!cell) {
                      const policyMissing = row?.status === "computed";
                      return (
                        <td key={k} className={`stress__gc stress__gc--none${current ? " is-current" : ""}`}>
                          <span className="stress__gc-none">Not computed</span>
                          {policyMissing && <span className="stress__gc-sub">for {policyName}</span>}
                        </td>
                      );
                    }
                    const fig = cell.failure.contractual;
                    const tone = hasFailures(fig) ? "fail" : "free";
                    return (
                      <td key={k} className={`stress__gc${current ? " is-current" : ""}`}>
                        <button
                          type="button"
                          className={`stress__gc-btn stress__gc-btn--${tone} mb-press`}
                          aria-pressed={current}
                          aria-label={`${fundShort(fund.value)}, ${fundingText(f.value)} funding, ${marketText(m.value)} market, ${policyName}: ${figureText(fig, { count: true })}`}
                          onClick={() => setSelection({ fund: fund.value, funding: f.value, market: m.value })}
                          {...sourceAttrs(fig)}
                        >
                          {shortText(fig)}
                        </button>
                      </td>
                    );
                  }),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="stress__reasons">
        <NotComputedMark />
        <ul>
          {[...reasons.values()].map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
