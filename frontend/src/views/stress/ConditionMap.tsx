/*
  Every fund, lending and market combination of the stress design, as three small maps, one
  per lender behaviour. A computed square shows the selected policy's share of trials with a
  missed payment, as a figure and as an ember rule along the foot of the square whose length
  is that share (linear, 0 to 100% of trials); choosing it sets the conditions. A square without a result is
  outlined and unfilled, reads "Not computed" and is not a control.
*/
import { useSelection, type Selection } from "../../app/selection";
import { FUNDING, FUNDS, MARKETS, Section, formatOutOf, formatValue, sourceAttrs, STATUS_TEXT } from "../../ui";
import { fundLong, fundingText, marketText, policyText, type StressIndex } from "./model";

function Square({ index, s, current }: { index: StressIndex; s: Selection; current: boolean }) {
  const { setSelection } = useSelection();
  const row = index.row(s);
  const cell = index.cell(s);
  const words = `${fundLong(s.fund)}, ${fundingText(s.funding).toLowerCase()} lending, ${marketText(s.market).toLowerCase()} market`;

  if (!cell) {
    const policyOnly = row?.status === "computed";
    return (
      <span className={`stress-sq stress-sq--none${current ? " is-current" : ""}`} role="img" aria-label={`${words}: Not computed`}>
        <span className="stress-sq__none" aria-hidden="true">
          Not computed
        </span>
        {policyOnly && (
          <span className="stress-sq__sub" aria-hidden="true">
            for {policyText(s.policy)}
          </span>
        )}
      </span>
    );
  }

  const f = cell.failure.contractual;
  const share = f.status === "computed" && f.value !== null ? f.value : 0;
  const text =
    f.status === "no_failure_observed" ? STATUS_TEXT.no_failure_observed : f.status === "computed" && f.value !== null ? formatValue(f.value, f.unit) : STATUS_TEXT.not_computed;
  const sub =
    f.status === "no_failure_observed"
      ? formatOutOf(0, f.trials ?? 0)
      : f.events !== undefined && f.trials !== undefined
        ? formatOutOf(f.events, f.trials)
        : "";
  return (
    <button
      type="button"
      className={`stress-sq${current ? " is-current" : ""}${share > 0 ? " has-fail" : ""}`}
      aria-pressed={current}
      onClick={() => setSelection({ fund: s.fund, funding: s.funding, market: s.market })}
    >
      <span className="mb-visually-hidden">{`${words}, ${policyText(s.policy).toLowerCase()} policy: `}</span>
      <span className="stress-sq__level" style={{ transform: `scaleX(${share})` }} aria-hidden="true" />
      {f.status === "computed" ? (
        <span className="stress-sq__value mb-figure" {...sourceAttrs(f)}>
          {text}
        </span>
      ) : (
        <span className="stress-sq__words" {...sourceAttrs(f)}>
          {f.status === "no_failure_observed" ? STATUS_TEXT.no_failure_observed : text}
        </span>
      )}
      {sub && (
        <span className="stress-sq__sub mb-figure" {...sourceAttrs(f, "count")}>
          <span className="mb-visually-hidden">, </span>
          {sub}
          <span className="mb-visually-hidden"> trials</span>
        </span>
      )}
    </button>
  );
}

export function ConditionMap({ index }: { index: StressIndex }) {
  const { selection } = useSelection();
  const policyName = policyText(selection.policy);
  const reasons = new Set<string>();
  for (const r of index.data.availability) {
    if (r.reason) reasons.add(r.reason);
    for (const p of r.policies ?? []) if (p.status === "not_computed" && p.reason) reasons.add(`${p.label}: ${p.reason}`);
  }

  return (
    <Section
      id="stress-map"
      title="Which conditions have results"
      reading={`Each square shows the ${policyName.toLowerCase()} share of trials with a missed payment, in figures and as an ember rule from 0 to 100%. Choosing a square sets the conditions.`}
      className="stress-map-section"
    >
      <div className="stress-map">
        {FUNDING.map((fd, gi) => (
          <table key={fd.value} className={`stress-map__panel${gi > 0 ? " is-follow" : ""}`}>
            <caption className="stress-map__title">{fd.label} lending</caption>
            <thead>
              <tr>
                <th scope="col" className="stress-map__corner">
                  <span className="mb-visually-hidden">Fund</span>
                </th>
                {MARKETS.map((m) => (
                  <th key={m.value} scope="col" className="stress-map__col">
                    {m.short}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {FUNDS.map((fund) => (
                <tr key={fund.value}>
                  <th scope="row" className="stress-map__row">
                    {fund.short}
                  </th>
                  {MARKETS.map((m) => {
                    const s: Selection = { ...selection, fund: fund.value, funding: fd.value, market: m.value };
                    const current = s.fund === selection.fund && s.funding === selection.funding && s.market === selection.market;
                    return (
                      <td key={m.value}>
                        <Square index={index} s={s} current={current} />
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </div>
      <ul className="stress-map__reasons" aria-label="Why some squares read Not computed">
        {[...reasons].map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
    </Section>
  );
}
