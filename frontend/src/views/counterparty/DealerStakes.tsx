/*
  DealerStakes: the collateral the fund has posted to each dealer as independent amount, against
  the amount each dealer requires, on one USD scale. Dealer A sits above, Dealer B below, as in
  the exposure chart. Posted securities are hatched because they are encumbered; the required
  amount is a bone rule across the bar. Where the collateral is held is said in words.
*/
import type { Dealer } from "../../data/counterparty";
import { Num, formatUsdM, sourceAttrs } from "../../ui";

function total(dealer: Dealer): number {
  return dealer.independentAmount.postedSecurities.reduce((a, s) => a + (s.marketValue.value ?? 0), 0);
}

export function DealerStakes({ dealers }: { dealers: Dealer[] }) {
  const max = Math.max(0.01, ...dealers.flatMap((d) => [total(d), d.independentAmount.required.value ?? 0]));
  return (
    <div className="counterparty-stakes">
      <p className="counterparty-stakes__title">Independent amount posted by the fund</p>
      <ul className="counterparty-stakes__list">
        {dealers.map((d) => {
          const ia = d.independentAmount;
          const required = ia.required.value ?? 0;
          return (
            <li key={d.key} className="counterparty-stakes__row">
              <p className="counterparty-stakes__name">{d.label}</p>
              <div className="counterparty-stakes__bar" aria-hidden="true">
                {ia.postedSecurities.map((s) => (
                  <span
                    key={s.key}
                    className="counterparty-stakes__posted mb-hatch"
                    style={{ width: `${((s.marketValue.value ?? 0) / max) * 100}%` }}
                    {...sourceAttrs(s.marketValue)}
                  />
                ))}
                <span
                  className="counterparty-stakes__required"
                  style={{ left: `${(required / max) * 100}%` }}
                  {...sourceAttrs(ia.required)}
                  title={`Required ${formatUsdM(required)}`}
                />
              </div>
              <dl className="counterparty-stakes__figures">
                {ia.postedSecurities.map((s) => (
                  <div key={s.key}>
                    <dt>Posted: {s.label}</dt>
                    <dd>
                      <Num figure={s.marketValue} />
                    </dd>
                  </div>
                ))}
                <div>
                  <dt>Required</dt>
                  <dd>
                    <Num figure={ia.required} />
                  </dd>
                </div>
              </dl>
              <p className="counterparty-stakes__where">
                {ia.segregated ? "Held at a segregated custodian: stays the fund's property at a default." : "Held by the dealer: at risk at a default."}
              </p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
