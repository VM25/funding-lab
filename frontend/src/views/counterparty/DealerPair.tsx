/*
  The answer of the view: the two dealer relationships side by side, never netted.
  Each column shows what the fund has posted to that dealer above the headroom line (hatched,
  because it is encumbered) and the independent amount the dealer requires below it.
*/
import type { Dealer } from "../../data/counterparty";
import { Num, Swatch } from "../../ui";

function scaleMax(dealers: Dealer[]): number {
  const values = dealers.flatMap((d) => [
    d.independentAmount.required.value ?? 0,
    d.independentAmount.postedSecurities.reduce((a, s) => a + (s.marketValue.value ?? 0), 0),
  ]);
  return Math.max(...values, 0) || 1;
}

function DealerColumn({ dealer, max }: { dealer: Dealer; max: number }) {
  const ia = dealer.independentAmount;
  const vm = dealer.variationMargin;
  const id = `counterparty-dealer-${dealer.key}`;
  const posted = ia.postedSecurities.reduce((a, x) => a + (x.marketValue.value ?? 0), 0);
  const required = ia.required.value ?? 0;
  return (
    <article className="counterparty__dealer" aria-labelledby={id}>
      <h2 id={id} className="counterparty__dealer-name">
        {dealer.label}
      </h2>

      <div className="counterparty__stake">
        <div className="counterparty__stake-bar counterparty__stake-bar--up" aria-hidden="true">
          <span className="counterparty__bar counterparty__bar--pledged" style={{ height: `calc(var(--stake-h) * ${posted / max})` }} />
        </div>
        <div className="counterparty__stake-above">
          {ia.postedSecurities.map((s) => (
            <p key={s.key} className="counterparty__posted">
              <Num figure={s.marketValue} size="poster" />
              <span className="counterparty__posted-what">
                <Swatch state="pledged" />
                {s.label}, posted as independent amount at opening market value
              </span>
            </p>
          ))}
          <p className="counterparty__where">
            {ia.segregated
              ? "Held at a segregated custodian, so the collateral stays the fund's property if the dealer defaults."
              : "Held by the dealer, so the collateral is at risk if the dealer defaults."}
          </p>
        </div>
        <div className="counterparty__stake-line" aria-hidden="true" />
        <div className="counterparty__stake-bar counterparty__stake-bar--down" aria-hidden="true">
          <span className="counterparty__bar counterparty__bar--owed" style={{ height: `calc(var(--stake-h) * ${required / max})` }} />
        </div>
        <div className="counterparty__stake-below">
          <span className="counterparty__label">
            <Swatch state="owed" />
            Required independent amount
          </span>
          <Num figure={ia.required} size="large" />
        </div>
      </div>

      <h3 className="counterparty__minor">Positions</h3>
      <ul className="counterparty__trades">
        {dealer.trades.map((t) => (
          <li key={`${t.instrument.key}-${t.position.key}`}>
            <span className="counterparty__trade-name">
              {t.instrument.label}, {t.position.label.toLowerCase()}
            </span>
            <span className="counterparty__trade-figs">
              <span>
                Notional <Num figure={t.notional} />
              </span>
              <span>
                Independent amount <Num figure={t.independentAmountRate} /> of notional
              </span>
            </span>
          </li>
        ))}
      </ul>

      <h3 className="counterparty__minor">Margin terms</h3>
      <dl className="counterparty__terms">
        <div>
          <dt>Variation margin</dt>
          <dd>{vm.collateral}, called daily</dd>
        </div>
        <div>
          <dt>Threshold</dt>
          <dd>
            <Num figure={vm.threshold} />
          </dd>
        </div>
        <div>
          <dt>Minimum transfer</dt>
          <dd>
            <Num figure={vm.minimumTransfer} />
          </dd>
        </div>
        <div>
          <dt>Call lag</dt>
          <dd>
            <Num figure={vm.callLagDays} /> after valuation
          </dd>
        </div>
        <div>
          <dt>Call and settlement</dt>
          <dd>
            Called {vm.callTime}, settles by {vm.settlementTime}
          </dd>
        </div>
        <div>
          <dt>Cash margin received</dt>
          <dd>{vm.receivedCashUsable ? "Usable by the fund" : "Not usable by the fund"}</dd>
        </div>
        <div>
          <dt>Independent amount call threshold</dt>
          <dd>
            <Num figure={ia.callThreshold} />
          </dd>
        </div>
      </dl>
    </article>
  );
}

export function DealerPair({ dealers }: { dealers: Dealer[] }) {
  const max = scaleMax(dealers);
  return (
    <div className="counterparty__pair">
      {dealers.map((d) => (
        <DealerColumn key={d.key} dealer={d} max={max} />
      ))}
    </div>
  );
}
