/*
  Each dealer, kept apart: two equal columns, one netting set each. Per dealer: the summary of the
  exposure measure chosen above, the split of exposure at close-out into posted collateral at risk
  (hatched) and replacement cost, the positions and the margin terms. Day-by-day figures sit
  behind an "Exact figures" disclosure.
*/
import type { CounterpartyExposureData } from "../../data/counterparty-exposure";
import type { Dealer } from "../../data/counterparty";
import type { Labelled } from "../../data/stress";
import { DataTable, Disclosure, Metric, Num, Section, formatDay, formatRange, sourceAttrs } from "../../ui";
import { dealersOf, findProfile, type ExposureChoice } from "./ExposureAnswer";
import { measureKey, point } from "./figures";
import { joinHyphens, keepHyphens } from "./keep";

type Props = {
  exposure: CounterpartyExposureData;
  dealers: Dealer[];
  periods: Labelled[];
  choice: ExposureChoice;
  day: number;
};

function CloseOutSplit({ exposure, dealer, period, periodLabel }: { exposure: CounterpartyExposureData; dealer: string; period: string; periodLabel: string }) {
  const posted = findProfile(exposure, dealer, "close_out_posted_collateral", period)?.expectedPositive;
  const replacement = findProfile(exposure, dealer, "close_out_replacement_cost", period)?.expectedPositive;
  const totalFig = findProfile(exposure, dealer, "close_out", period)?.expectedPositive;
  if (!posted || !replacement || !totalFig) return null;
  const p = posted.value ?? 0;
  const r = replacement.value ?? 0;
  const sum = Math.max(0.0001, p + r);
  return (
    <div className="counterparty-split">
      <p className="counterparty-split__title">{keepHyphens(`Average exposure at close-out, ${periodLabel}`)}</p>
      <p className="counterparty-split__total">
        <Num figure={totalFig} digits={3} size="large" />
      </p>
      <div className="counterparty-split__bar" aria-hidden="true">
        <span className="counterparty-split__posted mb-hatch" style={{ flexGrow: p / sum }} {...sourceAttrs(posted)} />
        <span className="counterparty-split__replace" style={{ flexGrow: r / sum }} {...sourceAttrs(replacement)} />
      </div>
      <dl className="counterparty-split__parts">
        <div>
          <dt>
            <span className="counterparty-key counterparty-key--hatch" aria-hidden="true" />
            Posted collateral at risk
          </dt>
          <dd>
            <Num figure={posted} digits={3} />
          </dd>
        </div>
        <div>
          <dt>
            <span className="counterparty-key counterparty-key--bone" aria-hidden="true" />
            Replacement cost
          </dt>
          <dd>
            <Num figure={replacement} digits={3} />
          </dd>
        </div>
      </dl>
      <p className="counterparty-split__note">{keepHyphens(exposure.notes.split)}</p>
    </div>
  );
}

function DealerColumn({ exposure, dealer, label, periods, choice, day }: Props & { dealer: Dealer; label: Labelled }) {
  const measure = measureKey(choice.timing, choice.basis);
  const period = choice.timing === "close_out" ? choice.period : null;
  const profile = findProfile(exposure, label.key, measure, period);
  const periodLabel = periods.find((p) => p.key === choice.period)?.label.toLowerCase() ?? "";
  const measureLabel = exposure.measures.find((m) => m.key === measure)?.label.toLowerCase() ?? "";
  const vm = dealer.variationMargin;
  const ia = dealer.independentAmount;
  const horizon = exposure.horizonDays.value ?? 30;
  const days = Array.from({ length: horizon + 1 }, (_, d) => d);
  const q99 = profile ? point(profile.pfe.q99, day) : undefined;

  return (
    <article className="counterparty-dealer" aria-labelledby={`counterparty-${label.key}`}>
      <h3 id={`counterparty-${label.key}`} className="counterparty-dealer__name">
        {label.label}
      </h3>

      {profile && q99 ? (
        <div className="counterparty-dealer__figures">
          <Metric
            label="Average expected exposure over the 30 days"
            figure={profile.expectedPositive}
            digits={3}
            tone="plain"
            gloss={joinHyphens(`${measureLabel.charAt(0).toUpperCase()}${measureLabel.slice(1)}${period ? `, ${periodLabel}` : ""}`)}
          />
          <dl className="counterparty-dealer__stats">
            <div>
              <dt>Average of the running maximum</dt>
              <dd>
                <Num figure={profile.effectiveExpectedPositive} digits={3} />
              </dd>
            </div>
            <div>
              <dt>Exceeded in 1 in 100 trials, {formatDay(day).toLowerCase()}</dt>
              <dd>
                <Num figure={q99} digits={3} />
              </dd>
              {q99.lower !== undefined && q99.upper !== undefined && (
                <dd className="counterparty-dealer__ci" {...sourceAttrs(q99, "interval")}>
                  95% interval {formatRange(q99.lower, q99.upper, q99.unit, { digits: 3 })}
                </dd>
              )}
            </div>
            <div>
              <dt>Trials with any exposure, {formatDay(day).toLowerCase()}</dt>
              <dd>
                <Num figure={point(profile.positiveShare, day)} />
              </dd>
            </div>
            <div>
              <dt>Days with a 1 in 100 interval wider than the stated precision</dt>
              <dd>
                <Num figure={profile.pfe.q99.daysTargetNotMet} />
              </dd>
            </div>
          </dl>
        </div>
      ) : (
        <p className="counterparty-dealer__none">Not computed for this measure.</p>
      )}

      <CloseOutSplit exposure={exposure} dealer={label.key} period={choice.period} periodLabel={periodLabel} />

      <div className="counterparty-dealer__terms">
        <h4 className="counterparty-minor">Positions</h4>
        <ul className="counterparty-trades">
          {dealer.trades.map((t) => (
            <li key={`${t.instrument.key}-${t.position.key}`}>
              <span className="counterparty-trades__name">
                {t.instrument.label}, {t.position.label.toLowerCase()}
              </span>
              <span className="counterparty-trades__figs">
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

        <h4 className="counterparty-minor">Margin terms</h4>
        <dl className="counterparty-terms">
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
            <dt>Called at</dt>
            <dd>
              <span className="mb-figure">{vm.callTime}</span>
            </dd>
          </div>
          <div>
            <dt>Settles by</dt>
            <dd>
              <span className="mb-figure">{vm.settlementTime}</span>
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
      </div>

      {profile && (
        <Disclosure summary={`${label.label}, exact figures by business day`}>
          <DataTable
            caption={`${label.label}, ${measureLabel}${period ? `, ${periodLabel}` : ""}, by business day`}
            hideCaption
            rowKey="key"
            columns={[
              { key: "day", header: "Business day" },
              { key: "ee", header: "Expected", align: "right", num: { digits: 3 } },
              { key: "se", header: "Standard error", align: "right", num: { digits: 4 } },
              { key: "q95", header: "1 in 20", align: "right", num: { interval: true, digits: 3 } },
              { key: "q99", header: "1 in 100", align: "right", num: { interval: true, digits: 3 } },
              { key: "pos", header: "Trials with exposure", align: "right" },
            ]}
            rows={days.map((d) => ({
              key: String(d),
              day: formatDay(d),
              ee: point(profile.expected, d),
              se: point(profile.expectedStandardError, d),
              q95: point(profile.pfe.q95, d),
              q99: point(profile.pfe.q99, d),
              pos: point(profile.positiveShare, d),
            }))}
            current={String(day)}
            note="USD millions. 1 in 20 and 1 in 100 are levels exceeded in that share of trials, with daily 95% intervals covering sampling error only."
          />
        </Disclosure>
      )}
    </article>
  );
}

export function DealersSection(props: Props) {
  const { exposure, dealers } = props;
  const labels = dealersOf(exposure);
  return (
    <Section
      id="dealers"
      layout="split"
      title="Each dealer, kept apart"
      reading={
        <>
          One netting set per dealer; nothing is netted across the two. {keepHyphens(exposure.notes.engine)} <Num figure={exposure.trials} /> trials,{" "}
          {keepHyphens(exposure.market.label.toLowerCase())}, {keepHyphens(exposure.law.label.toLowerCase())}.
        </>
      }
    >
      {labels.map((l) => {
        const dealer = dealers.find((d) => d.key === l.key);
        return dealer ? <DealerColumn key={l.key} {...props} dealer={dealer} label={l} /> : null;
      })}
    </Section>
  );
}
