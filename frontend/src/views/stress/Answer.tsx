import type { MetaData } from "../../data/meta";
import { SelectionBar, useSelection } from "../../app/selection";
import { IntervalDotPlot, type IntervalRow } from "../../charts";
import { Num, POLICIES, Statement, Unavailable } from "../../ui";
import { NotComputedMark } from "./parts";
import { Paired } from "./Paired";
import { fundLong, fundingText, marketText, policyText, type StressIndex } from "./model";

export function Answer({ index, meta }: { index: StressIndex; meta: MetaData | undefined }) {
  const { selection } = useSelection();
  const cell = index.cell(selection);
  const horizon = index.data.horizonDays;
  const rows: IntervalRow[] = [];
  const missing: { label: string; reason?: string }[] = [];
  for (const p of POLICIES) {
    const s = { ...selection, policy: p.value };
    const c = index.cell(s);
    if (c) rows.push({ key: p.value, label: p.label, policy: p.value, figure: c.failure.contractual });
    else missing.push({ label: p.label, reason: index.reason(s) });
  }
  const context = `${fundLong(selection.fund)}, ${fundingText(selection.funding)} funding, ${marketText(selection.market)} market`;
  const sampled = cell?.estimation.key !== undefined && cell.estimation.key !== "every_trial";

  const answer = cell ? (
    <div className="stress__answer">
      <div className="stress__poster" key={`${selection.fund}${selection.funding}${selection.market}${selection.policy}`}>
        <Num figure={cell.failure.contractual} size="poster" count interval />
        <p className="stress__caption">
          of trials miss a contractual payment or delivery within <Num figure={horizon} bare /> business days.
        </p>
        <p className="stress__context">
          {context}, {policyText(selection.policy)}. Fat-tailed daily market moves.
        </p>
        {sampled && (
          <p className="stress__context">
            {cell.estimation.label}. The count shows sampled trials.
          </p>
        )}
        <dl className="stress__split">
          <div>
            <dt>Economically significant</dt>
            <dd>
              <Num figure={cell.failure.economic} count />
            </dd>
          </div>
          <div>
            <dt>Negligible failure</dt>
            <dd>
              <Num figure={cell.failure.numerical} count />
            </dd>
          </div>
        </dl>
        <p className="mb-small">{index.data.notes.numericalScale}</p>
      </div>
      <section className="stress__compare" aria-labelledby="stress-compare-h">
        <h2 id="stress-compare-h" className="stress__kicker">
          Same conditions, every policy
        </h2>
        <IntervalDotPlot
          title="Failure incidence by policy"
          reading={`${context}: share of trials with a missed payment under each policy, with 95% intervals; a hollow marker means no failure observed, drawn to the upper bound.`}
          rows={rows}
          xLabel="Failure incidence, % of trials"
        />
        {missing.length > 0 && (
          <ul className="stress__missing" aria-label="Policies without a result here">
            {missing.map((m) => (
              <li key={m.label}>
                <strong>{m.label}</strong> <NotComputedMark>{m.reason}</NotComputedMark>
              </li>
            ))}
          </ul>
        )}
        {rows.some((r) => r.policy === "optimising") && <p className="mb-small">{index.data.notes.optimising}</p>}
        <Paired />
      </section>
    </div>
  ) : (
    <Unavailable>{index.reason(selection) ?? "This combination was not modelled. Nothing is estimated or filled in."}</Unavailable>
  );

  return (
    <Statement
      question="How often does the fund fail under stress?"
      controls={<SelectionBar availability={index.available} label="Fund, funding, market and policy" />}
      answer={answer}
    >
      <p>{meta?.statements.synthetic ?? index.data.notes.conditioning}</p>
      <p className="mb-small">
        {index.data.notes.conditioning} {index.data.notes.liquidityNotSolvency}
      </p>
    </Statement>
  );
}
