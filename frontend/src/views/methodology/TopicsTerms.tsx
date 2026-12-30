/*
  Terms: liquidity failure against insolvency with one published case, and the five decision
  policies with the line style each carries in every chart.
*/
import { SelectionBar, useSelection } from "../../app/selection";
import { TrialField } from "../../charts";
import { useDataset, type Figure } from "../../data/core";
import type { InstitutionData } from "../../data/institution";
import type { MethodBlock, MethodParagraph } from "../../data/methodology";
import {
  DatasetGate,
  Metric,
  Note,
  POLICIES,
  POLICY_MARKER,
  Unavailable,
  glossShare,
  markerPath,
  policyLabel,
  policyStroke,
  type PolicyKey,
} from "../../ui";
import { FigureNum, Figured, Para, splitTerm, upperFirst } from "./Figured";
import { policyAvailable, policyOf, rowOf } from "./published";

/* ---------- Failure and insolvency ---------- */

export function FailureTopic({ block }: { block: MethodBlock }) {
  const [failure, insolvency, solvent, negligible, ...rest] = block.paragraphs;
  const cases = solvent ? Object.values(solvent.figures)[0] : undefined;
  return (
    <div className="methodology-stack">
      <div className="methodology-versus">
        <div className="methodology-versus__side methodology-versus__side--fail">
          <h3 className="methodology-versus__term">Liquidity failure</h3>
          {failure && <Para paragraph={failure} />}
        </div>
        <div className="methodology-versus__side">
          <h3 className="methodology-versus__term">Insolvency</h3>
          {insolvency && <Para paragraph={insolvency} />}
        </div>
      </div>

      <FailureExample />

      {solvent && (
        <div className="methodology-claim">
          {cases && <FigureNum figure={cases} size="poster" className="methodology-claim__n" />}
          <Para paragraph={solvent} className="methodology-claim__text" />
        </div>
      )}

      {negligible && (
        <dl className="methodology-terms">
          <div>
            <dt>Negligible failure</dt>
            <dd>
              <Figured paragraph={negligible} />
            </dd>
          </div>
        </dl>
      )}
      {rest.map((p, i) => (
        <Para key={i} paragraph={p} className="methodology-line" />
      ))}
    </div>
  );
}

function FailureExample() {
  const state = useDataset<InstitutionData>("institution");
  return (
    <section className="methodology-example" aria-labelledby="methodology-example-title">
      <h3 id="methodology-example-title" className="methodology-h3">
        One published case, trial by trial
      </h3>
      <DatasetGate state={state} shape="chart">
        {(data) => <FailureExampleBody data={data} />}
      </DatasetGate>
    </section>
  );
}

function FailureExampleBody({ data }: { data: InstitutionData }) {
  const { selection } = useSelection();
  const ok = policyAvailable(data, selection);
  const result = ok ? policyOf(rowOf(data, selection), selection.policy) : undefined;
  return (
    <>
      <SelectionBar availability={(s) => policyAvailable(data, s)} />
      {!result ? (
        <Unavailable height={260}>No published failure rate for these conditions.</Unavailable>
      ) : (
        <div className="methodology-example__grid">
          <div className="methodology-example__field">
            <p className="methodology-example__caption">One mark per modelled 30-day outcome under these conditions; a missed payment in ember.</p>
            <TrialField figure={result.incidence} policy={selection.policy} />
          </div>
          <div className="methodology-example__solvency">
            {result.solvency ? (
              <>
                <Metric
                  label="Failing trials with positive net asset value when the payment was missed"
                  figure={result.solvency.positive_nav_share}
                  gloss={glossShare(result.solvency.positive_nav_share, { noun: "failing trials" })}
                  tone="plain"
                />
                <Metric
                  label="Net asset value at the missed payment, median, against the opening"
                  figure={result.solvency.nav_ratio_median}
                  digits={ratioDigits(result.solvency.nav_ratio_median)}
                  suffix="x"
                  tone="plain"
                  gloss={solvencyReading(result.solvency.nav_ratio_median.value)}
                />
              </>
            ) : result.incidence.status === "no_failure_observed" ? (
              <Note lead="Nothing to compare">No payment was missed under these conditions, so solvency at a missed payment does not arise.</Note>
            ) : (
              <Note lead="Solvency at failure">Not reported for this policy, which was assessed on a weighted sample of trials.</Note>
            )}
            {selection.policy === "optimising" && <Note lead="Optimising policy">{data.optimising_disclosure}</Note>}
          </div>
        </div>
      )}
    </>
  );
}

/** Two decimals, or as many more (up to four) as keep the two ends of the interval apart. */
function ratioDigits(figure: Figure): number {
  const { lower, upper } = figure;
  if (lower == null || upper == null) return 2;
  for (let d = 2; d < 4; d += 1) if (lower.toFixed(d) !== upper.toFixed(d)) return d;
  return 4;
}

function solvencyReading(ratio: number | null): string | false {
  if (ratio === null) return false;
  if (ratio > 1) return "Above the opening level: solvent, yet short of cash at the deadline";
  if (ratio > 0) return "Below the opening level but above zero: still solvent";
  return "At or below zero: insolvent";
}

/* ---------- Decision policies ---------- */

function policySlug(name: string): PolicyKey | undefined {
  return POLICIES.find((p) => p.label.toLowerCase() === name.toLowerCase())?.value;
}

const GENERAL_LEADS = ["Same information", "Optimising inflows"];

export function PoliciesTopic({ block }: { block: MethodBlock }) {
  const { selection, setSelection } = useSelection();
  const defined: { slug: PolicyKey; term: string; rest: string; p: MethodParagraph }[] = [];
  const general: MethodParagraph[] = [];
  for (const p of block.paragraphs) {
    const split = splitTerm(p.text);
    const slug = split ? policySlug(split.term) : undefined;
    if (split && slug) defined.push({ slug, term: split.term, rest: split.rest, p });
    else general.push(p);
  }
  const leads = general.length === GENERAL_LEADS.length ? GENERAL_LEADS : undefined;
  return (
    <div className="methodology-stack">
      <p className="methodology-line">
        Each policy keeps one line style in every chart. The policy chosen here, now {policyLabel(selection.policy).toLowerCase()}, carries across every view.
      </p>
      <ul className="methodology-policies">
        {defined.map((d) => {
          const on = d.slug === selection.policy;
          const ring = POLICY_MARKER[d.slug] === "ring";
          return (
            <li key={d.slug} className={on ? "methodology-policy is-on" : "methodology-policy"}>
              <svg className="methodology-policy__line" viewBox="0 0 72 18" aria-hidden="true" focusable="false">
                <path d="M2,9H70" fill="none" style={policyStroke(d.slug, on)} />
                <path
                  d={markerPath(POLICY_MARKER[d.slug], 36, 9, 4.5)}
                  fill={ring ? "var(--bg)" : on ? "var(--series-on)" : "var(--series-off)"}
                  stroke={on ? "var(--series-on)" : "var(--series-off)"}
                  strokeWidth={ring ? 2 : 0}
                />
              </svg>
              <button type="button" className="methodology-policy__name" aria-pressed={on} onClick={() => setSelection({ policy: d.slug })}>
                {d.term}
              </button>
              <p className="methodology-policy__text">
                <Figured paragraph={d.p} text={upperFirst(d.rest)} />
              </p>
            </li>
          );
        })}
      </ul>
      <div className="methodology-notes">
        {general.map((p, i) => (
          <Note key={i} lead={leads?.[i]}>
            <Figured paragraph={p} />
          </Note>
        ))}
      </div>
    </div>
  );
}
