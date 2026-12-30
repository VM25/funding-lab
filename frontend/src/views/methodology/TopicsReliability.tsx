/*
  Reliability: how a failure rate and its interval read, with published results; what was not
  computed and why; the limits of the results; and corrections after the principal computation.
*/
import { SelectionBar, conditionsText, useSelection, type Selection } from "../../app/selection";
import { IntervalCompare } from "../../charts";
import type { Figure } from "../../data/core";
import { useDataset } from "../../data/core";
import type { InstitutionData, PolicyResult, ResilienceRow } from "../../data/institution";
import type { MetaData } from "../../data/meta";
import type { MethodBlock, MethodParagraph } from "../../data/methodology";
import { VIEWS } from "../../app/site";
import { DatasetGate, Disclosure, LinkButton, Metric, Note, Unavailable, policyLabel, type PolicyKey } from "../../ui";
import { CORRECTION_LEADS, LIMITATION_LEADS, LIMITATION_VIEW } from "./copy";
import { FigureNum, Figured, figuredParts, lowerFirst, upperFirst } from "./Figured";
import { POLICY_SLUG, configOf, rowAvailable, rowOf } from "./published";

/* ---------- Intervals and bounds ---------- */

const MEASURE_LEADS = ["Failure rate", "Interval and bound", "Compared trial by trial", "Reverse stress"];

export function UncertaintyTopic({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const leads = block.paragraphs.length === MEASURE_LEADS.length ? MEASURE_LEADS : undefined;
  const [first, second, ...rest] = block.paragraphs;
  return (
    <div className="methodology-stack">
      <dl className="methodology-terms">
        {[first, second].filter(Boolean).map((p, i) => (
          <div key={i}>
            <dt>{leads?.[i] ?? ""}</dt>
            <dd>
              <Figured paragraph={p} />
            </dd>
          </div>
        ))}
      </dl>
      <IntervalsExample />
      <div className="methodology-notes">
        {rest.map((p, i) => (
          <Note key={i} lead={leads?.[i + 2]}>
            <Figured paragraph={p} />
          </Note>
        ))}
      </div>
      <Disclosure summary="How figures are written on this site">
        <dl className="methodology-terms methodology-terms--quiet">
          {(
            [
              ["Shares", meta.formatting.share],
              ["Counts", meta.formatting.count],
              ["Amounts", meta.formatting.amount],
              ["Intervals", meta.formatting.interval],
              ["No failure", meta.formatting.noFailure],
            ] as const
          ).map(([term, text]) => (
            <div key={term}>
              <dt>{term}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </Disclosure>
    </div>
  );
}

function IntervalsExample() {
  const state = useDataset<InstitutionData>("institution");
  return (
    <section className="methodology-example" aria-labelledby="methodology-intervals-title">
      <h3 id="methodology-intervals-title" className="methodology-h3">
        Published rates, each with an interval
      </h3>
      <DatasetGate state={state} shape="chart">
        {(data) => <IntervalsBody data={data} />}
      </DatasetGate>
    </section>
  );
}

const DIMS = ["fund", "funding", "market"] as const;

/** A result with no failure observed, from the current conditions or else the nearest published one. */
function boundExample(data: InstitutionData, s: Selection, row: ResilienceRow): { result: PolicyResult; where?: string } | undefined {
  const here = row.policies.find((p) => p.incidence.status === "no_failure_observed");
  if (here) return { result: here };
  const config = configOf(data, s) ?? data.configurations[0];
  for (const c of [config, ...data.configurations]) {
    for (const r of c.resilience) {
      if (!r.computed) continue;
      const p = r.policies.find((x) => x.incidence.status === "no_failure_observed");
      if (p) return { result: p, where: `${c.label}, ${lowerFirst(r.funding.label)}, ${lowerFirst(r.market.label)}` };
    }
  }
  return undefined;
}

function IntervalsBody({ data }: { data: InstitutionData }) {
  const { selection, setSelection } = useSelection();
  const ok = rowAvailable(data, selection);
  const row = ok ? rowOf(data, selection) : undefined;
  const chosen = row?.policies.find((p) => POLICY_SLUG[p.policy.key] === selection.policy);
  const bound = row ? boundExample(data, selection, row) : undefined;
  const label = (p: PolicyResult) => {
    const slug = POLICY_SLUG[p.policy.key];
    return slug ? policyLabel(slug) : p.policy.label;
  };
  return (
    <>
      <SelectionBar availability={(s) => rowAvailable(data, s)} dims={[...DIMS]} />
      {!row ? (
        <Unavailable height={300}>No published results for these conditions.</Unavailable>
      ) : (
        <div className="methodology-intervals">
          <div className="methodology-intervals__chart">
            <IntervalCompare
              title="Share of trials with a missed payment, by policy"
              reading={`${conditionsText(selection, [...DIMS])}. Choose a row to set the policy.`}
              rows={row.policies.map((p) => ({ key: POLICY_SLUG[p.policy.key] ?? p.policy.key, label: label(p), policy: POLICY_SLUG[p.policy.key], figure: p.incidence }))}
              selectedKey={selection.policy}
              onSelect={(key) => key in POLICY_SLUG_REVERSE && setSelection({ policy: key as PolicyKey })}
              scale="sqrt"
              scaleControl
            />
          </div>
          <div className="methodology-intervals__side">
            {chosen && (
              <Metric
                label={`${label(chosen)} policy: the rate, with the range consistent with the count`}
                figure={chosen.incidence}
              />
            )}
            {bound && (
              <Metric
                label={`${label(bound.result)} policy${bound.where ? `, ${bound.where}` : ""}: zero failures, with the largest rate consistent with that`}
                figure={bound.result.incidence}
                note="Zero failures in the trials never means the fund cannot fail."
              />
            )}
            {selection.policy === "optimising" && <Note lead="Optimising policy">{data.optimising_disclosure}</Note>}
          </div>
        </div>
      )}
    </>
  );
}

const POLICY_SLUG_REVERSE: Record<string, true> = { "never-sells": true, waterfall: true, buffer: true, "borrowed-buffer": true, optimising: true };

/* ---------- Not computed ---------- */

export function NotComputedTopic({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const counted: { p: MethodParagraph; figure: Figure; rest: string }[] = [];
  const general: MethodParagraph[] = [];
  for (const p of block.paragraphs) {
    const parts = figuredParts(p.text);
    const head = parts[0];
    const figure = head?.kind === "figure" ? p.figures[head.value] : undefined;
    if (figure) counted.push({ p, figure, rest: p.text.slice(head.value.length + 2).trim() });
    else general.push(p);
  }
  const max = Math.max(1, ...counted.map((c) => c.figure.value ?? 0));
  return (
    <div className="methodology-stack">
      <p className="methodology-total">
        <FigureNum figure={meta.scale.notComputed} size="poster" className="methodology-total__n" />
        <span className="methodology-total__text">
          of <FigureNum figure={meta.scale.registerEntries} /> declared figures are not computed. No substitute figure is estimated or filled in.
        </span>
      </p>
      {general.map((p, i) => (
        <p key={i} className="methodology-line">
          <Figured paragraph={p} />
        </p>
      ))}
      <ul className="methodology-reasons" aria-label="Figures not computed, by reason">
        {counted.map((c, i) => (
          <li key={i} className="methodology-reason">
            <FigureNum figure={c.figure} className="methodology-reason__n" />
            <span className="methodology-reason__bar" style={{ width: `${Math.max(0.6, ((c.figure.value ?? 0) / max) * 100)}%` }} aria-hidden="true" />
            <p className="methodology-reason__text">
              <Figured paragraph={c.p} text={upperFirst(c.rest)} />
            </p>
          </li>
        ))}
      </ul>
      <p className="methodology-caption">Dashed outlines mark figures left uncomputed; length follows the count.</p>
    </div>
  );
}

/* ---------- Limitations ---------- */

export function LimitationsTopic({ block }: { block: MethodBlock }) {
  const led = block.paragraphs.length === LIMITATION_LEADS.length;
  return (
    <ul className="methodology-limits">
      {block.paragraphs.map((p, i) => {
        const path = led ? LIMITATION_VIEW[i] : null;
        const view = path ? VIEWS.find((v) => v.path === path) : undefined;
        return (
          <li key={i} className="methodology-limit">
            <p className="methodology-limit__lead">{led ? LIMITATION_LEADS[i] : ""}</p>
            <p className="methodology-limit__text">
              <Figured paragraph={p} />
            </p>
            <p className="methodology-limit__where">
              <span className="methodology-limit__all">Applies to</span>{" "}
              {view ? (
                <LinkButton to={view.path} variant="plain" aria-label={`Applies to ${view.title}: open that view`}>
                  {view.nav}
                </LinkButton>
              ) : (
                <span>every view</span>
              )}
            </p>
          </li>
        );
      })}
    </ul>
  );
}

/* ---------- Corrections ---------- */

export function CorrectionsTopic({ block }: { block: MethodBlock }) {
  const led = block.paragraphs.length === CORRECTION_LEADS.length;
  return (
    <div className="methodology-stack">
      <p className="methodology-line">Every change made after the main results, with earlier records kept alongside.</p>
      <ol className="methodology-log">
        {block.paragraphs.map((p, i) => {
          const figure = Object.values(p.figures)[0];
          return (
            <li key={i} className="methodology-log__item">
              <p className="methodology-log__lead">
                {led ? CORRECTION_LEADS[i] : ""}
                {figure && <FigureNum figure={figure} size="large" className="methodology-log__n" />}
              </p>
              <p className="methodology-log__text">
                <Figured paragraph={p} />
              </p>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
