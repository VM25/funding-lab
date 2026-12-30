/*
  What the search covers and misses. Left: the searched range and resolution, and the outcome of
  every published search as a countable field (one mark per search). Right: the assumption
  behind each search, how often the check found it broken, and what repeated searches found.
*/
import type { Figure } from "../../data/core";
import type { ComparisonCount, ReverseData } from "../../data/reverse";
import type { MetaData } from "../../data/meta";
import { Comparison, Disclosure, Metric, Note, Num, formatCount, readableOneIn, sourceAttrs } from "../../ui";
import { OutOf, Para } from "./parts";
import type { Kind } from "./model";

/** One run of marks, one per search, in the map's treatment for that outcome. */
function Run({ label, figure, kind }: { label: string; figure: Figure; kind: Kind }) {
  const n = figure.value ?? 0;
  return (
    <div className="reverse-run">
      <p className="reverse-run__label">
        <span>{label}</span> <Num figure={figure} />
      </p>
      <div className={`reverse-run__marks is-${kind}`} {...sourceAttrs(figure)} role="img" aria-label={`${label}: ${formatCount(n)} searches`}>
        {Array.from({ length: n }, (_, i) => (
          <span key={i} className="reverse-run__m" />
        ))}
      </div>
    </div>
  );
}

function CountList({ title, rows, total }: { title: string; rows: ComparisonCount[]; total: Figure }) {
  const max = Math.max(1, total.value ?? 1);
  return (
    <figure className="reverse-counts">
      <figcaption className="reverse-counts__title">{title}</figcaption>
      <ul>
        {rows.map((r) => (
          <li key={r.key}>
            <span className="reverse-counts__label">{r.label}</span>
            <span className="reverse-counts__bar" aria-hidden="true">
              <span style={{ transform: `scaleX(${(r.count.value ?? 0) / max})` }} {...sourceAttrs(r.count)} />
            </span>
            <span className="reverse-counts__value">
              <OutOf figure={r.count} />
            </span>
          </li>
        ))}
      </ul>
    </figure>
  );
}

export function SearchRange({ data }: { data: ReverseData }) {
  const o = data.outcomes;
  return (
    <div className="reverse-account__col">
      <h3 className="reverse-account__h">Searched range and resolution</h3>
      {data.domain.text.slice(0, 1).map((p, i) => (
        <Para key={i} paragraph={p} className="reverse-account__p" />
      ))}
      <p className="reverse-account__p">{data.statements.severity}</p>
      <p className="reverse-account__p">{data.statements.funding}</p>
      <Disclosure summary="Directions and resolution">
        {data.domain.text.slice(1).map((p, i) => (
          <Para key={i} paragraph={p} className="reverse-account__p" />
        ))}
      </Disclosure>

      <h3 className="reverse-account__h reverse-account__h--gap">
        Outcome of every search, <Num figure={o.searches} /> in all
      </h3>
      <p className="reverse-account__p reverse-account__sub">One mark per search, across every fund, policy, phasing and standby facility searched.</p>
      <div className="reverse-runs">
        <Run label="Fails with no market shock" figure={o.flatPathFailure} kind="flat_path_failure" />
        <Run label="Failure found" figure={o.failureFound} kind="failure_found" />
        <Run label="No failure found within the searched range" figure={o.noFailureFound} kind="no_failure_found" />
      </div>
      <p className="reverse-account__p reverse-account__sub">
        <OutOf figure={o.unconverged} noun="searches" /> did not settle: a failure was found, but the final check found a closer one, so no least severe shock is
        stated. <Num figure={o.fellBack} /> searches switched to the full scan after a failed check of the assumption; <Num figure={o.repeated} /> were repeated with
        the full scan.
      </p>
    </div>
  );
}

/** The negligible-failure limit, with its count of funding points in place of "these". */
function LimitStatement({ count, statement }: { count: Figure; statement: string }) {
  const lead = "At these waterfall funding points";
  if (!statement.startsWith(lead)) {
    return (
      <>
        <Num figure={count} /> waterfall funding points. {statement}
      </>
    );
  }
  return (
    <>
      At <Num figure={count} /> waterfall funding points{statement.slice(lead.length)}
    </>
  );
}

export function AssumptionCheck({ data, meta }: { data: ReverseData; meta: MetaData }) {
  const a = data.audit;
  const ub = a.pooled.upperBound;
  const reading = ub.value ? `at most about 1 in ${formatCount(readableOneIn(1 / ub.value))} directions` : undefined;
  return (
    <div className="reverse-account__col">
      <h3 className="reverse-account__h">The assumption behind each search</h3>
      <p className="reverse-account__p">{a.assumption}</p>
      <Metric
        label="Share of directions that break the assumption, at most"
        figure={ub}
        tone="plain"
        digits={2}
        gloss={reading}
        detail={false}
        note={
          <>
            <Num figure={a.pooled.violations} /> exceptions in <Num figure={a.pooled.directions} /> directions checked, in{" "}
            <OutOf figure={a.pooled.searchesWithViolation} /> searches. One-sided 95% upper bound.
          </>
        }
        compare={
          <Comparison
            title="Upper bound"
            digits={2}
            items={[
              { label: "All searches checked", figure: ub, current: true, id: "pooled" },
              { label: `${a.family.fund.label}, ${a.family.policy.label}, ${a.family.ramp.label.toLowerCase()}`, figure: a.family.upperBound, id: "family" },
            ]}
          />
        }
      />
      <p className="reverse-account__p">{a.family.statement}</p>

      <h3 className="reverse-account__h reverse-account__h--gap">Repeated searches with the full scan</h3>
      <p className="reverse-account__p">{a.repeated.statement}</p>
      <div className="reverse-account__pair">
        <CountList title="Any failure, including a negligible failure" rows={a.repeated.anyFailure} total={a.repeated.searches} />
        <CountList title="Economically significant failures" rows={a.repeated.economicFailure} total={a.repeated.searches} />
      </div>

      <div className="reverse-account__notes">
        <Note lead="No failure found">
          <OutOf figure={a.noFailureOnAssumption} /> such results rest on the assumption. {plainExploratory(a.exploratory)}
        </Note>
        <Note lead="Negligible failure only">
          <LimitStatement count={a.limit24.count} statement={a.limit24.statement} />
        </Note>
        <Note lead="Liquidity, not solvency">{meta.statements.failure}</Note>
      </div>
    </div>
  );
}

/* The published caveat opens with how the check came about; that opening is said in plain words,
   with the same meaning, and the rest of the caveat is kept as published. */
function plainExploratory(text: string): string {
  const opening = "This analysis of the assumption was made after results were seen and is exploratory.";
  return text.startsWith(opening)
    ? `This check of the assumption was added once the results were known, so the check is indicative rather than conclusive.${text.slice(opening.length)}`
    : text;
}
