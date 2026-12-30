/*
  Register: every declared figure by status. The reported share fills almost the whole bar, so
  the remainder is magnified below it, one mark per figure, grouped by status.
*/
import type { Figure } from "../../data/core";
import type { MetaData } from "../../data/meta";
import { Num } from "../../ui";
import { FigureNum } from "./Figured";

type Group = { key: string; term: string; long: string; figure: Figure; sub?: { term: string; figure: Figure } };

/** A status description without the status words it repeats: "Not computed; no figure..." */
function withoutTerm(long: string, term: string): string {
  if (!long.toLowerCase().startsWith(term.toLowerCase())) return long;
  const rest = long.slice(term.length).replace(/^[;:,.\s]+/, "");
  return rest ? rest.charAt(0).toUpperCase() + rest.slice(1) : long;
}

export function Register({ meta }: { meta: MetaData }) {
  const s = meta.scale;
  const statuses = new Map(meta.labels.statuses.map((e) => [e.key, e]));
  const total = s.registerEntries.value ?? 0;
  const reported = s.reported.value ?? 0;
  const groups: Group[] = [
    {
      key: "not-computed",
      term: statuses.get("not_computed")?.short ?? "Not computed",
      long: statuses.get("not_computed")?.long ?? "",
      figure: s.notComputed,
      sub: { term: "left out by design or withdrawn", figure: s.notComputedByDesign },
    },
    {
      key: "not-applicable",
      term: statuses.get("not_applicable")?.short ?? "Not applicable",
      long: statuses.get("not_applicable")?.long ?? "",
      figure: s.notApplicable,
    },
    {
      key: "unsettled",
      term: statuses.get("unconverged")?.short ?? "Not settled",
      long: statuses.get("unconverged")?.long ?? "",
      figure: s.unconverged,
    },
  ];
  const rest = groups.reduce((a, g) => a + (g.figure.value ?? 0), 0);
  const restShare = total > 0 ? rest / total : 0;

  return (
    <div className="methodology-register">
      <div className="methodology-register__whole">
        <p className="methodology-register__head">
          <span className="methodology-register__label">{statuses.get("computed")?.short ?? "Reported"}</span>{" "}
          <FigureNum figure={s.reported} size="large" />
          <span className="methodology-register__of">
            of <Num figure={s.registerEntries} /> declared figures
          </span>
        </p>
        <div className="methodology-register__bar" aria-hidden="true">
          <span className="methodology-register__reported" style={{ width: `${(reported / Math.max(1, total)) * 100}%` }} />
          <span className="methodology-register__rest" style={{ width: `max(4px, ${restShare * 100}%)` }} />
        </div>
        <svg className="methodology-register__zoom" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <polygon points={`${100 - restShare * 100},0 100,0 100,24 0,24`} />
        </svg>
      </div>
      <div className="methodology-register__groups">
        {groups.map((g) => {
          const n = Math.max(0, Math.round(g.figure.value ?? 0));
          return (
            <div key={g.key} className={`methodology-register__group is-${g.key}`}>
              <p className="methodology-register__term">
                <FigureNum figure={g.figure} size="large" /> <span>{g.term}</span>
              </p>
              <p className="methodology-register__long">
                {withoutTerm(g.long, g.term)}
                {g.sub && (
                  <>
                    {". "}
                    <Num figure={g.sub.figure} /> {g.sub.term}
                  </>
                )}
                .
              </p>
              <div className="methodology-register__marks" aria-hidden="true">
                {Array.from({ length: n }, (_, i) => (
                  <span key={i} />
                ))}
              </div>
            </div>
          );
        })}
      </div>
      <p className="mb-visually-hidden">
        Every figure not reported is drawn below as one mark, grouped by status.
      </p>
      <dl className="methodology-scale">
        <div>
          <dt>Modelled 30-day outcomes behind the main results</dt>
          <dd>
            <FigureNum figure={s.principalTrials} />
          </dd>
        </div>
        <div>
          <dt>Modelled 30-day outcomes in all</dt>
          <dd>
            <FigureNum figure={s.trials} />
          </dd>
        </div>
        <div>
          <dt>Trials kept in full detail</dt>
          <dd>
            <FigureNum figure={s.storedTrials} />
          </dd>
        </div>
        <div>
          <dt>Reverse stress searches</dt>
          <dd>
            <FigureNum figure={s.searches} />
          </dd>
        </div>
        <div>
          <dt>Searches repeated with the full scan</dt>
          <dd>
            <FigureNum figure={s.searchesRepeated} />
          </dd>
        </div>
        <div>
          <dt>Published files</dt>
          <dd>
            <FigureNum figure={s.publishedFiles} />
          </dd>
        </div>
      </dl>
      <p className="methodology-caption">
        {meta.statements.synthetic} {meta.statements.modelled} {meta.statements.horizon} {meta.statements.conditioning} {meta.statements.currency}
      </p>
    </div>
  );
}
