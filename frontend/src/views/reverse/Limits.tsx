/*
  Limits of the reverse stress results: a short list beside the map, and the fuller account of
  what the search covers, how its assumption was checked and what repeated searches found.
*/
import type { ComparisonCount, ReverseData } from "../../data/reverse";
import type { MetaData } from "../../data/meta";
import { DataTable, Notice, Num } from "../../ui";
import { OutOf, Para } from "./parts";

/** Stated next to the map. */
export function MapLimits({ data }: { data: ReverseData }) {
  const a = data.audit;
  const anySmaller = a.repeated.anyFailure[0];
  return (
    <div className="reverse-limits" aria-labelledby="reverse-limits-h">
      <h3 id="reverse-limits-h" className="mb-h3">
        Limits of this map
      </h3>
      <div className="reverse-limits__list">
        <Notice tone="fail" title="Found, not guaranteed">
          {data.statements.wording}
        </Notice>
        {data.domain.text[0] && (
          <Notice title="Searched range">
            <Para paragraph={data.domain.text[0]} inline />
          </Notice>
        )}
        <Notice title="An assumption with exceptions">
          The search assumes a failing shock stays failing when made larger in the same direction. The check of that assumption found{" "}
          <Num figure={a.pooled.violations} /> exceptions in <Num figure={a.pooled.directions} /> directions, all in one group: {a.family.fund.label},{" "}
          {a.family.policy.label}, {a.family.ramp.label.toLowerCase()}.
        </Notice>
        {anySmaller && (
          <Notice title="Repeated searches">
            Repeated with a full scan, <OutOf figure={anySmaller.count} /> searches found a less severe failure than the first search.
          </Notice>
        )}
        <Notice title="No failure found">
          <OutOf figure={a.noFailureOnAssumption} /> results of no failure found rest on that assumption. {data.statements.noFailure}
        </Notice>
        <Notice title="Negligible failure only">
          At <Num figure={a.limit24.count} /> waterfall funding points only a negligible failure, below one US dollar, was found, and no economically significant statement is made.
        </Notice>
      </div>
    </div>
  );
}

function Comparison({ caption, rows }: { caption: string; rows: ComparisonCount[] }) {
  return (
    <DataTable
      caption={caption}
      rowKey="key"
      columns={[
        { key: "label", header: "Result of the repeated search" },
        { key: "count", header: "Searches", align: "right", render: (r) => <OutOf figure={r.count} /> },
      ]}
      rows={rows}
    />
  );
}

/** The fuller account, on the field band. */
export function SearchAccount({ data, meta }: { data: ReverseData; meta: MetaData }) {
  const a = data.audit;
  const o = data.outcomes;
  const outcomeRows = [
    { key: "found", label: "Failure found", figure: o.failureFound },
    { key: "flat", label: "Fails with no market shock, no search needed", figure: o.flatPathFailure },
    { key: "none", label: "No failure found within the searched range", figure: o.noFailureFound },
    { key: "unconverged", label: "Search did not settle", figure: o.unconverged },
    { key: "fellback", label: "Switched to the full scan after an exception", figure: o.fellBack },
    { key: "repeated", label: "Repeated with the full scan", figure: o.repeated },
  ];
  return (
    <div className="mb-stack reverse-account" style={{ ["--stack-gap" as string]: "var(--space-7)" }}>
      <div className="mb-split">
        <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
          <h3 className="mb-h3">Searched range and resolution</h3>
          {data.domain.text.map((p, i) => (
            <Para key={i} paragraph={p} />
          ))}
          <p>{data.statements.severity}</p>
          <p>{data.statements.funding}</p>
        </div>
        <DataTable
          caption="Outcome of every search"
          rowKey="key"
          columns={[
            { key: "label", header: "Outcome" },
            { key: "figure", header: "Searches", align: "right", render: (r) => <OutOf figure={r.figure} /> },
          ]}
          rows={outcomeRows}
          note={
            <>
              <Num figure={o.searches} /> searches across every fund, policy, phasing and standby limit searched.
            </>
          }
        />
      </div>

      <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
        <h3 className="mb-h3">The assumption behind each search</h3>
        <p>{a.assumption}</p>
        <dl className="reverse-account__figures">
          <div>
            <dt>Exceptions, all searches checked</dt>
            <dd>
              <Num figure={a.pooled.violations} size="large" />
              <span className="reverse-account__of">
                in <Num figure={a.pooled.directions} /> directions, <OutOf figure={a.pooled.searchesWithViolation} /> searches
              </span>
            </dd>
          </div>
          <div>
            <dt>Upper bound on the exception rate, all searches</dt>
            <dd>
              <Num figure={a.pooled.upperBound} size="large" digits={2} />
              {a.pooled.upperBound.note && <span className="reverse-account__of">{a.pooled.upperBound.note}</span>}
            </dd>
          </div>
          <div>
            <dt>
              Upper bound in the one group with exceptions
            </dt>
            <dd>
              <Num figure={a.family.upperBound} size="large" digits={2} />
              <span className="reverse-account__of">
                <Num figure={a.family.violations} /> in <Num figure={a.family.directions} /> directions, <Num figure={a.family.searches} /> searches
              </span>
            </dd>
          </div>
        </dl>
        <p>{a.family.statement}</p>
      </div>

      <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
        <h3 className="mb-h3">Repeated searches with the full scan</h3>
        <p>{a.repeated.statement}</p>
        <div className="reverse-account__pair">
          <Comparison caption="Any failure, including a negligible failure" rows={a.repeated.anyFailure} />
          <Comparison caption="Economically significant failures" rows={a.repeated.economicFailure} />
        </div>
      </div>

      <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-3)" }}>
        <Notice tone="field" title="No failure found">
          <OutOf figure={a.noFailureOnAssumption} /> results of no failure found rest on the assumption. {a.exploratory}
        </Notice>
        <Notice tone="field" title="Negligible failure only">
          {a.limit24.statement}
        </Notice>
        <Notice tone="field" title="Liquidity failure, not insolvency">
          {meta.statements.failure} {data.statements.conditioning}
        </Notice>
      </div>
    </div>
  );
}
