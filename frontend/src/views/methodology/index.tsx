/*
  Methodology: what is assumed, and how reliable the figures are. A navigable reference, not
  an article: the answer first, the definition of failure on the field band, then topics with
  an index. Copy and figures come from the methodology and meta datasets; the uncertainty
  example reads published rates from the institution dataset.
*/
import { useEffect, useId, type ReactNode } from "react";
import { useLocation } from "react-router";
import { PolicyKey as PolicyKeyMark } from "../../charts";
import type { Figure } from "../../data/core";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import type { MethodBlock, MethodParagraph, MethodTable, MethodologyData } from "../../data/methodology";
import { Band, DataTable, DatasetGate, Num, Statement, POLICIES, isFigure, type Column, type PolicyKey } from "../../ui";
import { ASSUMPTIONS, CHECK_LEVELS, CORRECTION_LEADS, INDEX_LABEL, LIMITATION_LEADS, TOPIC_ORDER } from "./content";
import { FigureNum, Figured, figuredParts } from "./Figured";
import { TopicIndex, goToTopic, type Topic } from "./TopicIndex";
import { Uncertainty } from "./Uncertainty";
import "./methodology.css";

const QUESTION = "What is assumed, and how reliable?";

/* ---------- helpers ---------- */

function findFigure(blocks: MethodBlock[], blockKey: string, name: string): Figure | undefined {
  const block = blocks.find((b) => b.key === blockKey);
  return block?.paragraphs.find((p) => name in p.figures)?.figures[name];
}

/** Splits "Term: meaning" at the first colon, for dataset sentences written that way. */
function splitTerm(text: string): { term: string; rest: string } | undefined {
  const at = text.indexOf(": ");
  if (at <= 0 || at > 48) return undefined;
  return { term: text.slice(0, at), rest: text.slice(at + 2) };
}

function upperFirst(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function Statements({ paragraphs, leads }: { paragraphs: MethodParagraph[]; leads?: string[] }) {
  const useLeads = leads && leads.length === paragraphs.length;
  return (
    <ul className={`methodology__statements${useLeads ? " methodology__statements--led" : ""}`}>
      {paragraphs.map((p, i) => (
        <li key={i}>
          {useLeads && <strong className="methodology__lead">{leads[i]}</strong>}
          <p>
            <Figured paragraph={p} />
          </p>
        </li>
      ))}
    </ul>
  );
}

function Topic({ id, heading, children, wide }: { id: string; heading: string; children: ReactNode; wide?: boolean }) {
  return (
    <section id={id} className={`methodology__topic${wide ? " methodology__topic--wide" : ""}`} aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`} className="methodology__topic-h" tabIndex={-1}>
        {heading}
      </h2>
      {children}
    </section>
  );
}

/* ---------- opening answer ---------- */

function Answer({ data, meta }: { data: MethodologyData; meta: MetaData }) {
  const nav = findFigure(data.blocks, "synthetic_fund", "nav");
  const leverage = findFigure(data.blocks, "synthetic_fund", "leverage");
  const level = findFigure(data.blocks, "measurement", "level");
  const s = meta.scale;
  const statuses = new Map(meta.labels.statuses.map((e) => [e.key, e.short]));
  const ledger: { key: string; term: string; figure: Figure; sub?: { term: string; figure: Figure } }[] = [
    { key: "reported", term: statuses.get("computed") ?? "Reported", figure: s.reported },
    {
      key: "not-computed",
      term: statuses.get("not_computed") ?? "Not computed",
      figure: s.notComputed,
      sub: { term: "left out by design or withdrawn", figure: s.notComputedByDesign },
    },
    { key: "not-applicable", term: statuses.get("not_applicable") ?? "Not applicable", figure: s.notApplicable },
    { key: "unconverged", term: statuses.get("unconverged") ?? "Not settled", figure: s.unconverged },
  ];
  return (
    <div className="methodology__answer">
      <div className="methodology__answer-main">
        <FigureNum figure={s.principalTrials} size="poster" />
        <p className="methodology__answer-caption">
          trials in the principal computation, each a simulated outcome for one synthetic fund
          {nav && (
            <>
              {" "}
              with net asset value <FigureNum figure={nav} />
            </>
          )}
          {leverage && (
            <>
              {" "}
              and leverage <FigureNum figure={leverage} />
            </>
          )}
          .
        </p>
        <p className="methodology__answer-line">
          {level ? (
            <>
              Every failure rate carries a <Num figure={level} /> interval. Zero failures read No failure observed, with the trial count and the one-sided upper bound.
            </>
          ) : (
            "Every failure rate carries an interval. Zero failures read No failure observed, with the trial count and the one-sided upper bound."
          )}
        </p>
        <p className="methodology__answer-small">
          {meta.statements.synthetic} {meta.statements.horizon} {meta.statements.currency}
        </p>
      </div>
      <section className="methodology__ledger" aria-labelledby="methodology-ledger-h">
        <h2 id="methodology-ledger-h" className="methodology__ledger-h">
          Published figures by status
        </h2>
        <dl>
          {ledger.map((row) => (
            <div key={row.key} className={`methodology__ledger-row methodology__ledger-row--${row.key}`}>
              <dt>{row.term}</dt>
              <dd>
                <FigureNum figure={row.figure} />
                {row.sub && (
                  <span className="methodology__ledger-sub">
                    <FigureNum figure={row.sub.figure} /> {row.sub.term}
                  </span>
                )}
              </dd>
            </div>
          ))}
          <div className="methodology__ledger-row methodology__ledger-row--total">
            <dt>Every declared figure</dt>
            <dd>
              <FigureNum figure={s.registerEntries} />
            </dd>
          </div>
        </dl>
        <p className="methodology__ledger-note">Not computed means no figure was estimated or filled in.</p>
      </section>
    </div>
  );
}

/* ---------- failure and insolvency (field band) ---------- */

function FailureBand({ block }: { block: MethodBlock }) {
  const [failure, insolvency, solvent, negligible, ...rest] = block.paragraphs;
  const solventFigure = solvent ? Object.values(solvent.figures)[0] : undefined;
  return (
    <section id="failure" className="methodology__failure" aria-labelledby="failure-h">
      <Band tone="field" as="div">
        <h2 id="failure-h" className="methodology__failure-h" tabIndex={-1}>
          {block.heading}
        </h2>
        <dl className="methodology__defs">
          {failure && (
            <div className="methodology__def methodology__def--fail">
              <dt>Liquidity failure</dt>
              <dd>
                <Figured paragraph={failure} />
              </dd>
            </div>
          )}
          {insolvency && (
            <div className="methodology__def methodology__def--insolvency">
              <dt>Insolvency</dt>
              <dd>
                <Figured paragraph={insolvency} />
              </dd>
            </div>
          )}
        </dl>
        {solvent && (
          <div className="methodology__solvent">
            {solventFigure && <FigureNum figure={solventFigure} size="poster" className="methodology__solvent-n" />}
            <p>
              <Figured paragraph={solvent} />
            </p>
          </div>
        )}
        {negligible && (
          <dl className="methodology__defs methodology__defs--minor">
            <div className="methodology__def">
              <dt>Negligible failure</dt>
              <dd>
                <Figured paragraph={negligible} />
              </dd>
            </div>
          </dl>
        )}
        {rest.length > 0 && <Statements paragraphs={rest} />}
      </Band>
    </section>
  );
}

/* ---------- topic bodies ---------- */

function DayBody({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const sequence = block.paragraphs.slice(0, 3);
  const rules = block.paragraphs.slice(3);
  return (
    <>
      <ol className="methodology__sequence" aria-label="Order of the business day">
        {sequence.map((p, i) => (
          <li key={i}>
            <p>
              <Figured paragraph={p} />
            </p>
          </li>
        ))}
      </ol>
      <h3 className="mb-h3">Deadlines</h3>
      <dl className="methodology__pairs">
        {meta.labels.deadlines.map((d) => (
          <div key={d.key}>
            <dt>{d.short}</dt>
            <dd>{d.long}</dd>
          </div>
        ))}
      </dl>
      {rules.length > 0 && (
        <div className="methodology__rules">
          {rules.map((p, i) => (
            <p key={i}>
              <Figured paragraph={p} />
            </p>
          ))}
        </div>
      )}
    </>
  );
}

type RegimeRow = { key: string; label: string } & Record<string, unknown>;

function RegimeTable({ table }: { table: MethodTable }) {
  const rows: RegimeRow[] = table.rows.map((r) => {
    const out: RegimeRow = { key: r.key, label: r.label };
    r.cells.forEach((c, i) => {
      out[`c${i}`] = c;
    });
    return out;
  });
  const columns: Column<RegimeRow>[] = [
    { key: "label", header: "Regime" },
    ...table.columns.map((header, i): Column<RegimeRow> => {
      const ratio = table.rows.some((r) => {
        const c = r.cells[i];
        return isFigure(c) && c.unit === "ratio";
      });
      return {
        key: `c${i}`,
        header,
        align: "right",
        num: ratio ? { digits: 1, suffix: "x" } : undefined,
      };
    }),
  ];
  return (
    <DataTable
      caption="Funding terms under each regime"
      columns={columns}
      rows={rows}
      rowKey="key"
      note="Shares are of the overnight tranche rolled and of the uncommitted line available. The haircut applies to the Treasury repo pool."
    />
  );
}

function FundingBody({ block }: { block: MethodBlock }) {
  return (
    <>
      <Statements paragraphs={block.paragraphs} />
      {block.table && <RegimeTable table={block.table} />}
    </>
  );
}

function AssumptionsBody() {
  return (
    <>
      <p className="methodology__intro">
        Contract, funding, liquidation and credit terms are chosen, not estimated. Each choice below shapes when the fund misses a payment.
      </p>
      <table className="methodology__assume">
        <caption className="mb-visually-hidden">Assumptions and financial effects</caption>
        <thead>
          <tr>
            <th scope="col">Assumed</th>
            <th scope="col">Financial effect</th>
          </tr>
        </thead>
        <tbody>
          {ASSUMPTIONS.map((a) => (
            <tr key={a.key}>
              <th scope="row">{a.assumed}</th>
              <td>{a.matters}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

function policySlug(name: string): PolicyKey | undefined {
  return POLICIES.find((p) => p.label.toLowerCase() === name.toLowerCase())?.value;
}

function PoliciesBody({ block }: { block: MethodBlock }) {
  const defined: { term: string; slug: PolicyKey; rest: string; p: MethodParagraph }[] = [];
  const general: MethodParagraph[] = [];
  for (const p of block.paragraphs) {
    const split = splitTerm(p.text);
    const slug = split && policySlug(split.term);
    if (split && slug) defined.push({ term: split.term, slug, rest: split.rest, p });
    else general.push(p);
  }
  return (
    <>
      <dl className="methodology__pairs methodology__pairs--policies">
        {defined.map((d) => (
          <div key={d.slug}>
            <dt>
              <PolicyKeyMark policy={d.slug} line />
            </dt>
            <dd>
              <Figured paragraph={d.p} text={upperFirst(d.rest)} />
            </dd>
          </div>
        ))}
      </dl>
      {general.length > 0 && (
        <div className="methodology__rules">
          {general.map((p, i) => (
            <p key={i}>
              <Figured paragraph={p} />
            </p>
          ))}
        </div>
      )}
    </>
  );
}

function MeasurementBody({ block, level }: { block: MethodBlock; level: Figure | undefined }) {
  return (
    <>
      <Statements paragraphs={block.paragraphs} />
      <section id="uncertainty" className="methodology__sub" aria-labelledby="uncertainty-h">
        <h3 id="uncertainty-h" className="methodology__sub-h" tabIndex={-1}>
          An interval and a bound, from published results
        </h3>
        <Uncertainty level={level} />
      </section>
    </>
  );
}

function NotComputedBody({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const counted: { p: MethodParagraph; figure: Figure; rest: string }[] = [];
  const general: MethodParagraph[] = [];
  for (const p of block.paragraphs) {
    const parts = figuredParts(p.text);
    const head = parts[0];
    const figure = head?.kind === "figure" ? p.figures[head.value] : undefined;
    if (figure) counted.push({ p, figure, rest: p.text.slice(head.value.length + 2).trim() });
    else general.push(p);
  }
  return (
    <>
      {general.length > 0 && <Statements paragraphs={general} />}
      <p className="methodology__total">
        <FigureNum figure={meta.scale.notComputed} size="large" />
        <span>
          of <FigureNum figure={meta.scale.registerEntries} /> declared figures are not computed, for these reasons:
        </span>
      </p>
      <ul className="methodology__counts">
        {counted.map((c, i) => (
          <li key={i}>
            <FigureNum figure={c.figure} className="methodology__count-n" />
            <p>
              <Figured paragraph={c.p} text={upperFirst(c.rest)} />
            </p>
          </li>
        ))}
      </ul>
    </>
  );
}

function CheckingBody({ block, repository }: { block: MethodBlock; repository: string }) {
  const p = block.paragraphs;
  if (p.length !== 5) return <Statements paragraphs={p} />;
  const levels = [
    { ...CHECK_LEVELS[0], paragraphs: [p[0]] },
    { ...CHECK_LEVELS[1], paragraphs: [p[1], p[2]] },
    { ...CHECK_LEVELS[2], paragraphs: [p[3]] },
  ];
  return (
    <>
      <ol className="methodology__levels" aria-label="Three levels of checking">
        {levels.map((lv) => {
          const [first, ...more] = lv.paragraphs;
          const split = splitTerm(first.text);
          const term = split?.term ?? (lv.key === "full" ? "Complete recomputation" : "");
          const performed = lv.status === "Performed";
          return (
            <li key={lv.key} className={`methodology__level methodology__level--${lv.key}`}>
              <div className="methodology__level-head">
                <h3 className="methodology__level-term">{term}</h3>
                <span className={performed ? "methodology__level-status" : "methodology__level-status methodology__level-status--not"}>{lv.status}</span>
              </div>
              <p className="methodology__level-covers">
                <span className="methodology__level-label">Covers</span> {lv.covers}
              </p>
              <div className="methodology__level-body">
                <p>
                  <Figured paragraph={first} text={split ? upperFirst(split.rest) : undefined} />
                </p>
                {more.map((m, i) => (
                  <p key={i}>
                    <Figured paragraph={m} />
                  </p>
                ))}
              </div>
            </li>
          );
        })}
      </ol>
      <p className="methodology__closing">
        <Figured paragraph={p[4]} />
      </p>
      <p className="methodology__repo">
        <a href={repository} rel="noopener">
          Public repository on GitHub
        </a>
      </p>
    </>
  );
}

function SourcesBody({ block }: { block: MethodBlock }) {
  const idBase = useId();
  return (
    <>
      <Statements paragraphs={block.paragraphs} />
      <ul className="methodology__sources">
        {(block.sources ?? []).map((s, i) => (
          <li key={s.key} className="methodology__source">
            <h3 id={`${idBase}-${i}`} className="methodology__source-h">
              {s.label}
            </h3>
            <dl className="methodology__source-facts">
              <div>
                <dt>Provider</dt>
                <dd>{s.provider}</dd>
              </div>
              <div>
                <dt>Used for</dt>
                <dd>{s.use}</dd>
              </div>
              <div>
                <dt>Citation</dt>
                <dd className="methodology__citation">{s.citation}</dd>
              </div>
              <div>
                <dt>Notice, reproduced as given</dt>
                <dd className="methodology__notice">{s.notice}</dd>
              </div>
            </dl>
            {s.pageUrl && (
              <a className="methodology__source-link" href={s.pageUrl} rel="noopener" aria-describedby={`${idBase}-${i}`}>
                {s.pageLabel ?? "Provider page"}
              </a>
            )}
            <a className="methodology__source-link" href={s.url} rel="noopener" aria-describedby={`${idBase}-${i}`}>
              {s.urlLabel}
            </a>
          </li>
        ))}
      </ul>
    </>
  );
}

/* ---------- page ---------- */

function Reference({ data, meta }: { data: MethodologyData; meta: MetaData }) {
  const { hash } = useLocation();
  const byKey = new Map(data.blocks.map((b) => [b.key, b]));
  const failure = byKey.get("failure");
  const level = findFigure(data.blocks, "measurement", "level");

  const ordered: string[] = [...TOPIC_ORDER.filter((k) => k === "assumptions" || byKey.has(k))];
  for (const b of data.blocks) if (b.key !== "failure" && !ordered.includes(b.key)) ordered.push(b.key);

  const topics: Topic[] = [];
  if (failure) topics.push({ id: "failure", label: INDEX_LABEL.failure });
  for (const k of ordered) {
    topics.push({ id: k, label: INDEX_LABEL[k] ?? byKey.get(k)?.heading ?? k });
    if (k === "measurement") topics.push({ id: "uncertainty", label: INDEX_LABEL.uncertainty });
  }

  // Arriving with a topic in the address: go there once the content exists.
  // Content above may still grow (the uncertainty example loads its own figures), so the
  // position is corrected a few times until the reader scrolls or presses a key.
  useEffect(() => {
    const id = hash.replace(/^#/, "");
    if (!id) return;
    let moved = false;
    const stop = () => {
      moved = true;
    };
    const events = ["wheel", "touchstart", "keydown", "pointerdown"] as const;
    events.forEach((e) => window.addEventListener(e, stop, { passive: true, once: true }));
    const go = () => {
      if (!moved) goToTopic(id);
    };
    const frame = window.requestAnimationFrame(go);
    const timers = [400, 1200].map((ms) => window.setTimeout(go, ms));
    return () => {
      window.cancelAnimationFrame(frame);
      timers.forEach((t) => window.clearTimeout(t));
      events.forEach((e) => window.removeEventListener(e, stop));
    };
    // only on first render of the loaded content
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const body = (key: string): ReactNode => {
    if (key === "assumptions") return <AssumptionsBody />;
    const block = byKey.get(key);
    if (!block) return null;
    switch (key) {
      case "day":
        return <DayBody block={block} meta={meta} />;
      case "funding":
        return <FundingBody block={block} />;
      case "policies":
        return <PoliciesBody block={block} />;
      case "measurement":
        return <MeasurementBody block={block} level={level} />;
      case "not_computed":
        return <NotComputedBody block={block} meta={meta} />;
      case "limitations":
        return <Statements paragraphs={block.paragraphs} leads={LIMITATION_LEADS} />;
      case "corrections":
        return <Statements paragraphs={block.paragraphs} leads={CORRECTION_LEADS} />;
      case "checking":
        return <CheckingBody block={block} repository={meta.repository} />;
      case "data_sources":
        return <SourcesBody block={block} />;
      default:
        return (
          <>
            <Statements paragraphs={block.paragraphs} />
            {block.table && <RegimeTable table={block.table} />}
          </>
        );
    }
  };

  const heading = (key: string) => (key === "assumptions" ? "What is assumed, and the financial effect" : (byKey.get(key)?.heading ?? ""));

  return (
    <>
      <Statement question={QUESTION} answer={<Answer data={data} meta={meta} />} />
      {failure && <FailureBand block={failure} />}
      <div className="methodology__reference">
        <TopicIndex topics={topics} />
        <div className="methodology__topics">
          {ordered.map((k) => (
            <Topic key={k} id={k} heading={heading(k)} wide={k === "measurement" || k === "assumptions" || k === "funding"}>
              {body(k)}
            </Topic>
          ))}
        </div>
      </div>
    </>
  );
}

export default function MethodologyView() {
  const methodology = useDataset<MethodologyData>("methodology");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="mb-page methodology">
      <DatasetGate state={methodology} shape="statement">
        {(data) => (
          <DatasetGate state={meta} shape="statement">
            {(m) => <Reference data={data} meta={m} />}
          </DatasetGate>
        )}
      </DatasetGate>
    </div>
  );
}
