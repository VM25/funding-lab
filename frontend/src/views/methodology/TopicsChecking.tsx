/*
  Checking: the three levels at which the published figures can be checked, drawn against the
  modelled outcomes behind the main results so the size of the sample-based check is visible; then the data sources
  with citations and third-party notices reproduced exactly as given.
*/
import { ArrowUpRightIcon, DownloadSimpleIcon } from "@phosphor-icons/react";
import { useId } from "react";
import type { MetaData } from "../../data/meta";
import type { MethodBlock } from "../../data/methodology";
import { LinkButton, sourceAttrs } from "../../ui";
import { CHECK_LEVELS, plainSentence } from "./copy";
import { FigureNum, Figured, Para, blockFigure, splitTerm, upperFirst } from "./Figured";

export function CheckingTopic({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const p = block.paragraphs;
  if (p.length !== 5) {
    return (
      <div className="methodology-stack">
        {p.map((x, i) => (
          <Para key={i} paragraph={x} className="methodology-line" />
        ))}
      </div>
    );
  }
  const sample = blockFigure(block, "trials");
  const runs = blockFigure(block, "runs");
  const share = sample?.value && runs?.value ? sample.value / runs.value : 0;
  const levels = [
    { ...CHECK_LEVELS[0], paragraphs: [p[0]] },
    { ...CHECK_LEVELS[1], paragraphs: [p[1], p[2]] },
    { ...CHECK_LEVELS[2], paragraphs: [p[3]] },
  ];
  return (
    <div className="methodology-stack">
      <ol className="methodology-levels">
        {levels.map((lv) => {
          const [first, ...more] = lv.paragraphs;
          const split = splitTerm(plainSentence(first.text));
          return (
            <li key={lv.key} className={`methodology-level methodology-level--${lv.key}`}>
              <div className="methodology-level__head">
                <h3 className="methodology-level__name">{split?.term ?? lv.name}</h3>
                <span className={lv.performed ? "methodology-level__status" : "methodology-level__status is-not"}>
                  {lv.performed ? "Performed" : "Not performed"}
                </span>
              </div>
              <div className="methodology-level__gauge" aria-hidden="true">
                <span className="methodology-level__base" />
                {lv.key === "sample" && runs && (
                  <span className="methodology-level__sliver" style={{ width: `max(3px, ${share * 100}%)` }} {...sourceAttrs(runs)} />
                )}
                {lv.key === "full" && <span className="methodology-level__whole" />}
              </div>
              <p className="methodology-level__covers">
                {lv.key === "rebuild" && "Nothing simulated again"}
                {lv.key === "sample" && sample && runs && (
                  <>
                    <FigureNum figure={sample} /> trials simulated again, against <FigureNum figure={runs} /> modelled 30-day outcomes
                  </>
                )}
                {lv.key === "full" && "Every trial and every search, not performed"}
              </p>
              <div className="methodology-level__body">
                <p>
                  <Figured paragraph={first} text={split ? upperFirst(split.rest) : undefined} />
                </p>
                {more.map((m, i) => (
                  <Para key={i} paragraph={m} />
                ))}
              </div>
            </li>
          );
        })}
      </ol>
      <p className="methodology-caption">The rule under each level spans every modelled outcome behind the main results; the sample-based check is the sliver in full ink.</p>
      <Para paragraph={p[4]} className="methodology-line" />
      <p>
        <LinkButton href={meta.repository}>
          Public repository
          <ArrowUpRightIcon size={16} weight="bold" aria-hidden />
        </LinkButton>
      </p>
    </div>
  );
}

export function SourcesTopic({ block }: { block: MethodBlock }) {
  const base = useId();
  return (
    <div className="methodology-stack">
      {block.paragraphs.map((p, i) => (
        <Para key={i} paragraph={p} className="methodology-line" />
      ))}
      <ul className="methodology-sources">
        {(block.sources ?? []).map((s, i) => (
          <li key={s.key} className="methodology-source" data-cites={`${s.source.file} :: ${s.source.field}`}>
            <div className="methodology-source__id">
              <h3 id={`${base}-${i}`} className="methodology-source__name">
                {s.label}
              </h3>
              <p className="methodology-source__provider">{s.provider}</p>
              <p className="methodology-source__use">
                <span className="methodology-source__key">Used for</span> {s.use}
              </p>
              <p className="methodology-source__links">
                {s.pageUrl && (
                  <a href={s.pageUrl} rel="noopener" aria-describedby={`${base}-${i}`}>
                    {s.pageLabel ?? "Provider page"}
                    <ArrowUpRightIcon size={14} weight="bold" aria-hidden />
                  </a>
                )}
                <a href={s.url} rel="noopener" aria-describedby={`${base}-${i}`}>
                  {s.urlLabel}
                  <DownloadSimpleIcon size={14} weight="bold" aria-hidden />
                </a>
              </p>
            </div>
            <dl className="methodology-source__text">
              <div>
                <dt>Citation</dt>
                <dd className="methodology-source__citation">{s.citation}</dd>
              </div>
              <div>
                <dt>Notice, reproduced as given</dt>
                <dd className="methodology-source__notice">{s.notice}</dd>
              </div>
            </dl>
          </li>
        ))}
      </ul>
    </div>
  );
}
