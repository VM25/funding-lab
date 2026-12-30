/*
  Methodology: what is assumed, and how certain the figures are. An interactive reference, not
  an article: the question, then a topic switcher (the topic lives in the address hash) whose
  panels are compact visual explanations built from the methodology and meta records; the
  register of every declared figure closes the page.
*/
import { CaretDownIcon, CaretLeftIcon, CaretRightIcon } from "@phosphor-icons/react";
import { motion, useReducedMotion } from "motion/react";
import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import type { MethodBlock, MethodologyData } from "../../data/methodology";
import { DatasetGate, EASE_OUT, Num, Opening, Section } from "../../ui";
import { TOPIC_ALIAS, TOPIC_GROUPS, type TopicId } from "./copy";
import { blockFigure } from "./Figured";
import { Register } from "./Register";
import { CheckingTopic, SourcesTopic } from "./TopicsChecking";
import { CorrectionsTopic, LimitationsTopic, NotComputedTopic, UncertaintyTopic } from "./TopicsReliability";
import { AssumptionsTopic, DayTopic, FundTopic, FundingTopic, MarketTopic } from "./TopicsStated";
import { FailureTopic, PoliciesTopic } from "./TopicsTerms";
import "./methodology.css";

/* Published headings said in plain words where the published one names a step of the work. */
const PLAIN_HEADING: Partial<Record<TopicId, string>> = { corrections: "Corrections after the main results" };

const ASSUMPTIONS_HEADING = "What is assumed, and the financial effect";

function resolve(hash: string, ids: TopicId[]): TopicId | undefined {
  const raw = decodeURIComponent(hash.replace(/^#/, ""));
  if (!raw) return undefined;
  const id = (TOPIC_ALIAS[raw] ?? raw) as TopicId;
  return ids.includes(id) ? id : undefined;
}

/**
 * The open topic, kept in the address hash. A change of conditions rewrites the query and drops
 * the hash, so the hash is put back without leaving the topic.
 */
function useTopic(ids: TopicId[]) {
  const location = useLocation();
  const navigate = useNavigate();
  const [topic, setTopic] = useState<TopicId>(() => resolve(location.hash, ids) ?? ids[0]);

  useEffect(() => {
    const next = resolve(location.hash, ids);
    if (next) setTopic(next);
    else if (!location.hash && topic !== ids[0]) {
      navigate({ search: location.search, hash: `#${topic}` }, { replace: true, preventScrollReset: true });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.hash, location.search]);

  return topic;
}

function Reference({ data, meta }: { data: MethodologyData; meta: MetaData }) {
  const reduce = useReducedMotion();
  const { search } = useLocation();
  const navigate = useNavigate();
  const pickerId = useId();
  const panelRef = useRef<HTMLElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const pointer = useRef(false);
  const moved = useRef(false);

  const blocks = new Map<string, MethodBlock>(data.blocks.map((b) => [b.key, b]));
  const groups = TOPIC_GROUPS.map((g) => ({ ...g, topics: g.topics.filter((t) => !t.block || blocks.has(t.block)) })).filter((g) => g.topics.length > 0);
  const list = groups.flatMap((g) => g.topics);
  const ids = list.map((t) => t.id);
  const topic = useTopic(ids);
  const index = Math.max(0, ids.indexOf(topic));
  const current = list[index];
  const block = current?.block ? blocks.get(current.block) : undefined;
  const horizon = blockFigure(blocks.get("synthetic_fund"), "horizon");

  // After a chosen change of topic: bring the panel into view and move focus to its heading.
  useEffect(() => {
    pointer.current = false;
    if (!moved.current) return;
    moved.current = false;
    const panel = panelRef.current;
    if (panel) {
      const nav = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--nav-height")) || 64;
      if (panel.getBoundingClientRect().top < nav) panel.scrollIntoView({ block: "start" });
    }
    headingRef.current?.focus({ preventScroll: true });
  }, [topic]);

  const choose = useCallback(
    (id: TopicId) => {
      moved.current = true;
      navigate({ search, hash: `#${id}` }, { replace: true, preventScrollReset: true });
    },
    [navigate, search],
  );

  const linkProps = (id: TopicId) => ({
    to: { search, hash: `#${id}` },
    replace: true,
    preventScrollReset: true,
    onPointerDown: () => {
      pointer.current = true;
    },
    onClick: () => {
      moved.current = true;
    },
  });

  const heading = current?.id === "assumptions" ? ASSUMPTIONS_HEADING : ((current && PLAIN_HEADING[current.id]) ?? block?.heading ?? current?.label ?? "");

  let body: ReactNode = null;
  switch (current?.id) {
    case "failure":
      body = block && <FailureTopic block={block} />;
      break;
    case "policies":
      body = block && <PoliciesTopic block={block} />;
      break;
    case "fund":
      body = block && <FundTopic block={block} />;
      break;
    case "day":
      body = block && <DayTopic block={block} meta={meta} />;
      break;
    case "funding":
      body = block && <FundingTopic block={block} horizon={horizon} />;
      break;
    case "market":
      body = block && <MarketTopic block={block} />;
      break;
    case "assumptions":
      body = <AssumptionsTopic />;
      break;
    case "uncertainty":
      body = block && <UncertaintyTopic block={block} meta={meta} />;
      break;
    case "not-computed":
      body = block && <NotComputedTopic block={block} meta={meta} />;
      break;
    case "limitations":
      body = block && <LimitationsTopic block={block} />;
      break;
    case "corrections":
      body = block && <CorrectionsTopic block={block} />;
      break;
    case "checking":
      body = block && <CheckingTopic block={block} meta={meta} />;
      break;
    case "sources":
      body = block && <SourcesTopic block={block} />;
      break;
  }

  const prev = index > 0 ? list[index - 1] : undefined;
  const next = index < list.length - 1 ? list[index + 1] : undefined;
  // A topic opened by pointer eases in; one opened by keyboard appears at once.
  const animate = pointer.current && !reduce;

  return (
    <div
      className="methodology-ref"
      onKeyDown={() => {
        pointer.current = false;
      }}
    >
      <nav className="methodology-ref__nav" aria-label="Methodology topics">
        <div className="methodology-rail">
          {groups.map((g) => (
            <div key={g.name} className="methodology-rail__group">
              <p className="methodology-rail__name">{g.name}</p>
              <ul>
                {g.topics.map((t) => (
                  <li key={t.id}>
                    <Link className="methodology-rail__link" aria-current={t.id === topic ? "true" : undefined} {...linkProps(t.id)}>
                      {t.label}
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <div className="methodology-picker">
          <label className="mb-control-label" htmlFor={pickerId}>
            Topic
          </label>
          <div className="methodology-picker__row">
            <span className="mb-select methodology-picker__select">
              <span className="mb-select__box">
                <select id={pickerId} value={topic} onChange={(e) => choose(e.target.value as TopicId)}>
                {groups.map((g) => (
                  <optgroup key={g.name} label={g.name}>
                    {g.topics.map((t) => (
                      <option key={t.id} value={t.id}>
                        {t.label}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
                <CaretDownIcon className="mb-select__caret" size={14} weight="bold" aria-hidden />
              </span>
            </span>
          </div>
        </div>
      </nav>

      <section ref={panelRef} className="methodology-panel" aria-labelledby="methodology-panel-title">
        <motion.div
          key={topic}
          className="methodology-panel__inner"
          initial={animate ? { opacity: 0, transform: "translateY(6px)" } : false}
          animate={{ opacity: 1, transform: "translateY(0px)" }}
          transition={{ duration: 0.2, ease: EASE_OUT }}
        >
          <h2 id="methodology-panel-title" ref={headingRef} tabIndex={-1} className="methodology-panel__title">
            {heading}
          </h2>
          {body}
          <div className="methodology-turn">
            {prev ? (
              <Link className="mb-button mb-button--quiet methodology-turn__prev" {...linkProps(prev.id)}>
                <CaretLeftIcon size={16} weight="bold" aria-hidden />
                <span>
                  <span className="mb-visually-hidden">Previous topic: </span>
                  {prev.label}
                </span>
              </Link>
            ) : (
              <span />
            )}
            {next && (
              <Link className="mb-button mb-button--quiet methodology-turn__next" {...linkProps(next.id)}>
                <span>
                  <span className="mb-visually-hidden">Next topic: </span>
                  {next.label}
                </span>
                <CaretRightIcon size={16} weight="bold" aria-hidden />
              </Link>
            )}
          </div>
        </motion.div>
      </section>
    </div>
  );
}

function Page({ data, meta }: { data: MethodologyData; meta: MetaData }) {
  return (
    <>
      <Opening
        layout="stack"
        className="methodology-opening"
        title="What is assumed, and how certain?"
        lede={
          <>
            The definitions, stated terms and limits behind every figure, for one synthetic fund over <Num figure={meta.horizon} bare /> business days.
          </>
        }
        answer={<Reference data={data} meta={meta} />}
      />
      <Section
        layout="wide"
        id="register"
        title="Every declared figure, accounted for"
        reading="Every figure declared in advance is either reported or marked with a status and the reason."
      >
        <Register meta={meta} />
      </Section>
    </>
  );
}

export default function MethodologyView() {
  const methodology = useDataset<MethodologyData>("methodology");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="methodology">
      <DatasetGate state={methodology} shape="opening">
        {(data) => (
          <DatasetGate state={meta} shape="opening">
            {(m) => <Page data={data} meta={m} />}
          </DatasetGate>
        )}
      </DatasetGate>
    </div>
  );
}
