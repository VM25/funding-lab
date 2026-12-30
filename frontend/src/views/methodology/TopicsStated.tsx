/*
  Stated terms: the synthetic fund, the business day, funding and margin, the market and dealer
  default, and the table of what each assumption does to the results.
*/
import type { CSSProperties } from "react";
import type { Figure } from "../../data/core";
import type { MetaData } from "../../data/meta";
import type { MethodBlock, MethodParagraph, MethodTable } from "../../data/methodology";
import { DataTable, Disclosure, Note, Num, isFigure, type Column } from "../../ui";
import { ASSUMPTION_GROUPS, DAY_MOMENT_LABELS, FUNDING_FIGURE_LABEL, MARKET_FIGURE_LABEL, MARKET_LEADS } from "./copy";
import { FigureNum, Figured, Para, blockFigure } from "./Figured";

/* ---------- Shared: a row of labelled figures, never boxed ---------- */

function FigureRow({ items }: { items: { key: string; label: string; figure: Figure }[] }) {
  return (
    <dl className="methodology-figures">
      {items.map((it) => (
        <div key={it.key}>
          <dt>{it.label}</dt>
          <dd>
            <FigureNum figure={it.figure} size="large" />
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** Figures of a block in the order of a label map, skipping any that are missing. */
function labelled(block: MethodBlock, labels: Record<string, string>) {
  return Object.entries(labels)
    .map(([key, label]) => ({ key, label, figure: blockFigure(block, key) }))
    .filter((x): x is { key: string; label: string; figure: Figure } => x.figure !== undefined);
}

/* ---------- Synthetic fund ---------- */

type Line = { key: string; label: string; figure: Figure; free?: boolean };

function Account({ title, lines, total }: { title: string; lines: Line[]; total: number }) {
  const rows = lines.map((l) => `minmax(2.75rem, ${Math.max(1, l.figure.value ?? 0)}fr)`).join(" ");
  return (
    <div className="methodology-account">
      <p className="methodology-account__title">{title}</p>
      <div className="methodology-account__stack" style={{ gridTemplateRows: rows, "--account-total": total } as CSSProperties}>
        {lines.map((l) => (
          <div key={l.key} className={l.free ? "methodology-account__line is-free" : "methodology-account__line"}>
            <span className="methodology-account__bar" aria-hidden="true" />
            <span className="methodology-account__label">
              <span>{l.label}</span> <FigureNum figure={l.figure} />
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function NumberLine({ title, points, current }: { title: string; points: Figure[]; current?: Figure }) {
  const values = points.map((p) => p.value ?? 0);
  const max = Math.max(...values) * 1.1;
  return (
    <div className="methodology-numberline">
      <p className="methodology-numberline__title">{title}</p>
      <div className="methodology-numberline__track">
        {points.map((p, i) => {
          const on = current !== undefined && p.value === current.value;
          return (
            <span
              key={`${p.source.field}-${i}`}
              className={on ? "methodology-numberline__point is-on" : "methodology-numberline__point"}
              style={{ left: `${((p.value ?? 0) / max) * 100}%` }}
            >
              <span className="methodology-numberline__mark" aria-hidden="true" />
              <FigureNum figure={p} className="methodology-numberline__value" />
            </span>
          );
        })}
      </div>
    </div>
  );
}

export function FundTopic({ block }: { block: MethodBlock }) {
  const f = (name: string) => blockFigure(block, name);
  const [p0, p1, p2, p3, p4] = block.paragraphs;
  const treasuries = f("treasuries");
  const equity = f("equity");
  const cash = f("cash");
  const repo = f("repo");
  const nav = f("nav");
  const leverage = f("leverage");
  const horizon = f("horizon");
  const holds: Line[] = [];
  if (treasuries) holds.push({ key: "t", label: "Treasury notes", figure: treasuries });
  if (equity) holds.push({ key: "e", label: "Equity portfolio", figure: equity });
  if (cash) holds.push({ key: "c", label: "Free cash", figure: cash, free: true });
  const funded: Line[] = [];
  if (repo) funded.push({ key: "r", label: "Repo borrowing", figure: repo });
  if (nav) funded.push({ key: "n", label: "Net asset value", figure: nav });
  const sum = (ls: Line[]) => ls.reduce((s, l) => s + (l.figure.value ?? 0), 0);
  const leverages = ["lev24", "lev44", "lev64"].map(f).filter((x): x is Figure => !!x);
  const cashes = ["cash5", "cash20"].map(f).filter((x): x is Figure => !!x);

  return (
    <div className="methodology-stack">
      <div className="methodology-fund">
        <figure className="methodology-fund__sheet">
          <div className="methodology-fund__accounts">
            <Account title="Holds" lines={holds} total={sum(holds)} />
            <Account title="Financed by" lines={funded} total={sum(funded)} />
          </div>
          <figcaption className="methodology-caption">Opening balance sheet, USD millions, drawn to scale. Free cash is the only line in the cash colour.</figcaption>
        </figure>
        <div className="methodology-fund__copy">
          {(leverage || horizon) && (
            <FigureRow
              items={[
                ...(leverage ? [{ key: "lev", label: "Balance-sheet leverage", figure: leverage }] : []),
                ...(horizon ? [{ key: "hor", label: "Horizon of every result", figure: horizon }] : []),
              ]}
            />
          )}
          {p0 && <Para paragraph={p0} className="methodology-line" />}
          {p1 && <Para paragraph={p1} className="methodology-line" />}
          {p2 && <Para paragraph={p2} className="methodology-line" />}
        </div>
      </div>
      {p3 && (
        <Note lead="Why synthetic">
          <Figured paragraph={p3} />
        </Note>
      )}
      {p4 && (leverages.length > 0 || cashes.length > 0) && (
        <div className="methodology-configs">
          <h3 className="methodology-h3">Other configurations</h3>
          <div className="methodology-configs__lines">
            {leverage && leverages.length > 0 && <NumberLine title="Leverage" points={[leverage, ...leverages]} current={leverage} />}
            {cash && cashes.length > 0 && (
              <NumberLine title="Opening free cash, USD millions" points={[cashes[0], cash, ...cashes.slice(1)]} current={cash} />
            )}
          </div>
          <Para paragraph={p4} className="methodology-line" />
          <p className="methodology-caption">The reference value in full ink.</p>
        </div>
      )}
    </div>
  );
}

/* ---------- Business day ---------- */

type Moment = { minutes: number; time: string; text: string; paragraph: MethodParagraph; label?: string; deadline?: boolean };

const TIME = /\b(\d{1,2}):(\d{2})\b/;

function momentsOf(block: MethodBlock, meta: MetaData): Moment[] {
  const out: Moment[] = [];
  for (const p of block.paragraphs) {
    const sentences = p.text.split(/(?<=\.)\s+/);
    for (const s of sentences) {
      const m = s.match(TIME);
      if (!m) continue;
      out.push({ minutes: Number(m[1]) * 60 + Number(m[2]), time: `${m[1]}:${m[2]}`, text: s, paragraph: p });
    }
  }
  out.sort((a, b) => a.minutes - b.minutes);
  const plain: Moment[] = [];
  for (const m of out) {
    const due = meta.labels.deadlines.find((d) => d.long.match(TIME)?.[0] === m.time);
    if (due) {
      m.label = due.short;
      m.deadline = true;
    } else plain.push(m);
  }
  if (plain.length === DAY_MOMENT_LABELS.length) plain.forEach((m, i) => (m.label = DAY_MOMENT_LABELS[i]));
  return out;
}

export function DayTopic({ block, meta }: { block: MethodBlock; meta: MetaData }) {
  const moments = momentsOf(block, meta);
  const timed = new Set(moments.map((m) => m.paragraph));
  const rules = block.paragraphs.filter((p) => !timed.has(p));
  const leads = rules.length === 2 ? ["Settled resources only", "In full, in order"] : undefined;
  return (
    <div className="methodology-day">
      <ol className="methodology-ladder" aria-label="Order of one business day">
        {moments.map((m, i) => {
          const gap = i === 0 ? 0 : Math.min(4, Math.max(0.5, ((m.minutes - moments[i - 1].minutes) / 60) * 0.9));
          return (
            <li key={`${m.time}-${i}`} className={m.deadline ? "methodology-ladder__row is-due" : "methodology-ladder__row"} style={{ "--gap": `${gap}rem` } as CSSProperties}>
              <span className="methodology-ladder__time mb-figure">{m.time}</span>
              <span className="methodology-ladder__mark" aria-hidden="true" />
              <span className="methodology-ladder__body">
                <span className="methodology-ladder__label">
                  {m.label}
                  {m.deadline && <span className="mb-visually-hidden">, a deadline</span>}
                </span>
                <span className="methodology-ladder__text">
                  <Figured paragraph={m.paragraph} text={m.text} />
                </span>
              </span>
            </li>
          );
        })}
      </ol>
      <div className="methodology-day__rules">
        <p className="methodology-caption">Filled squares are deadlines; rings are moments of the day. Spacing follows the clock.</p>
        {rules.map((p, i) => (
          <Note key={i} lead={leads?.[i]}>
            <Figured paragraph={p} />
          </Note>
        ))}
      </div>
    </div>
  );
}

/* ---------- Funding and margin ---------- */

function RepoTimeline({ block, horizon }: { block: MethodBlock; horizon: Figure | undefined }) {
  const overnight = blockFigure(block, "overnight");
  const term = blockFigure(block, "term");
  const day1 = blockFigure(block, "day1");
  const day2 = blockFigure(block, "day2");
  const onset = blockFigure(block, "onset");
  const h = horizon?.value;
  if (!h || !overnight || !term) return null;
  const pct = (d: number) => `${Math.min(100, (d / h) * 100)}%`;
  const ticks: number[] = [];
  for (let d = 0; d <= h; d += 10) ticks.push(d);
  const rows: { key: string; label: string; amount: Figure; end: Figure | undefined; daily?: boolean }[] = [
    { key: "on", label: "Overnight tranche, renewed each morning at the lender's choice", amount: overnight, end: horizon, daily: true },
    ...(day1 ? [{ key: "t1", label: "Committed term tranche, matures on day", amount: term, end: day1 }] : []),
    ...(day2 ? [{ key: "t2", label: "Committed term tranche, matures on day", amount: term, end: day2 }] : []),
  ];
  const onsetAt = onset?.value != null ? pct(onset.value) : undefined;
  return (
    <figure className="methodology-repo">
      <div className="methodology-plot" style={{ "--days": h } as CSSProperties}>
        {onset && onsetAt && (
          <div className="methodology-plot__row methodology-plot__row--head">
            <span />
            <div className="methodology-plot__lane">
              <span className="methodology-repo__onset-label" style={{ left: onsetAt }}>
                Funding stress starts, day <Num figure={onset} bare />
              </span>
            </div>
          </div>
        )}
        {rows.map((r) => (
          <div key={r.key} className="methodology-plot__row">
            <p className="methodology-plot__label">
              <FigureNum figure={r.amount} />{" "}
              <span>
                {r.label}
                {r.key !== "on" && r.end && (
                  <>
                    {" "}
                    <Num figure={r.end} bare />
                  </>
                )}
              </span>
            </p>
            <div className="methodology-plot__lane">
              <span className={r.daily ? "methodology-repo__bar is-daily" : "methodology-repo__bar"} style={{ width: pct(r.end?.value ?? h) }} aria-hidden="true" />
              {onsetAt && <span className="methodology-repo__onset" style={{ left: onsetAt }} aria-hidden="true" />}
            </div>
          </div>
        ))}
        <div className="methodology-plot__row">
          <span className="methodology-plot__axis-title">Business day</span>
          <div className="methodology-plot__axis" aria-hidden="true">
            {ticks.map((t) => (
              <span key={t} className="mb-figure" style={{ left: pct(t) }}>
                {t}
              </span>
            ))}
          </div>
        </div>
      </div>
      <figcaption className="methodology-caption">Repo financing across the horizon. Each break in the overnight bar is one renewal by the lender.</figcaption>
    </figure>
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
      return { key: `c${i}`, header, align: "right", num: ratio ? { digits: 1, suffix: "x" } : undefined };
    }),
  ];
  return (
    <DataTable
      caption="Funding terms under each lender regime"
      columns={columns}
      rows={rows}
      rowKey="key"
      note="Shares are of the overnight tranche rolled and of the uncommitted line available. The haircut applies to the Treasury repo pool."
    />
  );
}

export function FundingTopic({ block, horizon }: { block: MethodBlock; horizon: Figure | undefined }) {
  return (
    <div className="methodology-stack">
      <RepoTimeline block={block} horizon={horizon} />
      <FigureRow items={labelled(block, FUNDING_FIGURE_LABEL)} />
      {block.table && <RegimeTable table={block.table} />}
      <Disclosure summary="The terms in full">
        <div className="methodology-prose">
          {block.paragraphs.map((p, i) => (
            <Para key={i} paragraph={p} />
          ))}
        </div>
      </Disclosure>
    </div>
  );
}

/* ---------- Market and dealer default ---------- */

const MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];

function monthValue(text: string): number | undefined {
  const [m, y] = text.trim().split(/\s+/);
  const i = MONTHS.indexOf(m.toLowerCase());
  const year = Number(y);
  if (i < 0 || !Number.isFinite(year)) return undefined;
  return year + i / 12;
}

type Window = { key: string; label: string; range: string; from: number; to: number; sample?: boolean };

function windowsOf(block: MethodBlock): Window[] {
  const out: Window[] = [];
  const text = block.paragraphs.map((p) => p.text).join(" ");
  const sample = text.match(/daily changes from (\w+ \d{4}) to (\w+ \d{4})/);
  if (sample) {
    const from = monthValue(sample[1]);
    const to = monthValue(sample[2]);
    if (from !== undefined && to !== undefined) out.push({ key: "sample", label: "Full sample", range: `${sample[1]} to ${sample[2]}`, from, to: to + 1 / 12, sample: true });
  }
  for (const m of text.matchAll(/([\w-]+) window from (\w+ \d{4}) to (\w+ \d{4})/g)) {
    const from = monthValue(m[2]);
    const to = monthValue(m[3]);
    if (from === undefined || to === undefined) continue;
    const name = m[1].charAt(0).toUpperCase() + m[1].slice(1);
    out.push({ key: m[1], label: `${name} window`, range: `${m[2]} to ${m[3]}`, from, to: to + 1 / 12 });
  }
  return out;
}

function MarketWindows({ block }: { block: MethodBlock }) {
  const windows = windowsOf(block);
  const sample = windows.find((w) => w.sample);
  if (!sample || windows.length < 2) return null;
  const lo = Math.floor(sample.from);
  const hi = Math.ceil(sample.to);
  const pos = (v: number) => `${((v - lo) / (hi - lo)) * 100}%`;
  const years: number[] = [];
  for (let y = lo; y <= hi; y += 1) years.push(y);
  return (
    <figure className="methodology-windows">
      <div className="methodology-plot">
        {windows.map((w) => (
          <div key={w.key} className="methodology-plot__row">
            <p className="methodology-plot__label">
              <span className="methodology-windows__name">{w.label}</span> <span className="methodology-windows__range">{w.range}</span>
            </p>
            <div className="methodology-plot__lane">
              <span
                className={w.sample ? "methodology-windows__band is-sample" : "methodology-windows__band"}
                style={{ left: pos(w.from), width: `calc(${pos(w.to)} - ${pos(w.from)})` }}
                aria-hidden="true"
              />
            </div>
          </div>
        ))}
        <div className="methodology-plot__row">
          <span className="methodology-plot__axis-title">Year</span>
          <div className="methodology-plot__axis" aria-hidden="true">
            {years.map((y, i) => (
              <span key={y} className="mb-figure" style={{ left: pos(y) }} data-minor={i % 2 === 1 || undefined}>
                {y}
              </span>
            ))}
          </div>
        </div>
      </div>
      <figcaption className="methodology-caption">Calendar windows from which the size and correlation of daily moves are estimated.</figcaption>
    </figure>
  );
}

export function MarketTopic({ block }: { block: MethodBlock }) {
  const leads = block.paragraphs.length === MARKET_LEADS.length ? MARKET_LEADS : undefined;
  return (
    <div className="methodology-stack">
      <MarketWindows block={block} />
      <FigureRow items={labelled(block, MARKET_FIGURE_LABEL)} />
      <dl className="methodology-terms">
        {block.paragraphs.map((p, i) => (
          <div key={i}>
            <dt>{leads?.[i] ?? ""}</dt>
            <dd>
              <Figured paragraph={p} />
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

/* ---------- Why each assumption matters ---------- */

export function AssumptionsTopic() {
  return (
    <div className="methodology-stack">
      <p className="methodology-line">Contract, funding, liquidation and credit terms are chosen, not estimated. Each choice shapes when the fund misses a payment.</p>
      {ASSUMPTION_GROUPS.map((g) => (
        <table key={g.name} className="methodology-assume">
          <caption className="methodology-assume__caption">{g.name}</caption>
          <thead>
            <tr>
              <th scope="col">Assumed</th>
              <th scope="col">Financial effect</th>
            </tr>
          </thead>
          <tbody>
            {g.rows.map((r) => (
              <tr key={r.key}>
                <th scope="row">{r.assumed}</th>
                <td>{r.matters}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ))}
    </div>
  );
}

