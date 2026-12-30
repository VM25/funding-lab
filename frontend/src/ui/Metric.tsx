/*
  Metric: one key figure, never boxed. A plain-words label, the figure large, a plain-language
  reading, the exact count and 95% interval in small text, and an optional comparison.

  <Metric label="Payment missed within 30 days" figure={cell.failure.contractual} />
  <Metric label="..." figure={fig} tally />                    adds a countable field (per 1,000)
  <Metric label="..." figure={fig} tally={100} />              per 100
  <Metric label="Lowest headroom, 1 trial in 20" figure={q05} gloss="1 trial in 20 ends lower" />
  <Metric label="..." figure={fig} compare={<Comparison items={...} />} />
  <Metric size="lead" ... />                                   the one lead figure of a view

  Props
    label     plain words naming what is measured (required)
    figure    the Figure (required)
    gloss     plain reading; default computed for a share (ui/gloss.ts); false to omit; a string
              for other units (it still carries data-part "gloss")
    detail    show the count and the 95% interval when the figure has them (default true)
    tone      "auto" (default: ember for a share with failures or a negative amount) | "stress"
              | "liquid" | "plain"
    size      "standard" (default) | "lead"
    tally     false (default) | true (per 1,000) | 100 | 1000
    visual    a ReactNode in place of the Tally (a chart-kit TrialField, say)
    compare   a ReactNode under the figure, usually <Comparison />
    note      a short line under everything
    noneText  words when no event was observed, for a measure whose event is not a failure
              (default "No failure observed"): noneText="No insolvency observed"
    digits, suffix, signed   formatting overrides passed to format.ts

  Status handling: "No failure observed" (or noneText; with trial count and one-sided upper bound),
  "Not computed" (outlined, with the reason from figure.note when present), "Not applicable",
  "No settled result". Figures are never typed in: pass the dataset Figure.

  <Comparison items={[{ label: "Waterfall", figure, current: true }, ...]} />
    a quiet list of the same measure elsewhere; the current item in full ink.
*/
import type { ReactNode } from "react";
import type { Figure } from "../data/core";
import { formatOutOf, formatRange, formatValue, type FormatOptions } from "./format";
import { glossShare } from "./gloss";
import { STATUS_TEXT, figureText, sourceAttrs } from "./Num";
import { Tally } from "./Tally";

type Tone = "auto" | "stress" | "liquid" | "plain";

type MetricProps = FormatOptions & {
  label: ReactNode;
  figure: Figure;
  gloss?: string | false;
  detail?: boolean;
  tone?: Tone;
  size?: "standard" | "lead";
  tally?: boolean | 100 | 1000;
  visual?: ReactNode;
  compare?: ReactNode;
  note?: ReactNode;
  /** Words when no event was observed, naming the event (default "No failure observed"). */
  noneText?: string;
  className?: string;
};

const isShare = (f: Figure) => f.unit === "share" || f.unit === "rate";

function resolveTone(tone: Tone, figure: Figure): Exclude<Tone, "auto"> {
  if (tone !== "auto") return tone;
  if (figure.status !== "computed" || figure.value === null) return "plain";
  if (isShare(figure) && figure.value > 0) return "stress";
  if (figure.unit === "usd_m" && figure.value < 0) return "stress";
  return "plain";
}

export function Metric({
  label,
  figure,
  gloss,
  detail = true,
  tone = "auto",
  size = "standard",
  tally = false,
  visual,
  compare,
  note,
  noneText,
  className,
  ...fmt
}: MetricProps) {
  const resolved = resolveTone(tone, figure);
  const cls = ["mb-metric", `mb-metric--${size}`, `mb-metric--${resolved}`, className].filter(Boolean).join(" ");
  const reading = gloss === false ? undefined : (gloss ?? (isShare(figure) ? glossShare(figure) : undefined));
  const per = tally === true ? 1000 : tally === false ? undefined : tally;

  const notComputed = figure.status === "not_computed" || (figure.status === "computed" && figure.value === null);
  const words = figure.status === "no_failure_observed" || figure.status === "not_applicable" || figure.status === "unconverged";

  let head: ReactNode;
  if (notComputed) {
    head = (
      <span className="mb-metric__none" {...sourceAttrs(figure)}>
        {STATUS_TEXT.not_computed}
      </span>
    );
  } else if (words) {
    head = (
      <span className="mb-metric__words" {...sourceAttrs(figure)}>
        {figure.status === "no_failure_observed" && noneText ? noneText : STATUS_TEXT[figure.status as keyof typeof STATUS_TEXT]}
      </span>
    );
  } else {
    head = (
      <span className="mb-metric__figure mb-figure" {...sourceAttrs(figure)} aria-label={figureText(figure, fmt)}>
        {formatValue(figure.value as number, figure.unit, fmt)}
      </span>
    );
  }

  const hasCount = figure.events !== undefined && figure.trials !== undefined;
  const hasInterval = figure.status === "computed" && figure.lower !== undefined && figure.upper !== undefined;
  const hasBound = figure.status === "no_failure_observed" && figure.upper !== undefined;
  const showDetail = detail && !notComputed && (hasCount || hasInterval || hasBound);

  return (
    <div className={cls}>
      <p className="mb-metric__label">{label}</p>
      <p className="mb-metric__head">{head}</p>
      {reading && !notComputed && (
        <p className="mb-metric__gloss" {...sourceAttrs(figure, "gloss")}>
          {reading}
        </p>
      )}
      {notComputed && figure.note && <p className="mb-metric__why">{figure.note}</p>}
      {showDetail && (
        <p className="mb-metric__detail">
          {hasCount && (
            <span className="mb-figure" {...sourceAttrs(figure, "count")}>
              {formatOutOf(figure.events as number, figure.trials as number)}
              <span className="mb-metric__unit"> trials</span>
            </span>
          )}
          {hasInterval && (
            <span {...sourceAttrs(figure, "interval")}>
              <span className="mb-metric__unit">95% interval </span>
              <span className="mb-figure">{formatRange(figure.lower as number, figure.upper as number, figure.unit, fmt)}</span>
            </span>
          )}
          {hasBound && (
            <span {...sourceAttrs(figure, "bound")}>
              <span className="mb-metric__unit">upper bound </span>
              <span className="mb-figure">{formatValue(figure.upper as number, figure.unit, fmt)}</span>
            </span>
          )}
        </p>
      )}
      {visual ?? (per && !notComputed && <Tally figure={figure} per={per} caption={size === "lead"} />)}
      {compare && <div className="mb-metric__compare">{compare}</div>}
      {note && <p className="mb-metric__note">{note}</p>}
    </div>
  );
}

export type ComparisonItem = {
  label: ReactNode;
  figure: Figure;
  current?: boolean;
  /** Stable key; defaults to the figure's source field. */
  id?: string;
};

/** The same measure under other conditions, as a quiet list; the current item in full ink. */
export function Comparison({ items, title, ...fmt }: FormatOptions & { items: ComparisonItem[]; title?: ReactNode }) {
  return (
    <div className="mb-compare">
      {title && <p className="mb-compare__title">{title}</p>}
      <ul>
        {items.map((item) => {
          const f = item.figure;
          const words = f.status !== "computed" || f.value === null;
          return (
            <li key={item.id ?? `${f.source.file}#${f.source.field}`} className={item.current ? "is-current" : undefined} aria-current={item.current || undefined}>
              <span className="mb-compare__label">{item.label}</span>
              <span className={words ? "mb-compare__words" : "mb-compare__value mb-figure"} {...sourceAttrs(f)}>
                {words ? figureText(f) : formatValue(f.value as number, f.unit, fmt)}
              </span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
