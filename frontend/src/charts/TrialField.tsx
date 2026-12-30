/*
  TrialField: a share of trials drawn as something countable. One small mark per modelled
  30-day outcome (or per `per` outcomes), drawn on canvas so 8,000 marks stay light. Marks are
  laid out in reading order with the failures first, so the ember run reads as the share at a
  glance:
    ember, filled        a missed payment or delivery
    ember ring           a negligible failure (less than USD 1 unpaid; still a failure)
    faint ember          up to the upper end of the 95% interval (the uncertainty, counted)
    bone                 every payment met through the 30 days
  With no failure observed, the field is all bone and the one-sided upper bound is drawn as
  bone rings. Not computed shows an outlined, unfilled field with the words "Not computed".

  import { TrialField, TrialFieldGroup } from "../../charts";

  <TrialField figure={cell.failure.contractual} negligible={cell.failure.numerical} />

  <TrialFieldGroup title="Failures in 8,000 trials, by policy" reading="..."
    items={[{ key: "waterfall", label: "Waterfall", policy: "waterfall", figure, negligible }]}
    selectedKey="waterfall" onSelect={(key) => ...} />

  TrialField props
    figure       share Figure with events and trials (status computed, no_failure_observed or
                 not_computed); contractual failure incidence
    negligible   optional Figure whose `events` are failures under USD 1 unpaid (part of figure)
    label        heading of a small multiple (a policy or contract term label)
    policy       policy key, for the line-and-marker glyph beside the label
    selected     emphasised (full ink label); others recede
    compact      small-multiple sizing (squarer field, smaller figure)
    per          trials per mark (default 1)
    showShare    the share as a large figure above the field (default true)
    onSelect     makes the field a toggle button (aria-pressed = selected)
    noun         what a mark is in words (default "trials")
    population   trials a weighted estimate stands for (the optimising policy's targeted
                 sample): the field draws the weighted share over that many marks and the
                 caption states the sample count

  TrialFieldGroup props
    title, reading, note      as ChartFrame
    items                     { key, label, policy?, figure, negligible?, population? }[]
    selectedKey, onSelect     emphasis and selection
    per                       trials per mark for every field
    columns                   fields per row at full width (default: one per item up to 5)

  At 375px a single field is squarer (more rows); a group stacks one field per row with a
  wide, short field each, so marks stay at least about 2px.
*/
import { useInView, useReducedMotion } from "motion/react";
import { IN_VIEW } from "../ui/Reveal";
import { useEffect, useRef } from "react";
import type { Figure } from "../data/core";
import { formatCount, formatOutOf, formatRange, formatValue } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { ChartFrame } from "./ChartFrame";
import { boundGloss, shareGloss } from "./gloss";
import { useWidth } from "./interaction";
import { PolicySwatch } from "./glyphs";

export type TrialFieldProps = {
  figure: Figure;
  negligible?: Figure;
  label?: string;
  policy?: string;
  selected?: boolean;
  compact?: boolean;
  per?: number;
  showShare?: boolean;
  onSelect?: () => void;
  noun?: string;
  /** Layout override: marks per row is chosen for this width-to-height ratio. */
  aspect?: number;
  /**
   * Trials a weighted estimate stands for (the optimising policy's targeted sample). The field
   * then draws the weighted share over this many marks and the caption states the sample.
   */
  population?: Figure;
};

type Counts = { total: number; solid: number; rings: number; faint: number; bound: number };

/** Smallest mark pitch in CSS pixels: a 2px square and a 1px gap. */
const MIN_CELL = 3;

/** A weighted estimate from a targeted sample: its events and trials are those of the sample. */
export function isWeighted(figure: Figure, population?: Figure): boolean {
  if (population?.value) return true;
  if (figure.status !== "computed" || figure.value === null || !figure.trials || figure.events === undefined) return false;
  return Math.abs(figure.events / figure.trials - figure.value) > 1e-9;
}

function counts(figure: Figure, negligible: Figure | undefined, per: number, population?: Figure): Counts | null {
  const weighted = isWeighted(figure, population);
  const trials = weighted ? (population?.value ?? 1000) : figure.trials;
  if (trials === undefined || trials === null || trials <= 0) return null;
  const total = Math.ceil(trials / per);
  const m = (n: number) => (n <= 0 ? 0 : Math.max(1, Math.round(n / per)));
  if (figure.status === "no_failure_observed") {
    const bound = figure.upper !== undefined ? m(figure.upper * trials) : 0;
    return { total, solid: 0, rings: 0, faint: 0, bound: Math.min(bound, total) };
  }
  const events = weighted ? (figure.value ?? 0) * trials : (figure.events ?? Math.round((figure.value ?? 0) * trials));
  const neg = weighted ? 0 : Math.min(events, negligible?.events ?? 0);
  const failing = m(events);
  const rings = neg > 0 ? Math.min(failing, m(neg)) : 0;
  const upper = figure.upper !== undefined ? m(figure.upper * trials) : failing;
  return { total, solid: failing - rings, rings, faint: Math.max(0, Math.min(total, upper) - failing), bound: 0 };
}

function cssColor(el: Element, name: string, fallback: string) {
  const v = getComputedStyle(el).getPropertyValue(name).trim();
  return v || fallback;
}

export function TrialField({
  figure,
  negligible,
  label,
  policy,
  selected = false,
  compact = false,
  per = 1,
  showShare = true,
  onSelect,
  noun = "trials",
  aspect: aspectIn,
  population,
}: TrialFieldProps) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const reduce = useReducedMotion() ?? false;
  const inView = useInView(wrap, IN_VIEW);
  const drawn = useRef(false);
  const c = counts(figure, negligible, per, population);
  const notComputed = figure.status === "not_computed" || (figure.status === "computed" && figure.value === null) || !c;

  const aspect = aspectIn ?? (compact ? 1.35 : width < 520 ? 1.3 : 2.6);
  const inset = 4;
  const dpr = typeof window === "undefined" ? 1 : Math.min(3, window.devicePixelRatio || 1);
  // A mark never shrinks below MIN_CELL: a narrow field grows taller instead, so every trial
  // stays a separate square with a clear gap around it.
  const byAspect = c ? Math.max(1, Math.ceil(Math.sqrt(c.total * aspect))) : 1;
  const widest = width > 0 ? Math.max(1, Math.floor((width - inset * 2) / MIN_CELL)) : byAspect;
  const cols = Math.min(byAspect, widest);
  const rows = c ? Math.ceil(c.total / cols) : 1;
  const rawCell = width > 0 ? (width - inset * 2) / cols : 0;
  // Small cells sit on whole device pixels so the gaps stay even.
  const cell = rawCell > 0 && rawCell < 6 ? Math.floor(rawCell * dpr) / dpr : rawCell;
  const height = Math.max(1, Math.round(rows * cell + inset * 2));

  useEffect(() => {
    const el = canvas.current;
    if (!el || !c || width <= 0 || notComputed) return;
    el.width = Math.round(width * dpr);
    el.height = Math.round(height * dpr);
    const g = el.getContext("2d");
    if (!g) return;
    const ember = cssColor(el, "--ember", "#e8895a");
    const ink = cssColor(el, "--ink", "#ede7de");
    const bg = cssColor(el, "--bg", "#1b1720");
    const snap = (v: number) => Math.round(v * dpr) / dpr;
    const size = cell >= 6 ? cell * 0.74 : Math.max(1 / dpr, snap(cell >= 4 ? cell * 0.74 : cell - 1));
    const off = cell >= 6 ? (cell - size) / 2 : Math.floor(((cell - size) / 2) * dpr) / dpr;
    const ringW = Math.max(0.8, size * 0.24);

    const paint = (upto: number) => {
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      for (let i = 0; i < upto; i += 1) {
        const x = inset + (i % cols) * cell + off;
        const y = inset + Math.floor(i / cols) * cell + off;
        if (i < c.solid) {
          g.globalAlpha = 1;
          g.fillStyle = ember;
          g.fillRect(x, y, size, size);
        } else if (i < c.solid + c.rings) {
          g.globalAlpha = 1;
          g.strokeStyle = ember;
          g.lineWidth = ringW;
          g.strokeRect(x + ringW / 2, y + ringW / 2, size - ringW, size - ringW);
        } else if (i < c.solid + c.rings + c.faint) {
          g.globalAlpha = 0.3;
          g.fillStyle = ember;
          g.fillRect(x, y, size, size);
        } else if (i < c.bound) {
          g.globalAlpha = 0.85;
          g.fillStyle = bg;
          g.fillRect(x, y, size, size);
          g.strokeStyle = ink;
          g.lineWidth = ringW;
          g.strokeRect(x + ringW / 2, y + ringW / 2, size - ringW, size - ringW);
        } else {
          g.globalAlpha = 0.2;
          g.fillStyle = ink;
          g.fillRect(x, y, size, size);
        }
      }
      g.globalAlpha = 1;
      // A rare outcome on a dense field gets a thin ember ring around it so it is found at a glance.
      const marked = c.solid + c.rings;
      if (upto >= marked && marked > 0 && marked / c.total < 0.02 && cell < 5) {
        const lastRow = Math.floor((marked - 1) / cols);
        const right = (lastRow > 0 ? cols : ((marked - 1) % cols) + 1) * cell;
        const pad = 2.5;
        g.strokeStyle = ember;
        g.lineWidth = 1;
        g.strokeRect(inset - pad, inset - pad, right - (cell - size) + pad * 2, (lastRow + 1) * cell - (cell - size) + pad * 2);
      }
    };

    if (reduce || drawn.current) {
      paint(c.total);
      return;
    }
    if (!inView) {
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      return;
    }
    // One-time count-in: marks fill in reading order over 650ms, failures first.
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / 650);
      const eased = 1 - (1 - t) ** 3;
      paint(Math.ceil(eased * c.total));
      if (t < 1) frame = requestAnimationFrame(tick);
      else drawn.current = true;
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [c?.total, c?.solid, c?.rings, c?.faint, c?.bound, cols, cell, height, width, dpr, reduce, inView, notComputed, inset]);

  const caption = <FieldCaption figure={figure} negligible={negligible} noun={noun} per={per} compact={compact} population={population} />;
  const fieldLabel = notComputed
    ? `${label ? `${label}: ` : ""}Not computed`
    : `${label ? `${label}: ` : ""}${figure.status === "no_failure_observed" ? `no failure observed in ${formatCount(figure.trials ?? 0)} ${noun}` : `${formatOutOf(figure.events ?? 0, figure.trials ?? 0)} ${noun} with a missed payment`}`;

  const body = (
    <>
      {label && (
        <span className="mbc-tf__label">
          {policy && <PolicySwatch policy={policy} muted={!selected} />}
          <span>{label}</span>
        </span>
      )}
      {showShare && !notComputed && (
        <span className="mbc-tf__share mb-figure" {...sourceAttrs(figure)}>
          {figure.status === "no_failure_observed" ? "0%" : formatValue(figure.value as number, figure.unit)}
        </span>
      )}
      <span ref={wrap} className="mbc-tf__field" role="img" aria-label={fieldLabel}>
        {notComputed ? (
          <span className="mbc-tf__none" style={{ minHeight: compact ? 120 : 160 }}>
            <span className="mbc-tf__none-word">Not computed</span>
            {figure.note && <span className="mbc-tf__none-note">{figure.note}</span>}
          </span>
        ) : (
          <canvas ref={canvas} style={{ width: width || "100%", height }} aria-hidden="true" />
        )}
      </span>
      {!notComputed && caption}
    </>
  );

  const cls = ["mbc-tf", compact ? "mbc-tf--compact" : "", selected ? "is-selected" : "", onSelect ? "is-selectable" : ""]
    .filter(Boolean)
    .join(" ");

  if (onSelect && !notComputed) {
    return (
      <button type="button" className={cls} aria-pressed={selected} onClick={onSelect}>
        {body}
      </button>
    );
  }
  return <div className={cls}>{body}</div>;
}

function FieldCaption({
  figure,
  negligible,
  noun,
  per,
  compact,
  population,
}: {
  figure: Figure;
  negligible?: Figure;
  noun: string;
  per: number;
  compact: boolean;
  population?: Figure;
}) {
  const trials = figure.trials ?? 0;
  const perNote = per > 1 ? <span className="mbc-tf__per">Each mark is {per} {noun}.</span> : null;
  if (isWeighted(figure, population)) {
    const total = population?.value ?? 1000;
    const sample = (
      <span className="mbc-tf__interval" {...sourceAttrs(figure, "count")}>
        Weighted from a targeted sample:{" "}
        {trials > 0 ? formatOutOf(figure.events ?? 0, trials) : formatCount(figure.events ?? 0)} sampled {noun} failed
      </span>
    );
    if (figure.status === "no_failure_observed") {
      return (
        <span className="mbc-tf__caption">
          <span className="mbc-tf__lead" {...sourceAttrs(figure, "count")}>
            No failure observed in a sample of {formatCount(trials)} {noun}
          </span>
          {figure.upper !== undefined && (
            <span className="mbc-tf__gloss" {...sourceAttrs(figure, "bound")}>
              Upper bound {formatValue(figure.upper, figure.unit)}: {boundGloss(figure.upper, noun)} (rings)
            </span>
          )}
        </span>
      );
    }
    return (
      <span className="mbc-tf__caption">
        <span className="mbc-tf__lead" {...sourceAttrs(figure, "gloss")}>
          About {formatCount(Math.round((figure.value ?? 0) * total))} in {formatCount(total)} {noun}, weighted estimate
        </span>
        {sample}
        {figure.lower !== undefined && figure.upper !== undefined && (
          <span className="mbc-tf__interval" {...sourceAttrs(figure, "interval")}>
            95% interval {formatRange(figure.lower, figure.upper, figure.unit)}
          </span>
        )}
        {perNote}
      </span>
    );
  }
  if (figure.status === "no_failure_observed") {
    return (
      <span className="mbc-tf__caption">
        <span className="mbc-tf__lead" {...sourceAttrs(figure, "count")}>
          No failure observed, {formatOutOf(0, trials)}
        </span>
        {figure.upper !== undefined && (
          <span className="mbc-tf__gloss" {...sourceAttrs(figure, "bound")}>
            Upper bound {formatValue(figure.upper, figure.unit)}: {boundGloss(figure.upper, noun)} (rings)
          </span>
        )}
        {perNote}
      </span>
    );
  }
  const events = figure.events ?? 0;
  const neg = negligible?.events ?? 0;
  return (
    <span className="mbc-tf__caption">
      <span className="mbc-tf__lead" {...sourceAttrs(figure, "count")}>
        {formatOutOf(events, trials)} {noun} {compact ? "failed" : "missed a payment or delivery"}
      </span>
      <span className="mbc-tf__gloss" {...sourceAttrs(figure, "gloss")}>
        {shareGloss(figure.value ?? 0, noun)}
      </span>
      {figure.lower !== undefined && figure.upper !== undefined && (
        <span className="mbc-tf__interval" {...sourceAttrs(figure, "interval")}>
          95% interval {formatRange(figure.lower, figure.upper, figure.unit)}
        </span>
      )}
      {negligible && neg > 0 && (
        <span className="mbc-tf__interval" {...sourceAttrs(negligible, "count")}>
          {neg === 1 ? "1 negligible failure" : `${neg} negligible failures`} (under USD 1 unpaid, ringed)
        </span>
      )}
      {perNote}
    </span>
  );
}

export type TrialFieldItem = {
  key: string;
  label: string;
  policy?: string;
  figure: Figure;
  negligible?: Figure;
  /** Trials a weighted estimate stands for (optimising policy). */
  population?: Figure;
};

type TrialFieldGroupProps = {
  title: string;
  reading: string;
  note?: string;
  items: TrialFieldItem[];
  selectedKey?: string;
  onSelect?: (key: string) => void;
  per?: number;
  columns?: number;
  level?: 2 | 3 | 4;
};

export function TrialFieldGroup({ title, reading, note, items, selectedKey, onSelect, per = 1, columns, level }: TrialFieldGroupProps) {
  const cols = columns ?? Math.min(5, items.length);
  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      height={200}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Case" },
          { key: "share", header: "Share of trials", align: "right", num: { interval: true } },
          { key: "count", header: "Failures", align: "right", num: { count: true } },
          { key: "neg", header: "Negligible failures", align: "right" },
        ],
        rows: items.map((it) => ({
          label: it.label,
          share: it.figure,
          count:
            it.figure.events !== undefined && it.figure.trials !== undefined ? (
              <span {...sourceAttrs(it.figure, "count")}>{formatOutOf(it.figure.events, it.figure.trials)}</span>
            ) : null,
          neg:
            it.negligible && it.negligible.events !== undefined ? (
              <span {...sourceAttrs(it.negligible, "count")}>{formatOutOf(it.negligible.events, it.negligible.trials ?? 0)}</span>
            ) : null,
        })),
      }}
    >
      {({ width }) => {
        const stacked = width < 560;
        const perRow = stacked ? 1 : width < 900 ? Math.min(cols, 3) : cols;
        return (
          <div className="mbc-tf-group" style={{ gridTemplateColumns: `repeat(${perRow}, minmax(0, 1fr))` }}>
            {items.map((it) => (
              <TrialField
                key={it.key}
                figure={it.figure}
                negligible={it.negligible}
                population={it.population}
                label={it.label}
                policy={it.policy}
                compact
                per={per}
                aspect={stacked ? 3.2 : undefined}
                selected={selectedKey === undefined ? true : selectedKey === it.key}
                onSelect={onSelect ? () => onSelect(it.key) : undefined}
              />
            ))}
          </div>
        );
      }}
    </ChartFrame>
  );
}
