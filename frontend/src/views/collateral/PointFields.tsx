/*
  Local chart: funding points that fail on a flat market, as grouped small multiples, one per
  policy. Each funding point (one combination of the funding terms) is one square, laid out in
  reading order with the failures first:
    ember, filled    a missed payment or delivery within 30 business days
    ember ring       a negligible failure (under one US dollar unpaid; still a failure)
    quiet bone       every payment met
  Counting replaces a bar: the eye compares the ember runs across policies. Each multiple is a
  toggle that sets the shared policy. Built here because the kit's TrialField takes a share of
  trials, while these are exact counts of funding points.
*/
import { motion, useReducedMotion } from "motion/react";
import { PolicySwatch } from "../../charts";
import type { Figure } from "../../data/core";
import {
  EASE_OUT,
  formatCount,
  readableOneIn,
  sourceAttrs,
  type PolicyKey,
} from "../../ui";
import { val } from "./data";

export type PointRow = {
  key: string;
  label: string;
  policy?: PolicyKey;
  points: Figure;
  failing: Figure;
  numerical: Figure;
};

const COLS = 16;

function Field({ row, selected }: { row: PointRow; selected: boolean }) {
  const reduce = useReducedMotion();
  const total = Math.round(val(row.points));
  const fail = Math.round(val(row.failing));
  const rings = Math.min(fail, Math.round(val(row.numerical)));
  const solid = fail - rings;
  const rowsN = Math.max(1, Math.ceil(total / COLS));
  const cell = 10;
  const size = 7.4;
  const off = (cell - size) / 2;
  return (
    <svg
      className="collateral-points__svg"
      viewBox={`0 0 ${COLS * cell} ${rowsN * cell}`}
      preserveAspectRatio="xMinYMin meet"
      aria-hidden="true"
      focusable="false"
    >
      {Array.from({ length: total }, (_, i) => {
        const x = (i % COLS) * cell + off;
        const y = Math.floor(i / COLS) * cell + off;
        const cls =
          i < solid ? "is-fail" : i < solid + rings ? "is-ring" : "is-rest";
        if (cls === "is-rest")
          return (
            <rect
              key={i}
              className="collateral-points__m is-rest"
              x={x}
              y={y}
              width={size}
              height={size}
            />
          );
        return (
          <motion.rect
            key={i}
            className={`collateral-points__m ${cls}`}
            x={cls === "is-ring" ? x + 0.6 : x}
            y={cls === "is-ring" ? y + 0.6 : y}
            width={cls === "is-ring" ? size - 1.2 : size}
            height={cls === "is-ring" ? size - 1.2 : size}
            initial={reduce ? false : { opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true, amount: 0.3 }}
            transition={{
              duration: 0.24,
              delay: Math.min(0.6, i * 0.006),
              ease: EASE_OUT,
            }}
            data-selected={selected || undefined}
          />
        );
      })}
    </svg>
  );
}

type Props = {
  rows: PointRow[];
  selected?: PolicyKey;
  onSelect: (p: PolicyKey) => void;
};

export function PointFields({ rows, selected, onSelect }: Props) {
  return (
    <ul className="collateral-points">
      {rows.map((r) => {
        const isSel = r.policy === selected;
        const fail = val(r.failing);
        const total = val(r.points);
        const rings = val(r.numerical);
        const reading =
          fail <= 0
            ? "no funding point fails"
            : fail >= total
              ? "every funding point fails"
              : `about 1 in ${formatCount(readableOneIn(total / fail))} funding points`;
        return (
          <li
            key={r.key}
            className={
              isSel
                ? "collateral-points__item is-current"
                : "collateral-points__item"
            }
          >
            <button
              type="button"
              className="collateral-points__button"
              aria-pressed={isSel}
              onClick={() => r.policy && onSelect(r.policy)}
              disabled={!r.policy}
            >
              <span className="collateral-points__name">
                {r.policy && <PolicySwatch policy={r.policy} muted={!isSel} />}
                {r.label}
              </span>
              <span className="collateral-points__count">
                <span
                  className={
                    fail > 0
                      ? "mb-figure collateral-points__fig is-ember"
                      : "mb-figure collateral-points__fig"
                  }
                  {...sourceAttrs(r.failing)}
                >
                  {formatCount(fail)}
                </span>{" "}
                <span className="collateral-points__of">
                  of{" "}
                  <span className="mb-figure" {...sourceAttrs(r.points)}>
                    {formatCount(total)}
                  </span>
                </span>
              </span>
              <span
                className="collateral-points__gloss"
                {...sourceAttrs(r.failing, "gloss")}
              >
                {reading}
              </span>
              {rings > 0 && (
                <span
                  className="collateral-points__neg"
                  {...sourceAttrs(r.numerical)}
                >
                  {formatCount(rings)}{" "}
                  {rings === 1 ? "negligible failure" : "negligible failures"}{" "}
                  (rings)
                </span>
              )}
              <Field row={r} selected={isSel} />
            </button>
          </li>
        );
      })}
    </ul>
  );
}
