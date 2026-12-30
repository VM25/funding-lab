/*
  Local chart: collateral pledged at the opening close against the cover each counterparty
  requires. For each counterparty, on its own USD scale:
    pledged          market value posted, hatched (pledged is never shown by colour alone)
    counted          the value after the lender's haircut or the dealer's valuation, solid bone
    required         a full-height ink rule across both bars, labelled in words
  When the counted value falls short of the requirement the bar and the words turn ember.
  The kit has no coverage gauge, so this is built here on the same tokens.
*/
import type { Figure } from "../../data/core";
import { Num } from "../../ui";
import { val } from "./data";

export type CoverageGroup = {
  key: string;
  name: string;
  /** Pledged parts, market value. */
  pledged: { key: string; label: string; figure: Figure }[];
  counted: Figure;
  countedLabel: string;
  required: Figure;
  requiredLabel: string;
};

function pct(v: number, max: number) {
  return `${Math.max(0, Math.min(100, (v / max) * 100))}%`;
}

export function Coverage({ group }: { group: CoverageGroup }) {
  const pledgedTotal = group.pledged.reduce((s, p) => s + val(p.figure), 0);
  const max =
    Math.max(pledgedTotal, val(group.counted), val(group.required), 1e-9) *
    1.06;
  const short = val(group.counted) < val(group.required);
  const reqPos = (val(group.required) / max) * 100;
  const visible = group.pledged.filter(
    (p) => val(p.figure) > 0 || group.pledged.length === 1,
  );

  return (
    <figure
      className={short ? "collateral-cover is-short" : "collateral-cover"}
    >
      <figcaption className="collateral-cover__name">{group.name}</figcaption>
      <dl className="collateral-cover__rows">
        <div className="collateral-cover__row">
          <dt>Pledged, market value</dt>
          <dd className="collateral-cover__values">
            {visible.map((p, i) => (
              <span key={p.key}>
                {i > 0 && ", "}
                {visible.length > 1 && (
                  <span className="collateral-cover__part">{p.label} </span>
                )}
                <Num figure={p.figure} />
              </span>
            ))}
          </dd>
        </div>
        <div className="collateral-cover__row">
          <dt>{group.countedLabel}</dt>
          <dd className="collateral-cover__values">
            <Num figure={group.counted} />
          </dd>
        </div>
        <div className="collateral-cover__row">
          <dt>{group.requiredLabel}</dt>
          <dd className="collateral-cover__values">
            <Num figure={group.required} />
          </dd>
        </div>
      </dl>
      <div className="collateral-cover__plot" aria-hidden="true">
        <div className="collateral-cover__bar">
          {group.pledged.map((p, i) => (
            <span
              key={p.key}
              className={
                i === 0
                  ? "collateral-cover__pledged"
                  : "collateral-cover__pledged is-second"
              }
              style={{ width: pct(val(p.figure), max) }}
            />
          ))}
        </div>
        <div className="collateral-cover__bar">
          <span
            className="collateral-cover__counted"
            style={{ width: pct(val(group.counted), max) }}
          />
        </div>
        <span
          className="collateral-cover__rule"
          style={{ left: `${reqPos}%` }}
        />
        <span
          className={
            reqPos > 62
              ? "collateral-cover__rulelabel is-end"
              : "collateral-cover__rulelabel"
          }
          style={{ left: `${reqPos}%` }}
        >
          {short ? "Short of the requirement" : "Required"}
        </span>
      </div>
      <p className="collateral-cover__verdict">
        {short
          ? "Counted value falls short of the requirement."
          : "Counted value covers the requirement."}
      </p>
    </figure>
  );
}
