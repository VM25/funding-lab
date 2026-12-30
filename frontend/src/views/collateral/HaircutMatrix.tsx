/*
  Local chart: what one dollar of market value secures under each agreement, asset by asset.
  Each term is a ruler one US dollar long: the filled liquid part is what the lender advances
  (or what a dealer counts), the open, outlined part is the haircut kept back. A term an asset is
  not accepted for is an outlined, empty ruler with the words. The kit has no haircut ruler, so
  this is built here on the same tokens.

  At 768px and over the terms are rows and the assets columns (a semantic table). Under 768px
  each asset lists its own terms, so nothing scrolls sideways.
*/
import type { Figure } from "../../data/core";
import type { CollateralData } from "../../data/collateral";
import type { Regime } from "../../data/funding";
import { formatCount, sourceAttrs, Num, type FundingKey } from "../../ui";
import { ok } from "./data";

export type Term =
  | {
      key: string;
      label: string;
      kind: "haircut";
      figure: Figure | null;
      current?: boolean;
      group?: string;
    }
  | {
      key: string;
      label: string;
      kind: "valuation";
      figure: Figure | null;
      current?: boolean;
      group?: string;
    }
  | {
      key: string;
      label: string;
      kind: "words";
      words: string;
      current?: boolean;
      group?: string;
    };

type Asset = { key: string; label: string; terms: Term[] };

/** Builds the terms of every asset from the published eligibility and lender behaviours. */
export function buildAssets(
  eligibility: CollateralData["eligibility"],
  regimes: { slug: FundingKey | undefined; regime: Regime; name: string }[],
  current: FundingKey,
): Asset[] {
  return eligibility.map((e) => ({
    key: e.asset.key,
    label: e.asset.label,
    terms: [
      ...regimes.map((r): Term => ({
        key: `repo-${r.regime.key}`,
        group: "Repo and uncommitted borrowing",
        label: `${r.name} lending`,
        kind: "haircut",
        figure: e.repo && e.uncommitted ? r.regime.repo_haircut : null,
        current: r.slug === current,
      })),
      {
        key: "standby",
        label: "Standby facility",
        kind: "haircut",
        figure: e.standby_haircut,
      },
      {
        key: "dealer",
        label: "Dealer independent amount",
        kind: "valuation",
        figure: e.independent_amount_valuation,
      },
      {
        key: "vm",
        label: "Variation margin",
        kind: "words",
        words: e.variation_margin ? "Accepted" : "Cash only",
      },
    ],
  }));
}

/** Share of a dollar the lender advances (or the dealer counts), for drawing only. */
function lentShare(t: Term): number | null {
  if (t.kind === "words" || !t.figure || !ok(t.figure)) return null;
  const v = t.figure.value as number;
  return t.kind === "haircut" ? 1 - v : v;
}

function Ruler({ term }: { term: Term }) {
  const lent = lentShare(term);
  if (term.kind === "words") {
    return (
      <span className="collateral-ruler collateral-ruler--words">
        <span className="collateral-ruler__words">{term.words}</span>
      </span>
    );
  }
  if (lent === null || !term.figure) {
    return (
      <span className="collateral-ruler collateral-ruler--none">
        <span className="collateral-ruler__track is-none" aria-hidden="true" />
        <span className="collateral-ruler__words">Not accepted</span>
      </span>
    );
  }
  const cents = formatCount(Math.round(lent * 100));
  return (
    <span className="collateral-ruler">
      <span className="collateral-ruler__track" aria-hidden="true">
        <span
          className="collateral-ruler__lent"
          style={{ transform: `scaleX(${lent})` }}
        />
      </span>
      <span className="collateral-ruler__text">
        <span
          className="collateral-ruler__gloss"
          {...sourceAttrs(term.figure, "gloss")}
        >
          {cents} cents per dollar
        </span>
        <span className="collateral-ruler__figure">
          {term.kind === "haircut" ? "haircut " : "counted at "}
          <Num figure={term.figure} />
        </span>
      </span>
    </span>
  );
}

type MatrixProps = { assets: Asset[]; selectedAsset?: string; caption: string };

export function HaircutMatrix({ assets, selectedAsset, caption }: MatrixProps) {
  const terms = assets[0]?.terms ?? [];
  return (
    <div className="collateral-matrix">
      <table className="collateral-matrix__table">
        <caption className="mb-visually-hidden">{caption}</caption>
        <thead>
          <tr>
            <th scope="col" className="collateral-matrix__corner">
              <span className="mb-visually-hidden">Agreement</span>
            </th>
            {assets.map((a) => (
              <th
                key={a.key}
                scope="col"
                className={a.key === selectedAsset ? "is-selected" : undefined}
              >
                {a.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {terms.map((t, i) => {
            const startsGroup = t.group && terms[i - 1]?.group !== t.group;
            return (
              <tr
                key={t.key}
                className={
                  [
                    t.current ? "is-current" : "",
                    t.group && !t.current ? "is-recede" : "",
                    startsGroup ? "starts-group" : "",
                  ]
                    .filter(Boolean)
                    .join(" ") || undefined
                }
              >
                <th scope="row">
                  {startsGroup && (
                    <span className="collateral-matrix__group">{t.group}</span>
                  )}
                  <span className="collateral-matrix__term">{t.label}</span>
                </th>
                {assets.map((a) => (
                  <td
                    key={a.key}
                    className={
                      a.key === selectedAsset ? "is-selected" : undefined
                    }
                  >
                    <Ruler term={a.terms[i]} />
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>

      <div className="collateral-matrix__stacked">
        {assets.map((a) => (
          <div
            key={a.key}
            className={
              a.key === selectedAsset
                ? "collateral-matrix__asset is-selected"
                : "collateral-matrix__asset"
            }
          >
            <h3 className="collateral-matrix__assetname">{a.label}</h3>
            <dl>
              {a.terms.map((t, i) => {
                const startsGroup =
                  t.group && a.terms[i - 1]?.group !== t.group;
                return (
                  <div
                    key={t.key}
                    className={
                      [
                        t.current ? "is-current" : "",
                        t.group && !t.current ? "is-recede" : "",
                        startsGroup ? "starts-group" : "",
                      ]
                        .filter(Boolean)
                        .join(" ") || undefined
                    }
                  >
                    <dt>
                      {startsGroup && (
                        <span className="collateral-matrix__group">
                          {t.group}
                        </span>
                      )}
                      <span className="collateral-matrix__term">{t.label}</span>
                    </dt>
                    <dd>
                      <Ruler term={t} />
                    </dd>
                  </div>
                );
              })}
            </dl>
          </div>
        ))}
      </div>
    </div>
  );
}
