/*
  The five decision policies as plain recipes, read down the page so they compare line by line:
  the policy (with its line style, as drawn in every chart), what it does when cash runs short,
  and what it does with collateral. A native radio group: choosing a recipe sets the shared
  policy, which every chart on the page then emphasises. The chosen recipe is in full ink, the
  others recede. No hue tells policies apart.
*/
import { useId } from "react";
import { PolicySwatch } from "../../charts";
import type { CollateralData } from "../../data/collateral";
import type { PolicyKey } from "../../ui";
import type { Lookup } from "./data";

type Props = {
  policies: CollateralData["policies"];
  lk: Lookup;
  value: PolicyKey;
  onChange: (p: PolicyKey) => void;
};

export function Recipes({ policies, lk, value, onChange }: Props) {
  const name = useId();
  return (
    <fieldset className="collateral-recipes">
      <legend className="mb-visually-hidden">
        Policy to emphasise across the page
      </legend>
      <div className="collateral-recipes__head" aria-hidden="true">
        <span>Policy</span>
        <span>When cash runs short</span>
        <span>With collateral</span>
      </div>
      {policies.map((p) => {
        const slug = lk.policy.fromKey(p);
        if (!slug) return null;
        const checked = slug === value;
        return (
          <label
            key={p.key}
            className={
              checked ? "collateral-recipe is-current" : "collateral-recipe"
            }
          >
            <input
              className="collateral-recipe__input"
              type="radio"
              name={name}
              value={slug}
              checked={checked}
              onChange={() => onChange(slug)}
            />
            <span className="collateral-recipe__name">
              <PolicySwatch policy={slug} muted={!checked} />
              <span>{p.label}</span>
            </span>
            <span className="collateral-recipe__does">
              <span className="collateral-recipe__cue">
                When cash runs short
              </span>
              {p.description}
            </span>
            <span className="collateral-recipe__coll">
              <span className="collateral-recipe__cue">With collateral</span>
              {p.collateral}
            </span>
          </label>
        );
      })}
    </fieldset>
  );
}
