/*
  Swatch: a small state key placed directly before a label in running text or a table, never on
  its own and never as a row of coloured dots. Pledged is hatched; not computed is outlined.
  <Swatch state="pledged" /> Pledged collateral
  States: "free" | "pledged" | "owed" | "fail" | "none"
*/
import type { ResourceState } from "./labels";

export function Swatch({ state }: { state: ResourceState }) {
  return <span className={`mb-swatch mb-swatch--${state}`} aria-hidden="true" />;
}
