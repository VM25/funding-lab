/*
  Swatch: a small state key placed before a direct label, never on its own.
  <Swatch state="pledged" /> Pledged collateral
  States: "free" | "pledged" | "owed" | "fail" | "none"
*/
import type { ResourceState } from "./labels";

export function Swatch({ state }: { state: ResourceState }) {
  return <span className={`mb-swatch mb-swatch--${state}`} aria-hidden="true" />;
}
