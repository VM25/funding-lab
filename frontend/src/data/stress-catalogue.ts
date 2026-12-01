import type { Labelled } from "./stress";
import type { ScenarioOutcome } from "./stress-scenarios";

/**
 * Dataset "stress-catalogue": the outcome of every catalogue scenario under every policy for
 * the reference fund with the reference standby facility. Scenario descriptions are in
 * "stress-scenarios" (match `scenario.key` to `Scenario.key`).
 */

export type CatalogueRow = {
  /** "fundingPoint|scenario". */
  key: string;
  /** Display label: scenario, funding point. */
  label: string;
  funding: Labelled;
  scenario: Labelled;
  /** In the order of `policies`. */
  outcomes: ScenarioOutcome[];
};

export type StressCatalogueData = {
  fund: Labelled;
  standby: Labelled;
  policies: Labelled[];
  rows: CatalogueRow[];
};
