import type { Figure, Unit } from "./core";

/**
 * Shared labels, units, standing statements and the scale of the published work.
 * Look up any internal key here to show its label; never display a key itself.
 */

/** Display labels of one internal key: `short` for controls and legends, `long` for tooltips. */
export type LabelEntry = { key: string; short: string; long: string };

export type MetaData = {
  /** Public repository link, shown in the navigation or footer. */
  repository: string;
  /** Horizon of every result, business days. */
  horizon: Figure;
  labels: {
    /** Fund configurations by identifier (reference fund first). */
    funds: LabelEntry[];
    /** Funding regimes: normal, tightened, severe, complete withdrawal. */
    fundingRegimes: LabelEntry[];
    /** Market regimes (size and correlation of moves): full, rate_stressed, equity_stressed. */
    marketRegimes: LabelEntry[];
    /** Distribution of daily moves: student_t (fat-tailed), gaussian (normal distribution). */
    marketLaws: LabelEntry[];
    /** Decision policies; `long` is a one-sentence description of what each does. */
    policies: LabelEntry[];
    /** Dealer A, Dealer B and the repo lender. */
    counterparties: LabelEntry[];
    /** Kinds of contractual payment or delivery. */
    obligations: LabelEntry[];
    /** Contract-term variants keyed "term:level"; standby limits as "standby_limit:N". */
    contractTerms: LabelEntry[];
    /** Figure statuses and outcome statuses of a 30-day trial. */
    statuses: LabelEntry[];
    /** Outcomes of a reverse stress search at one funding point. */
    reverseOutcomes: LabelEntry[];
    /** Directional search or full scan. */
    searchMethods: LabelEntry[];
    /** Shock phased in over five days ("5") or in one day ("1"). */
    phasing: LabelEntry[];
    /** Standby facility limits keyed "5.0", "0.0", "10.0". */
    standby: LabelEntry[];
    /** Moments of the day at which obligations fall due. */
    deadlines: LabelEntry[];
    /** Funding and collateral decisions on a replayed day. */
    decisions: LabelEntry[];
    /** The six funding terms of the funding lattice. */
    fundingCoordinates: LabelEntry[];
  };
  /** Each unit with its display label and formatting rule. */
  units: { key: Unit; label: string; format: string }[];
  /** Formatting rules for shares, counts, amounts, intervals and zero-event results. */
  formatting: {
    share: string;
    count: string;
    amount: string;
    interval: string;
    noFailure: string;
  };
  /** Statements to show wherever results appear. */
  statements: {
    synthetic: string;
    modelled: string;
    horizon: string;
    currency: string;
    conditioning: string;
    failure: string;
  };
  /** Scale of the published work, all counts. */
  scale: {
    /** Simulated 30-day outcomes in every session. */
    trials: Figure;
    /** Simulated 30-day outcomes in the principal computation. */
    principalTrials: Figure;
    /** Stored per-trial records. */
    storedTrials: Figure;
    /** Reverse stress searches. */
    searches: Figure;
    /** Searches repeated with the full scan. */
    searchesRepeated: Figure;
    /** Entries of the register of every declared figure. */
    registerEntries: Figure;
    reported: Figure;
    notComputed: Figure;
    /** Of those not computed, those left out by design (including withdrawn estimates). */
    notComputedByDesign: Figure;
    notApplicable: Figure;
    unconverged: Figure;
    publishedFiles: Figure;
  };
};
