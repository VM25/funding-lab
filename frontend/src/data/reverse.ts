import type { Figure, Status } from "./core";

/**
 * Reverse Stress view: least severe failing shocks found by the published searches.
 * Every number is a Figure; a "key" is for selection logic only and is never shown,
 * the "label" beside it is the display text.
 */

/** An internal key with its display label. */
export type Labelled = { key: string; label: string };

/** A sentence whose {name} placeholders are replaced by the formatted figures. */
export type Paragraph = { text: string; figures: Record<string, Figure> };

/**
 * How a search ended at one funding point:
 * "failure_found" (least severe economically significant failing shock found),
 * "flat_path_failure" (the fund fails with no market shock at these funding terms),
 * "numerical_only" (only a failure below one US dollar found; no economically significant
 * statement), "unconverged" (failure found but the search did not settle; no least severe
 * statement), "no_failure_found" (none found within the searched range; never "cannot fail"),
 * "not_computed".
 */
export type OutcomeKey =
  | "failure_found"
  | "flat_path_failure"
  | "numerical_only"
  | "unconverged"
  | "no_failure_found"
  | "not_computed";

/** The contractual payment or delivery that could not be met. */
export type Binding = {
  /** Obligation kind, such as variation margin or overnight repo repayment. */
  obligation: Labelled;
  /** Who was owed: Dealer A, Dealer B or the repo lender. */
  counterparty: Labelled;
  /** Business day of the failure (1 to 30). */
  day: Figure;
  /** Shortfall at the deadline, USD millions. Absent for failures with no market shock. */
  unmet?: Figure;
};

/** Total market move of the failing shock, phased in from day 5 and then held. */
export type Shock = {
  /** Plain description of the direction, such as "Equities rise, rates fall". */
  direction: string;
  /** Total equity move as a log return (fraction; 0.18 is about +18%). */
  equity: Figure;
  /** Total move of the 3-month zero rate, as a fraction (0.001 is 10 basis points). */
  rate3m: Figure;
  /** Total move of the 10-year zero rate, as a fraction. */
  rate10y: Figure;
};

/** The published result of one search at one funding point. */
export type SearchResult = {
  outcome: Labelled & { key: OutcomeKey };
  /**
   * Least severe failing shock found (severity units; 0 for a failure with no market shock).
   * Status "unconverged" when the search did not settle: the value is the last failure found
   * and is not a least severe statement.
   */
  severity?: Figure;
  /** Severity of a failure below one US dollar, only for outcome "numerical_only". */
  negligibleSeverity?: Figure;
  /** The obligation missed at that shock. */
  binding?: Binding;
  /** Direction and size of the failing shock. Absent with no market shock. */
  shock?: Shock;
  /** Present only when the search used the full scan instead of the directional search. */
  method?: Labelled;
  /** Earlier result of a search repeated with the full scan, kept for comparison. */
  earlier?: { outcome: Labelled & { key: OutcomeKey }; economicSeverity?: Figure };
  /** Present when the day-by-day failure path of this result is in `replays` (match by key). */
  replay?: Labelled;
};

/** One of the six funding terms that define a funding point. */
export type FundingCoordinate = {
  key: string;
  label: string;
  /** What the term means financially. */
  description: string;
  /** Possible levels; `value` is absent for the yes/no term renewal. */
  levels: { key: string; label: string; value?: Figure }[];
};

/** One funding point of the 192-point lattice of the reference fund. */
export type FrontierPoint = {
  key: string;
  /** Funding terms in plain words. */
  label: string;
  /** Level keys of the point, in the order of `fundingCoordinates`. */
  levels: string[];
  /** Named funding regime at this point (normal, tightened, severe, complete withdrawal). */
  named: Labelled | null;
  /** Result by policy key ("waterfall", "buffer"). */
  results: Record<string, SearchResult>;
};

/** Counts and least severe statistics of one frontier (counts carry events of 192). */
export type FrontierSummary = {
  points: Figure;
  failureFound: Figure;
  flatPathFailure: Figure;
  noFailureFound: Figure;
  /** Points with an economically significant failure found. */
  economic: Figure;
  /** Points whose least severe failure found is below one US dollar, with no significant one stated. */
  negligibleOnly: Figure;
  /** Of those, the full-scan results (the full scan stops at the first failing severity). */
  negligibleOnlyFullScan: Figure;
  unconverged: Figure;
  /** Converged points that state a least severe economically significant failure. */
  converged: Figure;
  /** Median, smallest and largest least severe shock across converged points (severity). */
  median: Figure;
  smallest: Figure;
  largest: Figure;
};

/** Searches at the named funding points for one fund, policy, phasing and standby limit. */
export type NamedGroup = {
  key: string;
  /** Fund, policy, phasing and standby limit in one line. */
  label: string;
  fund: Labelled;
  policy: Labelled;
  /** Phasing of the shock: over five days or in one day. */
  ramp: Labelled;
  standby: Labelled;
  points: { point: Labelled; result: SearchResult }[];
};

/** Whether a fund, policy and phasing combination was searched; not computed is not selectable. */
export type Coverage = {
  fund: Labelled;
  policy: Labelled;
  ramp: Labelled;
  status: Extract<Status, "computed" | "not_computed">;
  /** True only where all 192 funding points were searched. */
  allFundingPoints: boolean;
  /** Standby limits searched. */
  standby: Labelled[];
  /** Plain reason when not computed or searched at named points only. */
  reason?: string;
};

/** One day of a replayed failure path, up to and including the failure day. */
export type ReplayDay = {
  day: Figure;
  /** Free cash at the close, USD millions. */
  freeCash: Figure;
  /** Net asset value at the close, USD millions. */
  nav: Figure;
  /** Equity index change since the opening (fraction). */
  equityChange: Figure;
  /** Zero rates at the close (fractions). */
  rate3m: Figure;
  rate5y: Figure;
  rate10y: Figure;
  /** Obligations due that day with their amount and whether each was met. */
  obligations: { kind: Labelled; counterparty: Labelled; amount: Figure; met: boolean }[];
  /** Funding and collateral decisions carried out that day. */
  decisions: Labelled[];
  /** True on the day of the liquidity failure. */
  failureDay: boolean;
};

/** A reported failing shock replayed day by day; its failure equals the published record. */
export type Replay = {
  key: string;
  /** Short title of the case. */
  label: string;
  fund: Labelled;
  policy: Labelled;
  funding: Labelled;
  ramp: Labelled;
  /** States that the series is replayed from the published case and matches it exactly. */
  statement: string;
  severity: Figure;
  failure: {
    day: Figure;
    obligation: Labelled;
    counterparty: Labelled;
    /** Amount due, USD millions. */
    amount: Figure;
    /** Shortfall, USD millions. */
    unmet: Figure;
    /** Free cash and free securities after haircut available at the deadline, USD millions. */
    freeCash: Figure;
    freeInventory: Figure;
    /** Net asset value at failure: positive means a liquidity failure while solvent. */
    nav: Figure;
  };
  days: ReplayDay[];
};

/** Comparison of a repeated search with its earlier result. */
export type ComparisonCount = { key: string; label: string; count: Figure };

export type ReverseData = {
  /** Standing sentences of the view: wording rules, conditioning, severity and limits. */
  statements: {
    wording: string;
    noFailure: string;
    conditioning: string;
    severity: string;
    funding: string;
    negligible: string;
  };
  /** Searched range and resolution in plain words. */
  domain: {
    text: Paragraph[];
    radius: Figure;
    searches: Figure;
    /**
     * Directions tried by the smaller set (most searches) and the larger set (named funding
     * points of the reference fund, three selling policies, five-day phasing): `total` =
     * `spread` (spread evenly) + `singleFactor` (one risk factor, up or down) + `allFactors`
     * (all four risk factors by the same standardised amount).
     */
    directions: Record<"small" | "large", { total: Figure; spread: Figure; singleFactor: Figure; allFactors: Figure }>;
  };
  fundingCoordinates: FundingCoordinate[];
  /** Lattice-wide frontiers of the reference fund, five-day phasing, waterfall and buffer. */
  frontier: {
    fund: Labelled;
    ramp: Labelled;
    policies: Labelled[];
    summary: Record<string, FrontierSummary>;
    points: FrontierPoint[];
  };
  /** Named funding points of every other searched combination (frontier ones are in `frontier`). */
  namedPoints: NamedGroup[];
  coverage: Coverage[];
  /** Outcomes of every published search (events of all searches). */
  outcomes: {
    searches: Figure;
    failureFound: Figure;
    flatPathFailure: Figure;
    noFailureFound: Figure;
    /** Searches that switched to the full scan after a failed check of the assumption. */
    fellBack: Figure;
    unconverged: Figure;
    repeated: Figure;
  };
  /** Check of the search assumption, pooled and in the one group where it broke. */
  audit: {
    assumption: string;
    pooled: {
      searches: Figure;
      directions: Figure;
      violations: Figure;
      searchesWithViolation: Figure;
      /** One-sided 95% upper bound on the share of directions breaking the assumption. */
      upperBound: Figure;
    };
    family: {
      fund: Labelled;
      policy: Labelled;
      ramp: Labelled;
      searches: Figure;
      directions: Figure;
      violations: Figure;
      upperBound: Figure;
      statement: string;
    };
    repeated: {
      searches: Figure;
      statement: string;
      /** For any failure, including those below one US dollar. */
      anyFailure: ComparisonCount[];
      /** For economically significant failures. */
      economicFailure: ComparisonCount[];
    };
    /** "No failure found" results that rest on the assumption (events of all such results). */
    noFailureOnAssumption: Figure;
    noFailureFound: Figure;
    exploratory: string;
    /** The waterfall frontier points with only a negligible failure stated, and why. */
    limit24: { count: Figure; statement: string };
  };
  replays: Replay[];
};
