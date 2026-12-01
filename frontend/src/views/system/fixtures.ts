/*
  Gallery samples only. Values marked "published" repeat figures stated in the published
  results (counts, bounds and intervals as stated there); values marked "illustrative" are
  invented shapes for layout and must never be copied into a view. Views read datasets.
*/
import type { Figure, Unit } from "../../data/core";
import type { Availability } from "../../app/selection";

const PUB = "gallery-published-sample";
const ILL = "gallery-illustrative";

function fig(value: number | null, unit: Unit, field: string, extra: Partial<Figure> = {}, file = PUB): Figure {
  return { value, unit, status: "computed", source: { file, field }, ...extra };
}

function share(events: number, trials: number, field: string): Figure {
  if (events === 0) return { value: 0, unit: "share", status: "no_failure_observed", trials, events, upper: 0.0015, source: { file: PUB, field } };
  return fig(events / trials, "share", field, { events, trials });
}

/* Published: reference fund, tightened funding, rate-stressed market, 8,000 trials. */
export const incidenceTightened = {
  never: share(110, 8000, "incidence.tightened.never-sells"),
  waterfall: share(23, 8000, "incidence.tightened.waterfall"),
  buffer: share(2, 8000, "incidence.tightened.buffer"),
  borrowed: share(2, 8000, "incidence.tightened.borrowed-buffer"),
  optimising: fig(0.0038, "share", "incidence.tightened.optimising", { lower: 0.0013, upper: 0.0087 }),
};

/* Published: reference fund, normal funding, rate-stressed: no failure in 2,000 trials, bound 0.15%. */
export const incidenceNormal = {
  never: share(0, 2000, "incidence.normal.never-sells"),
  waterfall: share(0, 2000, "incidence.normal.waterfall"),
  buffer: share(0, 2000, "incidence.normal.buffer"),
  borrowed: share(0, 2000, "incidence.normal.borrowed-buffer"),
  optimising: { value: null, unit: "share", status: "not_computed", source: { file: PUB, field: "incidence.normal.optimising" } } as Figure,
};

/* Published: severe funding, rate-stressed, by leverage, 2,000 trials each. */
export const severeByLeverage = [
  { key: "lev24", title: "Leverage 2.4x", waterfall: share(823, 2000, "severe.lev24.waterfall"), buffer: share(9, 2000, "severe.lev24.buffer"), borrowed: share(94, 2000, "severe.lev24.borrowed-buffer") },
  { key: "lev44", title: "Leverage 4.4x", waterfall: share(1400, 2000, "severe.lev44.waterfall"), buffer: share(52, 2000, "severe.lev44.buffer"), borrowed: share(380, 2000, "severe.lev44.borrowed-buffer") },
  { key: "lev64", title: "Leverage 6.4x", waterfall: share(1994, 2000, "severe.lev64.waterfall"), buffer: share(1622, 2000, "severe.lev64.buffer"), borrowed: share(1683, 2000, "severe.lev64.borrowed-buffer") },
];

/* Published: difference in failure incidence, severe funding, buffer against borrowed buffer. */
export const ppDifference = fig(0.8, "pp", "difference.severe.buffer-vs-borrowed", { lower: 0.62, upper: 1.02 });
export const ppNotDistinct = fig(-0.15, "pp", "difference.lev64.never-vs-waterfall", { lower: -0.52, upper: 0.22 });

/* Published: opening balance sheet, USD millions. */
export const opening = {
  nav: fig(100, "usd_m", "opening.nav"),
  freeCash: fig(10, "usd_m", "opening.free_cash"),
  treasuriesFree: fig(39, "usd_m", "opening.treasuries_unencumbered"),
  treasuriesPool: fig(45, "usd_m", "opening.treasuries_repo_pool"),
  treasuriesIa: fig(6, "usd_m", "opening.treasuries_independent_amount"),
  equities: fig(40, "usd_m", "opening.equities"),
  repo: fig(40, "usd_m", "opening.repo_borrowing"),
  leverage: fig(1.4, "ratio", "opening.leverage"),
  horizon: fig(30, "days", "horizon.business_days"),
};

/* Published: reverse stress, waterfall frontier, least severe failing shocks found. */
export const severityMedian = fig(5.83, "severity", "reverse.waterfall.median");
export const unconverged: Figure = { value: null, unit: "severity", status: "unconverged", source: { file: PUB, field: "reverse.unconverged" } };
export const notApplicable: Figure = { value: null, unit: "usd_m", status: "not_applicable", source: { file: PUB, field: "closeout.not_defined" } };

/* Illustrative only: day-by-day headroom and flows, survival curves, a distribution, a lattice. */
const HEADROOM = [9.6, 9.4, 9.1, 8.8, 4.2, 3.1, 2.6, 2.2, 1.9, -0.4, 1.4, 1.1, 0.9, 0.6, 0.8, 0.5, 0.2, 0.4, 0.3, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6, -1.6];
export const illHeadroom = HEADROOM.map((v, i) => ({ day: i + 1, figure: fig(v, "usd_m", `headroom.day${i + 1}`, {}, ILL) }));
export const illFlows = [
  { day: 5, outflow: fig(3.8, "usd_m", "outflow.day5", {}, ILL) },
  { day: 6, inflow: fig(0.9, "usd_m", "inflow.day6", {}, ILL), outflow: fig(1.6, "usd_m", "outflow.day6", {}, ILL) },
  { day: 10, outflow: fig(2.3, "usd_m", "outflow.day10", {}, ILL) },
  { day: 11, inflow: fig(1.8, "usd_m", "inflow.day11", {}, ILL) },
  { day: 20, outflow: fig(1.9, "usd_m", "outflow.day20", {}, ILL) },
];

const curve = (drops: number[], key: string) =>
  drops.map((v, i) => ({ day: i * 3, figure: fig(v, "share", `survival.${key}.day${i * 3}`, {}, ILL) }));
export const illSurvival = [
  { policy: "never-sells" as const, points: curve([1, 1, 0.996, 0.992, 0.99, 0.989, 0.988, 0.987, 0.987, 0.986, 0.986], "never") },
  { policy: "waterfall" as const, points: curve([1, 1, 0.999, 0.998, 0.998, 0.997, 0.997, 0.997, 0.997, 0.997, 0.997], "waterfall") },
  { policy: "buffer" as const, points: curve([1, 1, 1, 1, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998], "buffer") },
  { policy: "borrowed-buffer" as const, points: curve([1, 1, 1, 0.9999, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998, 0.9998], "borrowed") },
  { policy: "optimising" as const, points: curve([1, 1, 0.999, 0.998, 0.997, 0.9965, 0.9962, 0.9962, 0.9962, 0.9962, 0.9962], "optimising") },
];

const COUNTS = [6, 14, 31, 58, 122, 260, 512, 940, 1410, 1702, 1480, 920, 380, 110, 45];
export const illBins = COUNTS.map((c, i) => ({ x0: -3 + i, x1: -2 + i, figure: fig(c, "count", `min_headroom.bin${i}`, {}, ILL) }));
export const illMedian = fig(5.4, "usd_m", "min_headroom.median", {}, ILL);

const ROWS = ["Rollover 1", "Rollover 0.5", "Rollover 0.25", "Rollover 0"];
const COLS = ["Haircut 5%", "Haircut 7%", "Haircut 10%", "Haircut 5%, no renewal", "Haircut 7%, no renewal", "Haircut 10%, no renewal"];
export const illRows = ROWS.map((label, i) => ({ key: `r${i}`, label }));
export const illCols = COLS.map((label, j) => ({ key: `c${j}`, label }));
const GRID: (number | "flat" | "none" | "nc" | "unc")[][] = [
  ["none", "none", 6.9, "none", 6.1, 5.2],
  ["none", 6.4, 5.9, 5.6, 4.8, 3.9],
  [6.2, 5.1, 4.4, 4.1, 2.9, "unc"],
  ["flat", "flat", "flat", "flat", "flat", "nc"],
];
export const illCells = GRID.flatMap((row, i) =>
  row.map((v, j) => ({
    row: `r${i}`,
    col: `c${j}`,
    kind: typeof v === "number" ? ("severity" as const) : v === "flat" ? ("flat" as const) : v === "none" ? ("none-found" as const) : v === "nc" ? ("not-computed" as const) : ("unconverged" as const),
    figure: typeof v === "number" ? fig(v, "severity", `frontier.r${i}.c${j}`, {}, ILL) : undefined,
  })),
);

/*
  Example availability: resilience results exist for the reference fund under every funding and
  market combination; for leverage 6.4x under the rate-stressed market and under tightened funding
  in the other two markets; for the other funds under tightened and severe funding, rate-stressed.
  The optimising policy exists only in four cells.
*/
export const exampleAvailability: Availability = (s) => {
  const fundOk =
    s.fund === "reference" ||
    (s.fund === "leverage-6.4" && (s.market === "rate-stressed" || s.funding === "tightened")) ||
    (s.fund !== "leverage-6.4" && s.market === "rate-stressed" && s.funding !== "normal");
  if (!fundOk) return false;
  if (s.policy !== "optimising") return true;
  return (
    (s.fund === "reference" && s.market === "rate-stressed" && s.funding !== "normal") ||
    (s.fund === "leverage-6.4" && s.market === "rate-stressed" && s.funding === "tightened") ||
    (s.fund === "reference" && s.market === "full-sample" && s.funding === "normal")
  );
};
