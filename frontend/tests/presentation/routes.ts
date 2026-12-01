export const ROUTES = ["/", "/funding", "/counterparty", "/collateral", "/stress", "/reverse-stress", "/methodology"];

// Screenshots and collected strings are written here; the folder is not kept in the repository.
export const OUT = process.env.PRESENTATION_OUT ?? "test-results/presentation";

export function slug(route: string): string {
  return route === "/" ? "overview" : route.slice(1);
}

/** Selection variants carried in the address bar: every value of each dimension, one at a time. */
export const SELECTION_VARIANTS: string[] = (() => {
  const out = [""];
  for (const fund of ["reference", "leverage-2.4", "leverage-4.4", "leverage-6.4", "cash-5", "cash-20"])
    for (const funding of ["normal", "tightened", "severe"]) out.push(`?fund=${fund}&funding=${funding}&market=rate-stressed&policy=waterfall`);
  for (const market of ["full-sample", "equity-stressed"]) out.push(`?fund=reference&funding=tightened&market=${market}&policy=waterfall`);
  for (const policy of ["never-sells", "buffer", "borrowed-buffer", "optimising"])
    for (const funding of ["normal", "tightened", "severe"]) out.push(`?fund=reference&funding=${funding}&market=rate-stressed&policy=${policy}`);
  return out;
})();
