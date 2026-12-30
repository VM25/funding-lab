/* Site map: navigation order, page titles and paths. */

export const SITE_NAME = "MarginBound";
export const REPOSITORY = "https://github.com/VM25/funding-lab";
export const STANDING_LEAD = "Modelled results for a synthetic institution.";
export const STANDING_STATEMENT =
  "Not an estimate for any actual fund. A missed contractual payment or delivery is a liquidity failure, which is distinct from insolvency.";

export type ViewEntry = {
  path: string;
  nav: string;
  title: string;
};

export const VIEWS: ViewEntry[] = [
  { path: "/", nav: "Overview", title: "Overview" },
  { path: "/funding", nav: "Funding", title: "Funding" },
  { path: "/counterparty", nav: "Counterparty", title: "Counterparty" },
  { path: "/collateral", nav: "Collateral", title: "Collateral" },
  { path: "/stress", nav: "Stress", title: "Stress" },
  { path: "/reverse-stress", nav: "Reverse stress", title: "Reverse stress" },
  { path: "/methodology", nav: "Methodology", title: "Methodology" },
];

export const HIDDEN_TITLES: Record<string, string> = {
  "/_system": "Visual system",
};

export function titleFor(pathname: string): string {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  const view = VIEWS.find((v) => v.path === path);
  const name = view?.title ?? HIDDEN_TITLES[path] ?? "Page not found";
  return path === "/" ? `${SITE_NAME}: when a solvent fund runs out of cash` : `${name} | ${SITE_NAME}`;
}
