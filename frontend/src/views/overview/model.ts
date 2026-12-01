/*
  Overview data helpers: map dataset keys to the shared selection slugs and pick the parts of
  the institution dataset this view shows. Keys never reach the page; only labels do.
*/
import type { Figure } from "../../data/core";
import type {
  ConfigurationProfile,
  InstitutionData,
  PolicyResult,
  ResilienceRow,
} from "../../data/institution";
import type { Selection } from "../../app/selection";
import type { FundKey, FundingKey, MarketKey, PolicyKey, ResourceState } from "../../ui";

const FUND_BY_KEY: Record<string, FundKey> = {
  "lev14-cash10": "reference",
  "lev24-cash10": "leverage-2.4",
  "lev44-cash10": "leverage-4.4",
  "lev64-cash10": "leverage-6.4",
  "lev14-cash5": "cash-5",
  "lev14-cash20": "cash-20",
};

const FUNDING_BY_KEY: Record<string, FundingKey> = {
  normal: "normal",
  tightened: "tightened",
  severe: "severe",
};

const MARKET_BY_KEY: Record<string, MarketKey> = {
  full: "full-sample",
  rate_stressed: "rate-stressed",
  equity_stressed: "equity-stressed",
};

const POLICY_BY_KEY: Record<string, PolicyKey> = {
  no_sales: "never-sells",
  waterfall: "waterfall",
  buffer: "buffer",
  borrowed_buffer: "borrowed-buffer",
  rolling_horizon: "optimising",
};

export const fundOf = (c: ConfigurationProfile): FundKey | undefined => FUND_BY_KEY[c.key];
export const fundingOf = (r: ResilienceRow): FundingKey | undefined => FUNDING_BY_KEY[r.funding.key];
export const marketOf = (r: ResilienceRow): MarketKey | undefined => MARKET_BY_KEY[r.market.key];
export const policyOf = (p: PolicyResult): PolicyKey | undefined => POLICY_BY_KEY[p.policy.key];

export function configFor(data: InstitutionData, fund: FundKey): ConfigurationProfile | undefined {
  return data.configurations.find((c) => fundOf(c) === fund);
}

/** Rows of one fund in one market, in funding order normal, tightened, severe. */
export function rowsFor(config: ConfigurationProfile, market: MarketKey): ResilienceRow[] {
  const order: FundingKey[] = ["normal", "tightened", "severe"];
  return config.resilience
    .filter((r) => marketOf(r) === market)
    .sort((a, b) => order.indexOf(fundingOf(a) ?? "normal") - order.indexOf(fundingOf(b) ?? "normal"));
}

/** A fund and market have results when any funding regime was computed for them. */
export function marketAvailable(data: InstitutionData, s: Selection): boolean {
  const config = configFor(data, s.fund);
  return !!config && config.resilience.some((r) => r.computed && marketOf(r) === s.market);
}

/** The plain reason text without its leading "Not computed:" word, which the page already shows. */
export function reasonText(figure: Figure | undefined): string | undefined {
  const note = figure?.note;
  if (!note) return undefined;
  const trimmed = note.replace(/^Not computed:\s*/i, "");
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

export type Piece = { key: string; label: string; short?: string; state: ResourceState; figure: Figure };

/**
 * The opening position on the payment line. Resources above: free cash, unencumbered
 * Treasuries and free equity (free), then Treasuries pledged to the repo lender and posted to
 * each dealer as independent amount (pledged). Obligations below: repo principal by tranche.
 */
export function openingPieces(config: ConfigurationProfile, dayLabel: (f: Figure) => string) {
  const { liquidity: l, encumbrance: e } = config;
  const above: Piece[] = [
    { key: "cash", label: "Free cash", state: "free", figure: l.free_cash },
    { key: "treasuries", label: "Treasuries, unpledged", state: "free", figure: e.unencumbered_treasuries },
    { key: "equity", label: "Equity, unpledged", state: "free", figure: l.free_equity },
    { key: "repo-pool", label: "Treasuries pledged to the repo lender", short: "Pledged to repo lender", state: "pledged", figure: e.repo_pool },
  ];
  for (const ia of e.independent_amounts) {
    above.push({
      key: `ia-sec-${ia.dealer.key}`,
      label: `Treasuries posted to ${ia.dealer.label}`,
      state: "pledged",
      figure: ia.posted_securities,
    });
    if ((ia.posted_cash.value ?? 0) > 0) {
      above.push({
        key: `ia-cash-${ia.dealer.key}`,
        label: `Cash posted to ${ia.dealer.label}`,
        state: "pledged",
        figure: ia.posted_cash,
      });
    }
  }
  const below: Piece[] = config.repo.map((t) => ({
    key: t.key,
    label: t.maturity_day ? `${t.label}, due ${dayLabel(t.maturity_day)}` : `${t.label}, renewed or repaid each day`,
    short: t.maturity_day ? `Term, due ${dayLabel(t.maturity_day)}` : "Overnight repo",
    state: "owed" as const,
    figure: t.principal,
  }));
  return {
    above: above.filter((p) => p.figure.status !== "computed" || (p.figure.value ?? 0) > 0),
    below: below.filter((p) => p.figure.status !== "computed" || (p.figure.value ?? 0) > 0),
  };
}

const ASSET_KEYS = ["cash", "cash_independent_amount", "treasuries", "equity", "derivatives", "total_assets"];
const LIABILITY_KEYS = ["repo", "repo_accrued_interest", "uncommitted", "standby", "total_liabilities", "nav"];

export function balanceSides(config: ConfigurationProfile) {
  const rows = config.balance_sheet.rows;
  const assets = rows.filter((r) => ASSET_KEYS.includes(r.key));
  const liabilities = rows.filter((r) => LIABILITY_KEYS.includes(r.key));
  const rest = rows.filter((r) => !ASSET_KEYS.includes(r.key) && !LIABILITY_KEYS.includes(r.key));
  return {
    assets,
    liabilities: [...liabilities, ...rest],
    nav: rows.find((r) => r.key === "nav")?.value,
    totals: new Set(["total_assets", "total_liabilities", "nav"]),
  };
}

/** Plain date, for dates the dataset carries as ISO text. */
export function plainDate(iso: string): string {
  const d = new Date(`${iso}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }).format(d);
}
