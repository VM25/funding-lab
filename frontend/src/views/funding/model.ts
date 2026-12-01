/*
  Funding view: dataset keys to selection slugs, availability and per-day ledger rows.
  Dataset keys stay here; only labels reach the page.
*/
import type { Choice } from "../../data/institution";
import type { Figure } from "../../data/core";
import type { FundingData, Ledger, Timeline } from "../../data/funding";
import type { InstitutionData, PolicyResult } from "../../data/institution";
import type { Selection } from "../../app/selection";
import type { FundKey, FundingKey, MarketKey, PolicyKey } from "../../ui";

export const FUND_OF: Record<string, FundKey> = {
  "lev14-cash10": "reference",
  "lev24-cash10": "leverage-2.4",
  "lev44-cash10": "leverage-4.4",
  "lev64-cash10": "leverage-6.4",
  "lev14-cash5": "cash-5",
  "lev14-cash20": "cash-20",
};

export const MARKET_OF: Record<string, MarketKey> = {
  full: "full-sample",
  rate_stressed: "rate-stressed",
  equity_stressed: "equity-stressed",
};

export const POLICY_OF: Record<string, PolicyKey> = {
  no_sales: "never-sells",
  waterfall: "waterfall",
  buffer: "buffer",
  borrowed_buffer: "borrowed-buffer",
  rolling_horizon: "optimising",
};

export const fundOf = (c: Choice) => FUND_OF[c.key];
export const fundingOf = (c: Choice) => c.key as FundingKey;
export const marketOf = (c: Choice) => MARKET_OF[c.key];
export const policyOf = (c: Choice) => POLICY_OF[c.key];

/** The flat-market ledger for a selection, if one was published. */
export function findTimeline(data: FundingData, s: Selection): Timeline | undefined {
  return data.timelines.find(
    (t) => fundOf(t.configuration) === s.fund && fundingOf(t.funding) === s.funding && policyOf(t.policy) === s.policy,
  );
}

export const timelineAvailable = (data: FundingData) => (s: Selection) => findTimeline(data, s) !== undefined;

/** Resilience row (fund, funding, market) from the institution dataset. */
export function findResilience(inst: InstitutionData, s: Selection) {
  const cfg = inst.configurations.find((c) => fundOf(c) === s.fund);
  return cfg?.resilience.find((r) => fundingOf(r.funding) === s.funding && marketOf(r.market) === s.market);
}

export const resilienceAvailable = (inst: InstitutionData) => (s: Selection) => findResilience(inst, s)?.computed === true;

export function policyResult(rows: PolicyResult[], p: PolicyKey) {
  return rows.find((r) => policyOf(r.policy) === p);
}

export type DayObligation = {
  key: string;
  kind: Choice;
  counterparty: Choice;
  form: Choice | undefined;
  deadline: string | undefined;
  amount: Figure;
  status: Choice | undefined;
};

export type DayDecision = { key: string; kind: Choice; asset: Choice | null; amount: Figure | null };

export type LedgerDay = {
  day: number;
  freeCash: Figure;
  headroom: Figure;
  obligations: DayObligation[];
  decisions: DayDecision[];
};

/** One row per business day with the obligations due and the decisions taken that day. */
export function ledgerDays(data: FundingData, ledger: Ledger): LedgerDay[] {
  const kinds = new Map(data.obligation_kinds.map((k) => [k.key, k]));
  return ledger.days.map((d) => {
    const obligations: DayObligation[] = [];
    ledger.obligations.forEach((group, gi) =>
      group.entries.forEach((e, ei) => {
        if (e.day !== d.day) return;
        const k = kinds.get(group.kind.key);
        obligations.push({
          key: `${gi}-${ei}`,
          kind: group.kind,
          counterparty: group.counterparty,
          form: k?.form,
          deadline: k?.deadline.time,
          amount: e.amount,
          status: e.status,
        });
      }),
    );
    const decisions: DayDecision[] = [];
    ledger.decisions.forEach((group, gi) =>
      group.entries.forEach((e, ei) => {
        if (e.day === d.day) decisions.push({ key: `${gi}-${ei}`, kind: group.kind, asset: group.asset, amount: e.amount });
      }),
    );
    return { day: d.day, freeCash: d.free_cash, headroom: d.headroom ?? d.free_cash, obligations, decisions };
  });
}

/** Obligations that call on resources that day: not those met earlier in securities or void. */
export function drawsOnResources(o: DayObligation) {
  const s = o.status?.key;
  return s !== "discharged" && s !== "void";
}

/** Seven contract-term cases are grouped by fund, funding and market. */
export type TermCase = { key: string; label: string; fund: FundKey; funding: FundingKey; market: MarketKey };

export function termCases(data: FundingData, labels: { fund: (f: FundKey) => string; funding: (f: FundingKey) => string; market: (m: MarketKey) => string }): TermCase[] {
  const seen = new Map<string, TermCase>();
  for (const c of data.contract_terms) {
    const fund = fundOf(c.configuration);
    const funding = fundingOf(c.funding);
    const market = marketOf(c.market);
    const key = `${fund}|${funding}|${market}`;
    if (!seen.has(key)) {
      seen.set(key, {
        key,
        fund,
        funding,
        market,
        label: `${fund === "reference" ? "Reference fund" : labels.fund(fund).split(",")[0]}, ${labels.funding(funding).toLowerCase()} funding, ${labels.market(market).toLowerCase()} market`,
      });
    }
  }
  return [...seen.values()];
}
