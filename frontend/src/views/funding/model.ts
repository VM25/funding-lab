/*
  Funding view: dataset keys to selection slugs, availability, per-day ledger rows and the
  events of one business day. Dataset keys stay in this file; only labels reach the page.
*/
import type { Selection } from "../../app/selection";
import type { ClockEvent, RunwayObligation } from "../../charts";
import type { Figure } from "../../data/core";
import type { ContractTermContrast, FundingData, Ledger, Timeline } from "../../data/funding";
import type { Choice, InstitutionData, PolicyResult } from "../../data/institution";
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

export const POLICY_ORDER: PolicyKey[] = ["never-sells", "waterfall", "buffer", "borrowed-buffer", "optimising"];

export const fundOf = (c: Choice) => FUND_OF[c.key];
export const fundingOf = (c: Choice) => c.key as FundingKey;
export const marketOf = (c: Choice) => MARKET_OF[c.key];
export const policyOf = (c: Choice) => POLICY_OF[c.key];

/** The flat-market ledger for a selection, if one was published (the market does not apply). */
export function findTimeline(data: FundingData, s: Selection): Timeline | undefined {
  return data.timelines.find(
    (t) => fundOf(t.configuration) === s.fund && fundingOf(t.funding) === s.funding && policyOf(t.policy) === s.policy,
  );
}

export const timelineAvailable = (data: FundingData) => (s: Selection) => findTimeline(data, s) !== undefined;

/** The five policies' flat-market cases under one lender behaviour, in policy order. */
export function siblingTimelines(data: FundingData, s: Selection): { policy: PolicyKey; timeline: Timeline }[] {
  return POLICY_ORDER.flatMap((p) => {
    const t = findTimeline(data, { ...s, policy: p });
    return t ? [{ policy: p, timeline: t }] : [];
  });
}

/** Resilience row (fund, lender behaviour, market) from the institution dataset. */
export function findResilience(inst: InstitutionData, s: Selection) {
  const cfg = inst.configurations.find((c) => fundOf(c) === s.fund);
  return cfg?.resilience.find((r) => fundingOf(r.funding) === s.funding && marketOf(r.market) === s.market);
}

export const resilienceAvailable = (inst: InstitutionData) => (s: Selection) => findResilience(inst, s)?.computed === true;

/** The plain reason without its leading "Not computed:", which the page already shows above the reason. */
export function reasonText(figure: Figure | undefined): string | undefined {
  const note = figure?.note;
  if (!note) return undefined;
  const trimmed = note.replace(/^Not computed:\s*/i, "");
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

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

/** One row per business day with the obligations due and the funding actions taken that day. */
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

/** Ledger obligations as Runway ticks: a paid obligation carries no status. */
export function runwayObligations(days: LedgerDay[]): RunwayObligation[] {
  return days.flatMap((d) =>
    d.obligations.map((o) => ({
      key: `${d.day}-${o.key}`,
      day: d.day,
      amount: o.amount,
      label: o.kind.label,
      party: o.counterparty.label,
      status: o.status?.key,
      statusLabel: o.status?.label,
    })),
  );
}

/** Time at which a funding action puts cash in hand, or executes, from the contract terms. */
function decisionTime(data: FundingData, kind: string): { time: string; from?: string; detail?: string } {
  switch (kind) {
    case "draw_standby":
      return { time: data.standby.settlement_time, from: data.standby.request_time };
    case "borrow":
      return { time: data.uncommitted.settlement_time, from: data.uncommitted.request_time };
    default:
      return { time: data.sales.execution_time, detail: "Sold at the close; proceeds settle on a later business day." };
  }
}

/** The events of one ledger day on the day's clock: what arrives above, what falls due below. */
export function dayEvents(data: FundingData, day: LedgerDay): ClockEvent[] {
  const arrivals: ClockEvent[] = day.decisions.map((d) => {
    const t = decisionTime(data, d.kind.key);
    const asset = d.asset ? `, ${d.asset.label}` : "";
    return {
      key: `d-${d.key}`,
      time: t.time,
      from: t.from,
      label: `${d.kind.label}${asset}`,
      side: "available",
      amount: d.amount ?? undefined,
      detail: d.amount ? t.detail : (t.detail ?? "Stated in quantity, not in USD."),
    };
  });
  const dues: ClockEvent[] = day.obligations.map((o) => ({
    key: `o-${o.key}`,
    time: o.deadline ?? data.repo.cash_deadline,
    label: `${o.kind.label}, ${o.counterparty.label}`,
    side: "due",
    amount: o.amount,
    status: o.status?.key === "failed" ? "failed" : o.status ? o.status.key : "met",
    statusLabel: o.status?.label ?? data.statuses.find((s) => s.key === "paid")?.label,
    // The form an obligation is settled in, worded so it holds for a missed obligation too.
    detail: o.form ? `Due in ${o.form.label.toLowerCase()}` : undefined,
  }));
  return [...arrivals, ...dues];
}

/** The settlement clock of every business day: fixed times from the contract terms. */
export function scheduleOfDay(data: FundingData): { time: string; items: string[]; deadline: boolean }[] {
  const ev: { time: string; what: string }[] = [
    { time: data.repo.rollover_notice_time, what: "Repo lender states how much overnight repo rolls" },
    { time: data.repo.coverage_test_time, what: "Repo pool coverage check" },
    ...data.margin.map((m) => ({ time: m.independent_amount.test_time, what: "Independent amount check with each dealer" })),
    ...data.margin.map((m) => ({ time: m.variation_margin.call_time, what: "Dealers call variation margin" })),
    { time: data.uncommitted.availability_notice_time, what: "Uncommitted line availability announced" },
    { time: data.repo.haircut_change_notice_time, what: "Repo haircut changes announced" },
    { time: data.standby.request_time, what: "Standby draw requested" },
    { time: data.uncommitted.request_time, what: "Uncommitted borrowing requested" },
    { time: data.sales.decision_time, what: "Sales decided" },
    { time: data.standby.settlement_time, what: "Borrowed cash arrives" },
    { time: data.uncommitted.settlement_time, what: "Borrowed cash arrives" },
    { time: data.sales.cash_arrival_time, what: "Proceeds of earlier sales arrive" },
    ...data.deadlines.map((d) => ({ time: d.time, what: d.label })),
    { time: data.sales.execution_time, what: "Sales execute at the close" },
  ];
  const deadlines = new Set(data.deadlines.map((d) => d.time));
  const groups = new Map<string, string[]>();
  for (const e of ev) {
    const list = groups.get(e.time) ?? [];
    if (!list.includes(e.what)) list.push(e.what);
    groups.set(e.time, list);
  }
  return [...groups.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([time, items]) => ({ time, items, deadline: deadlines.has(time) }));
}

/** Contract-term cases, one per fund, lender behaviour and market. */
export type TermCase = { key: string; fund: FundKey; funding: FundingKey; market: MarketKey; rows: ContractTermContrast[] };

export function termCases(data: FundingData): TermCase[] {
  const seen = new Map<string, TermCase>();
  for (const c of data.contract_terms) {
    const fund = fundOf(c.configuration);
    const funding = fundingOf(c.funding);
    const market = marketOf(c.market);
    const key = `${fund}|${funding}|${market}`;
    const entry = seen.get(key) ?? { key, fund, funding, market, rows: [] };
    entry.rows.push(c);
    seen.set(key, entry);
  }
  return [...seen.values()];
}

/** Value of a share figure for ordering, with no failure observed as zero. */
export function shareValue(f: Figure): number | null {
  if (f.status === "no_failure_observed") return 0;
  return f.status === "computed" ? f.value : null;
}

/** True when the 95% interval of a change lies wholly on one side of zero. */
export function distinguishable(change: Figure): boolean {
  if (change.status !== "computed" || change.value === null || change.value === 0) return false;
  if (change.lower === undefined || change.upper === undefined) return change.value !== 0;
  return change.lower > 0 || change.upper < 0;
}
