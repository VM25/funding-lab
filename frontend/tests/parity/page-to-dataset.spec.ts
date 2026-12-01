/*
  Page to dataset parity.

  Visits every public route in a representative set of states (every option of every selection
  dimension each view varies, every local control, step controls at several positions, data
  tables and disclosures opened) and, for every element carrying data-source-file:
    (a) the pair (file, field) is a figure of some dataset and data-value equals its value;
    (b) the visible text is a correct formatting of data-value for the unit.
  Also lists numbers shown outside any tagged element (candidates for untraceable figures),
  and checks that combinations marked as not computed are not selectable and show no result.

  Run from frontend/: npx playwright test tests/parity --project=chromium
  Set PARITY_OUT to a directory to keep the collected observations as JSON.
*/
import { expect, test, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DATA_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../public/data");
const OUT = process.env.PARITY_OUT;

type Fig = {
  value: number | null;
  unit: string;
  status: string;
  source: { file: string; field: string };
  lower?: number;
  upper?: number;
  events?: number;
  trials?: number;
};

// Datasets --------------------------------------------------------------------------------

const datasets: Record<string, unknown> = {};
for (const f of fs.readdirSync(DATA_DIR)) if (f.endsWith(".json")) datasets[f] = JSON.parse(fs.readFileSync(path.join(DATA_DIR, f), "utf8"));

const byPair = new Map<string, Fig[]>();
const seriesByPair = new Map<string, { values: (number | null)[]; unit: string; status: string }[]>();
function walk(o: unknown) {
  if (Array.isArray(o)) return o.forEach(walk);
  if (o && typeof o === "object") {
    const r = o as Record<string, unknown>;
    const src = r.source as { file?: string; field?: string } | undefined;
    if (src && typeof src === "object" && typeof src.file === "string") {
      const key = `${src.file}::${src.field}`;
      if ("value" in r && "unit" in r) {
        if (!byPair.has(key)) byPair.set(key, []);
        byPair.get(key)!.push(r as unknown as Fig);
      } else if (Array.isArray(r.values)) {
        if (!seriesByPair.has(key)) seriesByPair.set(key, []);
        seriesByPair.get(key)!.push(r as never);
      }
    }
    Object.values(r).forEach(walk);
  }
}
walk(datasets);

/** Candidate dataset figures for a page element. */
function candidates(file: string, field: string): Fig[] {
  const direct = byPair.get(`${file}::${field}`);
  if (direct) return direct;
  // a day of a published series: "<field>, day N" (stress) or "<field>[N]" (counterparty)
  const b = field.match(/^(.*)\[(\d+)\]$/);
  if (b && seriesByPair.has(`${file}::${b[1]}`)) {
    const series = seriesByPair.get(`${file}::${b[1]}`) as unknown as { values: (number | null)[]; unit: string; status: string; lower?: (number | null)[]; upper?: (number | null)[] }[];
    return series.map((s) => {
      const v = s.values[Number(b[2])] ?? null;
      const f: Fig = { value: v, unit: s.unit, status: v === null ? "not_computed" : s.status, source: { file, field } };
      const lo = s.lower?.[Number(b[2])];
      const hi = s.upper?.[Number(b[2])];
      if (lo != null && hi != null) Object.assign(f, { lower: lo, upper: hi });
      return f;
    });
  }
  // a whole published series (a line or its end label): any of its values, no text check
  if (seriesByPair.has(`${file}::${field}`)) {
    return seriesByPair.get(`${file}::${field}`)!.flatMap((s) => s.values.map((v) => ({ value: v, unit: "series", status: s.status, source: { file, field } })));
  }
  // the trial count of a figure, cited as "<field> trials"
  const t = field.match(/^(.*) trials$/);
  if (t && byPair.has(`${file}::${t[1]}`)) {
    return byPair.get(`${file}::${t[1]}`)!.map((f) => ({ value: f.trials ?? null, unit: "count", status: f.status, source: { file, field }, note: "trials" }) as Fig);
  }
  const m = field.match(/^(.*), day (\d+)$/);
  if (m) {
    const series = seriesByPair.get(`${file}::${m[1]}`) ?? [];
    return series.map((s) => ({ value: s.values[Number(m[2])] ?? null, unit: s.unit, status: (s.values[Number(m[2])] ?? null) === null ? "not_applicable" : s.status, source: { file, field } }));
  }
  return [];
}

// Formatting ------------------------------------------------------------------------------

const NUM = /([+−-]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?/g;

function tokens(raw: string) {
  const text = raw.replace(/([\u2212-])USD /g, "USD $1");
  const out: { sign: string; value: number; decimals: number; raw: string; index: number }[] = [];
  for (const m of text.matchAll(NUM)) {
    const sign = m[1] === "−" || m[1] === "-" ? -1 : 1;
    const value = sign * Number(`${m[2].replace(/,/g, "")}${m[3] ? "." + m[3] : ""}`);
    out.push({ sign: m[1], value, decimals: m[3]?.length ?? 0, raw: m[0], index: m.index ?? 0 });
  }
  return out;
}

function scaled(value: number, unit: string): number[] {
  switch (unit) {
    case "share":
    case "rate":
    case "pp":
      return [value * 100];
    default:
      return [value];
  }
}

/**
 * Round half away from zero on the decimal value, the rule of the shared formatter
 * (src/ui/format.ts): twelve significant digits first remove floating-point noise, so
 * 0.089875 * 100 rounds to 8.988 at three decimals.
 */
function roundHalfAway(abs: number, digits: number): number {
  if (!Number.isFinite(abs)) return abs;
  const [mantissa, exp] = Number(abs.toPrecision(12)).toExponential().split("e");
  const shifted = Math.round(Number(`${mantissa}e${Number(exp) + digits}`));
  return Number(`${shifted}e${-digits}`);
}

/** True when the token is the value correctly rounded at the token's own precision. */
function rounds(tok: { value: number; decimals: number }, target: number): boolean {
  const expected = roundHalfAway(Math.abs(target), tok.decimals);
  const shown = Math.abs(tok.value);
  if (Math.abs(shown - expected) > 1e-9 * Math.max(1, expected)) return false;
  if (expected !== 0 && Math.sign(tok.value) !== Math.sign(target)) return false;
  return true;
}

type Obs = {
  route: string;
  state: string;
  file: string;
  field: string;
  value: string;
  status: string;
  text: string;
  tag: string;
  poster: boolean;
  /** data-part: "count", "interval" or "bound" when the element shows only that part of the figure. */
  part: string;
};

/** Events and trials behind a figure: its own, or two separate dataset figures cited as "<events> over <trials>". */
function countOf(fig: Fig, file: string, field: string): { events?: number; trials?: number } {
  const zero = fig.status === "no_failure_observed" || (fig.status === "computed" && fig.value === 0);
  let events = fig.events ?? (zero ? 0 : undefined);
  let trials = fig.trials;
  const over = field.match(/^(.*) over (.*)$/);
  if (over) {
    const e = byPair.get(`${file}::${over[1]}`)?.[0]?.value;
    const t = byPair.get(`${file}::${over[2]}`)?.[0]?.value;
    if (events === undefined && e != null) events = e;
    if (trials === undefined && t != null) trials = t;
  }
  return { events, trials };
}

/** An element showing one part of a figure: the count against events and trials, the interval against lower and upper, the bound against upper. */
function checkPart(o: Obs, fig: Fig, text: string): string[] {
  const issues: string[] = [];
  const toks = tokens(text);
  const pct = fig.unit === "share" || fig.unit === "rate";
  if (o.part === "count") {
    const m = text.match(/^([\d,]+) of ([\d,]+)$/);
    if (!m) return [`(b) count part does not read "x of y": "${text}"`];
    const { events, trials } = countOf(fig, o.file, o.field);
    if (events === undefined || trials === undefined) return [`(b) count "${m[0]}" shown but the dataset publishes no event and trial count`];
    const e = Number(m[1].replace(/,/g, ""));
    const t = Number(m[2].replace(/,/g, ""));
    if (e !== events || t !== trials) issues.push(`(b) count "${m[0]}" vs dataset ${events} of ${trials}`);
    return issues;
  }
  if (o.part === "interval") {
    if (fig.lower === undefined || fig.upper === undefined) return [`(b) interval "${text}" shown but the dataset publishes none`];
    if (fig.lower > fig.upper) issues.push(`dataset interval out of order`);
    if (toks.length !== 2 || !/ to /.test(text)) return [...issues, `(b) interval part does not read "a to b": "${text}"`];
    const [lo, hi] = toks;
    const ends: [typeof lo, number, string][] = [
      [lo, scaled(fig.lower, fig.unit)[0], "lower"],
      [hi, scaled(fig.upper, fig.unit)[0], "upper"],
    ];
    for (const [tok, target, name] of ends) {
      if (!rounds(tok, target)) issues.push(`(b) interval ${name} "${tok.raw}" is not ${name === "lower" ? fig.lower : fig.upper} (${fig.unit}) correctly rounded or signed`);
      else if (fig.unit === "pp" && target > 0 && roundHalfAway(target, tok.decimals) !== 0 && tok.sign !== "+") issues.push(`(b) interval ${name} "${tok.raw}" is a rise shown without a plus sign`);
    }
    if (lo.value > hi.value) issues.push(`(b) interval out of order "${text}"`);
    if (pct && !/%/.test(text)) issues.push(`(b) share interval shown without a percent sign`);
    return issues;
  }
  if (o.part === "bound") {
    if (fig.upper === undefined) return [`(b) bound "${text}" shown but the dataset publishes no upper bound`];
    if (!/^upper bound /.test(text)) issues.push(`(b) bound part does not read "upper bound x": "${text}"`);
    if (toks.length !== 1 || !rounds(toks[0], scaled(fig.upper, fig.unit)[0])) issues.push(`(b) bound "${text}" is not ${fig.upper} (${fig.unit}) correctly rounded`);
    if (pct && !/%/.test(text)) issues.push(`(b) share bound shown without a percent sign`);
    return issues;
  }
  return [`data-part "${o.part}" is not one of count, interval, bound`];
}

function checkFigure(o: Obs): string[] {
  const issues: string[] = [];
  const cands = candidates(o.file, o.field);
  if (!cands.length) return [`(a) source pair not in any dataset`];
  const pageValue = o.value === "" ? null : Number(o.value);
  const same = cands.filter((c) => (c.value === null ? pageValue === null : pageValue !== null && Math.abs(c.value - pageValue) <= 1e-12 * Math.max(1, Math.abs(c.value))));
  if (!same.length) return [`(a) data-value ${o.value} not equal to dataset value(s) ${[...new Set(cands.map((c) => c.value))].slice(0, 4).join(", ")}`];
  const fig = same.find((c) => c.status === o.status) ?? same[0];
  if (fig.status !== o.status) issues.push(`data-status ${o.status} vs dataset ${fig.status}`);
  const text = o.text.replace(/\s+/g, " ").trim();
  if (!text || fig.unit === "series") return issues;
  if (o.part) return issues.concat(checkPart(o, fig, text));
  // the approved zero-failure wording: "No failure observed" with the count "0 of <trials>",
  // for a figure with no failure (status no_failure_observed, or computed at 0 with zero events)
  if (
    fig.trials !== undefined &&
    (fig.events ?? 0) === 0 &&
    (fig.status === "no_failure_observed" || (fig.status === "computed" && fig.value === 0)) &&
    text === `No failure observed 0 of ${fig.trials.toLocaleString("en-US")}`
  )
    return issues;
  if (/No failure observed/i.test(text) && !(fig.events === 0 || fig.value === 0 || fig.status === "no_failure_observed"))
    issues.push(`"No failure observed" with value ${fig.value}, events ${fig.events}`);
  if (/No failure observed/i.test(text) && fig.status === "no_failure_observed" && (fig.events ?? 0) > 0)
    issues.push(`"No failure observed" with ${fig.events} events`);
  if (/Not computed/.test(text) && !(fig.status === "not_computed" || fig.value === null)) issues.push(`"Not computed" shown for a computed value ${fig.value}`);
  if (fig.status === "not_computed" && !/Not computed/.test(text) && !/not modelled|No result/i.test(text)) issues.push(`status not_computed but text does not say "Not computed"`);
  if (fig.value === null || fig.status !== "computed") return issues;

  // a figure drawn as a mark or named in words (for example "None", "Withdrawn"): no number to read
  if (!/\d/.test(text)) return issues;
  const toks = tokens(text);
  const targets = scaled(fig.value, fig.unit);
  const hits = toks.filter((t) => targets.some((s) => rounds(t, s)));
  const hit = hits.sort((x, y) => y.decimals - x.decimals || Math.abs(y.value) - Math.abs(x.value))[0];
  if (!hit) {
    const near = toks.find((t) => targets.some((s) => Math.abs(Math.abs(t.value) - Math.abs(s)) <= 10 ** -t.decimals));
    if (near) issues.push(`(b) "${near.raw}" is not ${fig.value} (${fig.unit}) correctly rounded or signed`);
    else if (fig.unit === "pp" && toks.some((t) => rounds(t, fig.value as number)) && Math.abs(fig.value) >= 0.0005)
      issues.push(`(b) percentage-point value shown unscaled (fraction ${fig.value} shown as points)`);
    else issues.push(`(b) no number in text matches ${fig.value} (${fig.unit})`);
  } else {
    if ((fig.unit === "share" || fig.unit === "rate") && !/%|percent/.test(text.slice(hit.index, hit.index + hit.raw.length + 3)) && !/%/.test(text))
      issues.push(`(b) share shown without a percent sign`);
    if (fig.unit === "share" || fig.unit === "rate" || fig.unit === "pp") {
      if (Math.abs(fig.value) > 1e-8 && hit.value === 0) issues.push(`(b) non-zero ${fig.unit} ${fig.value} rounds to zero ("${hit.raw}")`);
    }
    if (fig.unit === "usd_m" && Math.abs(fig.value) >= 0.005 && hit.value === 0) issues.push(`(b) non-zero amount rounds to zero`);
  }
  // intervals in order
  const iv = text.match(/([+−-]?[\d,.]+)%?\s*(?:pp)?\s+to\s+([+−-]?[\d,.]+)/);
  if (iv) {
    const a = Number(iv[1].replace(/[,+]/g, "").replace("−", "-"));
    const b = Number(iv[2].replace(/[,+]/g, "").replace("−", "-"));
    if (Number.isFinite(a) && Number.isFinite(b) && a > b) issues.push(`(b) interval out of order "${iv[0]}"`);
  }
  if (fig.lower !== undefined && fig.upper !== undefined && fig.lower > fig.upper) issues.push(`dataset interval out of order`);
  // counts "x of y"
  const of = text.match(/([\d,]+) of ([\d,]+)/);
  if (of && fig.events !== undefined && fig.trials !== undefined) {
    const e = Number(of[1].replace(/,/g, ""));
    const t = Number(of[2].replace(/,/g, ""));
    if (t === fig.trials && e !== fig.events) issues.push(`(b) count "${of[0]}" vs events ${fig.events} of ${fig.trials}`);
  }
  return issues;
}

// Collection ------------------------------------------------------------------------------

type Snapshot = {
  figures: Omit<Obs, "route" | "state">[];
  untagged: { text: string; where: string }[];
  bars: { label: string; status: string; dims: { name: string; selected: string; options: { value: string; disabled: boolean; text: string }[] }[] }[];
  unavailableBlocks: number;
  posters: { status: string; value: string; field: string }[];
  url: string;
};

async function snapshot(page: Page): Promise<Snapshot> {
  return page.evaluate(() => {
    const figures = Array.from(document.querySelectorAll<HTMLElement | SVGElement>("[data-source-file]")).map((el) => {
      const parts: string[] = [];
      const tw = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
      for (let t = tw.nextNode(); t; t = tw.nextNode()) parts.push(t.textContent || "");
      let text = parts.join(" ").replace(/\s+/g, " ").trim();
      if (!text) text = el.getAttribute("aria-label") || "";
      return {
        file: el.getAttribute("data-source-file") || "",
        field: el.getAttribute("data-source-field") || "",
        value: el.getAttribute("data-value") || "",
        status: el.getAttribute("data-status") || "",
        text,
        tag: el.tagName.toLowerCase(),
        poster: el.classList.contains("mb-n--poster"),
        part: el.getAttribute("data-part") || "",
      };
    });
    const untagged: { text: string; where: string }[] = [];
    const main = document.querySelector("main") || document.body;
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const t = (n.textContent || "").trim();
      if (!/\d/.test(t)) continue;
      const el = n.parentElement;
      if (!el || el.closest("[data-source-file]") || el.closest("script,style,noscript")) continue;
      if (el.closest("nav")) continue;
      if (el.closest(".mb-ax")) continue;
      const hidden = el.closest("[hidden]") || (el as HTMLElement).offsetParent === null && !el.closest("svg");
      const section = el.closest("section,figure,header,footer,table,form,fieldset,[role=group]");
      const heading = section?.querySelector("h1,h2,h3,figcaption,caption,legend")?.textContent?.trim().slice(0, 60) ?? "";
      untagged.push({ text: t.slice(0, 200), where: `${el.tagName.toLowerCase()}${el.className && typeof el.className === "string" ? "." + el.className.split(" ")[0] : ""} in "${heading}"${hidden ? " (hidden)" : ""}${main.contains(el) ? "" : " (outside main)"}` });
    }
    const bars = Array.from(document.querySelectorAll(".mb-selbar")).map((bar) => {
      const label = bar.querySelector(".mb-visually-hidden")?.textContent || "";
      const status = bar.querySelector(".mb-selbar__status")?.textContent || "";
      const dims: { name: string; selected: string; options: { value: string; disabled: boolean; text: string }[] }[] = [];
      bar.querySelectorAll("fieldset").forEach((fs) => {
        const inputs = Array.from(fs.querySelectorAll<HTMLInputElement>("input[type=radio]"));
        dims.push({
          name: fs.querySelector("legend")?.textContent || "",
          selected: inputs.find((i) => i.checked)?.value || "",
          options: inputs.map((i) => ({ value: i.value, disabled: i.disabled, text: (i.labels?.[0]?.textContent || "").trim() })),
        });
      });
      bar.querySelectorAll("select").forEach((s) => {
        dims.push({
          name: "Fund",
          selected: s.value,
          options: Array.from(s.options).map((o) => ({ value: o.value, disabled: o.disabled, text: o.textContent || "" })),
        });
      });
      return { label, status, dims };
    });
    const posters = Array.from(document.querySelectorAll(".mb-n--poster")).map((p) => ({
      status: p.getAttribute("data-status") || "",
      value: p.getAttribute("data-value") || "",
      field: p.getAttribute("data-source-field") || "",
    }));
    return { figures, untagged, bars, unavailableBlocks: document.querySelectorAll(".mb-unavailable").length, posters, url: location.pathname + location.search };
  });
}

async function settle(page: Page) {
  await page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), undefined, { timeout: 15000 }).catch(() => {});
  await page.waitForTimeout(60);
}

async function openAll(page: Page) {
  await page.evaluate(() => {
    document.querySelectorAll<HTMLButtonElement>('main button[aria-expanded="false"]').forEach((b) => b.click());
    document.querySelectorAll<HTMLDetailsElement>("main details").forEach((d) => (d.open = true));
  });
  await page.waitForTimeout(30);
}

async function goSelection(page: Page, route: string, sel: Record<string, string>) {
  const qs = new URLSearchParams(sel).toString();
  await page.evaluate((url) => {
    history.pushState({}, "", url);
    dispatchEvent(new PopStateEvent("popstate"));
  }, `${route}?${qs}`);
  await settle(page);
}

const DIMS: Record<string, string[]> = {
  fund: ["reference", "leverage-2.4", "leverage-4.4", "leverage-6.4", "cash-5", "cash-20"],
  funding: ["normal", "tightened", "severe"],
  market: ["full-sample", "rate-stressed", "equity-stressed"],
  policy: ["never-sells", "waterfall", "buffer", "borrowed-buffer", "optimising"],
};
const DEFAULT: Record<string, string> = { fund: "reference", funding: "tightened", market: "rate-stressed", policy: "waterfall" };

/** Dimension groups each view varies (from its selection bars). */
const ROUTES: Record<string, string[][]> = {
  "/": [["fund", "market"]],
  "/funding": [["fund", "funding", "policy"], ["fund", "funding", "market"]],
  "/counterparty": [["fund", "funding", "market", "policy"]],
  "/collateral": [["fund", "funding", "market"]],
  "/stress": [["fund", "funding", "market", "policy"]],
  "/reverse-stress": [["policy"], ["fund"]],
  "/methodology": [[]],
};

function product(dims: string[]): Record<string, string>[] {
  let out: Record<string, string>[] = [{ ...DEFAULT }];
  for (const d of dims) out = out.flatMap((s) => DIMS[d].map((v) => ({ ...s, [d]: v })));
  return out;
}

/** Local controls: radios outside selection bars, selects outside them, ranges, pressed buttons. */
async function crawlLocal(page: Page, label: string, record: (state: string) => Promise<void>) {
  const groups = await page.evaluate(() =>
    Array.from(document.querySelectorAll("main fieldset"))
      .filter((f) => !f.closest(".mb-selbar"))
      .map((f, i) => ({ i, values: Array.from(f.querySelectorAll<HTMLInputElement>("input[type=radio]")).filter((x) => !x.disabled).map((x) => x.value), legend: f.querySelector("legend")?.textContent || "" })),
  );
  for (const g of groups) {
    for (const v of g.values) {
      const clicked = await page.evaluate(
        ([i, v]) => {
          const f = Array.from(document.querySelectorAll("main fieldset")).filter((x) => !x.closest(".mb-selbar"))[i as number];
          const input = f && Array.from(f.querySelectorAll<HTMLInputElement>("input[type=radio]")).find((x) => x.value === v);
          if (!input || input.disabled) return false;
          input.click();
          return true;
        },
        [g.i, v] as const,
      );
      if (!clicked) continue;
      await settle(page);
      await openAll(page);
      await record(`${label}; ${g.legend}=${v}`);
      // step controls inside this state
    }
  }
  const selects = await page.evaluate(() =>
    Array.from(document.querySelectorAll("main select"))
      .filter((s) => !s.closest(".mb-selbar"))
      .map((s, i) => ({ i, label: (s as HTMLSelectElement).labels?.[0]?.textContent || "", values: Array.from((s as HTMLSelectElement).options).filter((o) => !o.disabled).map((o) => o.value) })),
  );
  for (const s of selects) {
    for (const v of s.values) {
      const loc = page.locator("main select:not(.mb-selbar select)").nth(s.i);
      await loc.selectOption(v).catch(() => {});
      await settle(page);
      await openAll(page);
      await record(`${label}; ${s.label}=${v}`);
      await stepRanges(page, `${label}; ${s.label}=${v}`, record);
    }
  }
  await stepRanges(page, label, record);
  const pressed = await page.evaluate(() => Array.from(document.querySelectorAll("main button[aria-pressed]")).map((b, i) => ({ i, text: (b.textContent || "").trim().slice(0, 30) })));
  for (const b of pressed) {
    await page.locator("main button[aria-pressed]").nth(b.i).click().catch(() => {});
    await settle(page);
    await openAll(page);
    await record(`${label}; pressed "${b.text}"`);
  }
  const named = await page.evaluate(() => Array.from(document.querySelectorAll("main button")).filter((b) => /First missed payment/.test(b.textContent || "")).length);
  for (let i = 0; i < named; i++) {
    await page.locator("main button", { hasText: "First missed payment" }).nth(i).click().catch(() => {});
    await settle(page);
    await record(`${label}; first missed payment`);
  }
}

async function stepRanges(page: Page, label: string, record: (state: string) => Promise<void>) {
  const ranges = await page.evaluate(() => Array.from(document.querySelectorAll<HTMLInputElement>("main input[type=range]")).map((r) => ({ min: Number(r.min), max: Number(r.max) })));
  for (let i = 0; i < ranges.length; i++) {
    const { min, max } = ranges[i];
    const positions = [...new Set([min, min + 1, Math.round(min + (max - min) / 4), Math.round((min + max) / 2), Math.round(min + (3 * (max - min)) / 4), max - 1, max])];
    for (const pos of positions) {
      await page.evaluate(
        ([i, pos]) => {
          const r = document.querySelectorAll<HTMLInputElement>("main input[type=range]")[i as number];
          if (!r) return;
          const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
          setter.call(r, String(pos));
          r.dispatchEvent(new Event("input", { bubbles: true }));
          r.dispatchEvent(new Event("change", { bubbles: true }));
        },
        [i, pos] as const,
      );
      await page.waitForTimeout(40);
      await record(`${label}; step ${pos}`);
    }
  }
}

// Tests -----------------------------------------------------------------------------------

type Finding = { route: string; state: string; file: string; field: string; value: string; part: string; text: string; issue: string };

for (const [route, groups] of Object.entries(ROUTES)) {
  test(`figures on ${route} trace to datasets and read correctly`, async ({ page }) => {
    test.setTimeout(900_000);
    const errors: string[] = [];
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(`${route}?${new URLSearchParams(DEFAULT)}`);
    await settle(page);
    await openAll(page);

    const seen = new Map<string, Obs>();
    const untagged = new Map<string, { text: string; where: string; state: string }>();
    const avail: { state: string; snap: Pick<Snapshot, "bars" | "unavailableBlocks" | "posters" | "url"> }[] = [];
    let states = 0;
    const record = async (state: string) => {
      states += 1;
      const snap = await snapshot(page);
      for (const f of snap.figures) {
        const key = `${f.file}|${f.field}|${f.value}|${f.part}|${f.text}`;
        if (!seen.has(key)) seen.set(key, { ...f, route, state });
      }
      for (const u of snap.untagged) {
        const key = `${u.text}|${u.where}`;
        if (!untagged.has(key)) untagged.set(key, { ...u, state });
      }
      avail.push({ state, snap: { bars: snap.bars, unavailableBlocks: snap.unavailableBlocks, posters: snap.posters, url: snap.url } });
    };

    // selection states
    const done = new Set<string>();
    for (const g of groups) {
      for (const sel of product(g)) {
        const k = JSON.stringify(sel);
        if (done.has(k)) continue;
        done.add(k);
        await goSelection(page, route, sel);
        await openAll(page);
        await record(`selection ${Object.values(sel).join("/")}`);
      }
    }
    // local controls at the default selection and under severe funding
    for (const sel of [DEFAULT, { ...DEFAULT, funding: "severe" }, { ...DEFAULT, fund: "leverage-6.4" }]) {
      await goSelection(page, route, sel);
      await openAll(page);
      await crawlLocal(page, `selection ${Object.values(sel).join("/")}`, record);
    }

    // checks
    const findings: Finding[] = [];
    for (const o of seen.values()) for (const issue of checkFigure(o)) findings.push({ route, state: o.state, file: o.file, field: o.field, value: o.value, part: o.part, text: o.text.slice(0, 160), issue });

    // availability: a disabled option is labelled not computed; an unavailable selection shows no answer figure
    const availIssues: string[] = [];
    for (const a of avail) {
      for (const bar of a.snap.bars) {
        for (const d of bar.dims) {
          for (const o of d.options) if (o.disabled && !/Not computed/.test(o.text)) availIssues.push(`${a.state}: disabled option ${d.name}=${o.value} not labelled "Not computed"`);
          const sel = d.options.find((o) => o.value === d.selected);
          if (sel?.disabled && !/Not computed/.test(bar.status)) availIssues.push(`${a.state}: selected option ${d.name}=${d.selected} has no result but the bar does not say so`);
        }
        if (/Not computed/.test(bar.status) && a.snap.unavailableBlocks === 0) availIssues.push(`${a.state} (${bar.label}): selection not computed but no "Not computed" block shown`);
      }
    }

    if (OUT) {
      fs.mkdirSync(OUT, { recursive: true });
      const name = route === "/" ? "overview" : route.slice(1);
      fs.writeFileSync(
        path.join(OUT, `${name}.json`),
        JSON.stringify({ route, states, figuresSeen: seen.size, findings, availIssues: [...new Set(availIssues)], untagged: [...untagged.values()], errors: [...new Set(errors)], avail: route === "/stress" || route === "/counterparty" || route === "/reverse-stress" || route === "/funding" || route === "/" || route === "/collateral" ? avail : [] }, null, 1),
      );
    }
    console.log(`${route}: ${states} states, ${seen.size} distinct figure renderings, ${findings.length} issues, ${new Set(availIssues).size} availability issues, ${untagged.size} untagged numeric texts, ${new Set(errors).size} console errors`);
    expect.soft(findings, "figure parity").toEqual([]);
    expect.soft([...new Set(availIssues)], "availability").toEqual([]);
  });
}
