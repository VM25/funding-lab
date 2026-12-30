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
import { expect, test, type Page, type Request } from "@playwright/test";
import { createHash } from "node:crypto";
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
/** The key each dataset figure sits under in its dataset (for example "equityChange" or "rate3m"). */
const keyOf = new WeakMap<object, string>();
function walk(o: unknown, name = "") {
  if (Array.isArray(o)) return o.forEach((x) => walk(x, name));
  if (o && typeof o === "object") {
    const r = o as Record<string, unknown>;
    const src = r.source as { file?: string; field?: string } | undefined;
    if (src && typeof src === "object" && typeof src.file === "string") {
      const key = `${src.file}::${src.field}`;
      if ("value" in r && "unit" in r) {
        if (!byPair.has(key)) byPair.set(key, []);
        byPair.get(key)!.push(r as unknown as Fig);
        keyOf.set(r, name);
      } else if (Array.isArray(r.values)) {
        if (!seriesByPair.has(key)) seriesByPair.set(key, []);
        seriesByPair.get(key)!.push(r as never);
      }
    }
    Object.entries(r).forEach(([k, v]) => walk(v, k));
  }
}
walk(datasets);

/**
 * A signed market move or change (a rate move, the equity index change since the opening), as
 * its dataset key or source field names it; never a share of trials, which carries a trial count.
 */
function isMarketMove(fig: Fig): boolean {
  if (fig.unit !== "share" && fig.unit !== "rate") return false;
  if (fig.trials !== undefined || fig.events !== undefined) return false;
  return /move|change/i.test(`${keyOf.get(fig) ?? ""} ${fig.source.field}`);
}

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
    const series = (seriesByPair.get(`${file}::${m[1]}`) ?? []) as unknown as { values: (number | null)[]; unit: string; status: string; lower?: (number | null)[]; upper?: (number | null)[] }[];
    return series.map((s) => {
      const v = s.values[Number(m[2])] ?? null;
      const f: Fig = { value: v, unit: s.unit, status: v === null ? "not_applicable" : s.status, source: { file, field } };
      const lo = s.lower?.[Number(m[2])];
      const hi = s.upper?.[Number(m[2])];
      if (lo != null && hi != null) Object.assign(f, { lower: lo, upper: hi });
      return f;
    });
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

/** A readable "1 in N" as the site words it (src/ui/gloss.ts readableOneIn and src/charts/gloss.ts twoSig agree): whole under 100, then two significant figures. */
function oneIn(n: number): number {
  if (!Number.isFinite(n) || n <= 0) return 0;
  if (n < 20) return Math.max(1, Math.round(n));
  if (n < 100) return Math.round(n);
  const m = 10 ** (Math.floor(Math.log10(n)) - 1);
  return Math.round(n / m) * m;
}

const int = (t: string) => Number(t.replace(/,/g, ""));

/** Visible text as one line: word joiners dropped, spaces before punctuation (text nodes joined with spaces) closed up. */
function norm(t: string): string {
  return t.replace(/\u2060/g, "").replace(/\s+/g, " ").replace(/\s+([,;:.)])/g, "$1").replace(/\(\s+/g, "(").trim();
}

/** Phrases whose numbers name a setting, a scale or a label rather than the figure; set aside before the figure is read. */
const CONTEXT: RegExp[] = [
  /\b1 in [\d,]+ (?:lower|higher)\b/g, // a quantile named on its chart mark: "1 in 100 lower"
  /\b\d+-day close-out period\b/g, // the close-out period an exposure is measured over
  /\bof opening net asset value of USD [\d,.]+m\b/g, // the opening net asset value a share is taken of
  /\bout of [\d,]+ business days\b/g, // the horizon a day count is out of
  /\(under USD 1 unpaid, ringed\)/g, // the negligible-failure threshold
];
function stripContext(t: string): string {
  return CONTEXT.reduce((acc, re) => acc.replace(re, " "), t).replace(/\s+/g, " ").trim();
}

/** The share a plain reading speaks of: the figure's share, one minus a share still paying read as "failed in", or a count over its trials. */
function readShare(fig: Fig, file: string, field: string, failedIn: boolean): number | undefined {
  if (fig.status === "no_failure_observed") return 0;
  if (fig.value === null || fig.status !== "computed") return undefined;
  if (fig.unit === "share" || fig.unit === "rate") return failedIn ? 1 - fig.value : fig.value;
  const { events, trials } = countOf(fig, file, field);
  if (events !== undefined && trials) return events / trials;
  if (fig.trials) return fig.value / fig.trials;
  return undefined;
}

/**
 * Reads the plain-language parts of a text ("upper bound x", "x of y", "about 1 in N", "about k in 10",
 * "none in N", "every trial", ...) against the figure, consuming each phrase it reads. Returns the issues
 * and the text left over.
 */
function readPhrases(o: Obs, fig: Fig, text: string): { issues: string[]; rest: string } {
  const issues: string[] = [];
  const pct = fig.unit === "share" || fig.unit === "rate";
  const { events, trials } = countOf(fig, o.file, o.field);
  const share = readShare(fig, o.file, o.field, /^failed in\b/.test(text));
  const ub = fig.upper ?? (fig.status === "computed" ? (fig.value ?? undefined) : undefined);
  let t = text;
  const take = (re: RegExp, check: (m: RegExpMatchArray) => string | null) => {
    t = t.replace(re, (...args) => {
      const m = args.slice(0, -2) as unknown as RegExpMatchArray;
      const issue = check(m);
      if (issue) issues.push(issue);
      return " ";
    });
  };
  const needShare = (m: RegExpMatchArray) => (share === undefined ? `(b) "${m[0]}" read with no share to read it from` : null);
  take(/\bupper bound ([−+-]?[\d,]+(?:\.\d+)?)\s*(%|pp)?/gi, (m) => {
    if (fig.upper === undefined) return `(b) bound "${m[0]}" shown but the dataset publishes no upper bound`;
    const tok = tokens(m[1])[0];
    if (!tok || !rounds(tok, scaled(fig.upper, fig.unit)[0])) return `(b) bound "${m[0]}" is not ${fig.upper} (${fig.unit}) correctly rounded`;
    if (pct && m[2] !== "%") return `(b) share bound shown without a percent sign`;
    return null;
  });
  take(/\bat most about 1 in ([\d,]+)/g, (m) => (ub === undefined || ub === null ? `(b) "${m[0]}" with no upper bound` : int(m[1]) !== oneIn(1 / ub) ? `(b) "${m[0]}" is not 1 in ${oneIn(1 / ub)} (bound ${ub})` : null));
  take(/\bat most about (\d+) in 10\b/g, (m) => (ub === undefined || ub === null ? `(b) "${m[0]}" with no upper bound` : int(m[1]) !== Math.round(ub * 10) ? `(b) "${m[0]}" is not ${Math.round(ub * 10)} in 10 (bound ${ub})` : null));
  take(/\b([\d,]+) of ([\d,]+)\b/g, (m) => {
    if (events === undefined || trials === undefined) return `(b) count "${m[0]}" shown but the dataset publishes no event and trial count`;
    return int(m[1]) !== events || int(m[2]) !== trials ? `(b) count "${m[0]}" vs dataset ${events} of ${trials}` : null;
  });
  take(/\bnone in ([\d,]+)/g, (m) => {
    if (trials === undefined) return `(b) "${m[0]}" shown but the dataset publishes no trial count`;
    if (int(m[1]) !== trials) return `(b) "${m[0]}" vs dataset ${trials} trials`;
    return share !== 0 && (events ?? 0) !== 0 ? `(b) "${m[0]}" for a figure with failures` : null;
  });
  take(/\babout ([\d,]+) in ([\d,]+) [a-z ]+, weighted estimate\b/gi, (m) =>
    fig.value === null ? `(b) "${m[0]}" for a figure with no value` : int(m[1]) !== Math.round(fig.value * int(m[2])) ? `(b) "${m[0]}" is not ${Math.round(fig.value * int(m[2]))} in ${m[2]}` : null,
  );
  take(/\bfewer than 1 in 1,000\b/g, (m) => needShare(m) ?? (!(share! > 0 && share! < 0.001) ? `(b) "${m[0]}" for a share of ${share}` : null));
  take(/\babout 19 in 20\b/g, (m) => needShare(m) ?? (share! < 0.95 ? `(b) "${m[0]}" for a share of ${share}` : null));
  take(/\babout 1 in ([\d,]+)/g, (m) => needShare(m) ?? (int(m[1]) !== oneIn(1 / share!) ? `(b) "${m[0]}" is not 1 in ${oneIn(1 / share!)} (share ${share})` : null));
  take(/\babout (\d+) in 10\b/g, (m) => needShare(m) ?? (int(m[1]) !== Math.round(share! * 10) ? `(b) "${m[0]}" is not ${Math.round(share! * 10)} in 10 (share ${share})` : null));
  // readings in words
  if (share !== undefined) {
    if (/\bnearly (?:every|all)\b/.test(t) && share < 0.95) issues.push(`(b) "nearly every" for a share of ${share}`);
    else if (/(?<!nearly )\b(?:every|all) (?:trial|failing|funding|trials)\b|\bevery funding point fails\b/.test(t) && !(share >= 1 - 1e-12 || (events !== undefined && events === trials))) issues.push(`(b) "every" for a share of ${share}`);
    if (/\b(?:none of the|no funding point fails|none observed)\b/.test(t) && share !== 0) issues.push(`(b) "none" for a share of ${share}`);
  }
  return { issues, rest: t.replace(/\s+/g, " ").trim() };
}

/** An element showing one part of a figure: the count against events and trials, the interval against lower and upper, the bound against upper, the plain reading against the share. */
function checkPart(o: Obs, fig: Fig, raw: string): string[] {
  const issues: string[] = [];
  const text = norm(raw);
  const toks = tokens(text);
  const pct = fig.unit === "share" || fig.unit === "rate";
  if (o.part === "count") {
    const { events, trials } = countOf(fig, o.file, o.field);
    // a tally of outcomes per 100 or 1,000 (src/ui/Tally.tsx)
    const tally = text.match(/^Per ([\d,]+) modelled 30-day outcomes: (?:no failure observed; at most about ([\d,]+)|(?:fewer than 1|about ([\d,]+)) with a missed payment; up to ([\d,]+)) at the upper end of the 95% interval\.$/);
    if (tally) {
      const per = int(tally[1]);
      const value = fig.status === "computed" ? (fig.value ?? 0) : 0;
      const exact = value * per;
      const filled = Math.round(exact);
      const partial = filled === 0 && exact > 0;
      const upper = fig.upper !== undefined ? Math.max(filled + (partial ? 1 : 0), Math.round(fig.upper * per)) : filled;
      const outlinedTo = Math.max(upper, fig.upper !== undefined && fig.upper > 0 && upper === 0 ? 1 : 0);
      const nfo = tally[2] !== undefined;
      if (nfo !== (fig.status === "no_failure_observed")) issues.push(`(b) tally "${text}" for status ${fig.status}`);
      if (!nfo && /fewer than 1/.test(text) !== partial) issues.push(`(b) tally "${text}": ${exact} per ${per}`);
      if (tally[3] !== undefined && int(tally[3]) !== filled) issues.push(`(b) tally "about ${tally[3]}" is not ${filled} per ${per}`);
      const up = int(tally[2] ?? tally[4]);
      if (up !== outlinedTo) issues.push(`(b) tally upper "${up}" is not ${outlinedTo} per ${per}`);
      return issues;
    }
    let t = text;
    const sample = t.match(/^No failure observed in a sample of ([\d,]+) [a-z ]+$/);
    if (sample) return int(sample[1]) === trials && (events ?? 0) === 0 ? [] : [`(b) "${text}" vs dataset ${events} of ${trials}`];
    let read = false;
    t = t.replace(/^([\d,]+) negligible failures?\b/, (m0, n) => {
      read = true;
      if (events === undefined || int(n) !== events) issues.push(`(b) "${m0}" vs dataset events ${events}`);
      return " ";
    });
    t = stripContext(t);
    if (/No failure observed/i.test(t) && (events ?? 0) !== 0) issues.push(`(b) "No failure observed" with ${events} events`);
    const r = readPhrases(o, fig, t);
    issues.push(...r.issues);
    if (r.rest !== t) read = true;
    t = r.rest;
    if (/\d/.test(t)) {
      // a bare number: the trials of a figure with no failure ("No missed payment among 2,000 trials") or its events
      const bare = t.match(/^[A-Za-z:,. ]*?([\d,]+)(?: [a-z ]+)?$/);
      if (!bare) issues.push(`(b) count part: unread number in "${text}"`);
      else {
        const n = int(bare[1]);
        if (!(n === events || ((events ?? 0) === 0 && n === trials))) issues.push(`(b) count "${text}" vs dataset ${events} of ${trials}`);
      }
    } else if (!read) issues.push(`(b) count part does not read "x of y": "${text}"`);
    return issues;
  }
  if (o.part === "interval") {
    if (fig.lower === undefined || fig.upper === undefined) return [`(b) interval "${text}" shown but the dataset publishes none`];
    if (fig.lower > fig.upper) issues.push(`dataset interval out of order`);
    // the label "95% interval" and the brackets or trailing words around the range are not part of it
    const range = text
      .replace(/^\(?\s*95% interval\s*/, "")
      .replace(/\)$/, "")
      .replace(/, not distinguishable from no change$/, "")
      .trim();
    const rt = tokens(range);
    if (rt.length !== 2 || !/ to /.test(range)) return [...issues, `(b) interval part does not read "a to b": "${text}"`];
    const [lo, hi] = rt;
    const ends: [typeof lo, number, string][] = [
      [lo, scaled(fig.lower, fig.unit)[0], "lower"],
      [hi, scaled(fig.upper, fig.unit)[0], "upper"],
    ];
    for (const [tok, target, name] of ends) {
      if (!rounds(tok, target)) issues.push(`(b) interval ${name} "${tok.raw}" is not ${name === "lower" ? fig.lower : fig.upper} (${fig.unit}) correctly rounded or signed`);
      else if (fig.unit === "pp" && target > 0 && roundHalfAway(target, tok.decimals) !== 0 && tok.sign !== "+") issues.push(`(b) interval ${name} "${tok.raw}" is a rise shown without a plus sign`);
    }
    if (lo.value > hi.value) issues.push(`(b) interval out of order "${range}"`);
    if (pct && !/%/.test(range)) issues.push(`(b) share interval shown without a percent sign`);
    return issues;
  }
  if (o.part === "bound") {
    if (fig.upper === undefined) return [`(b) bound "${text}" shown but the dataset publishes no upper bound`];
    if (!/\bupper bound /i.test(text)) issues.push(`(b) bound part does not read "upper bound x": "${text}"`);
    const r = readPhrases(o, fig, stripContext(text));
    issues.push(...r.issues);
    if (/\d/.test(r.rest)) issues.push(`(b) bound part: unread number in "${text}"`);
    if (!toks.length) issues.push(`(b) bound "${text}" shows no number`);
    return issues;
  }
  if (o.part === "gloss") {
    // a plain reading of the figure (src/ui/gloss.ts, src/charts/gloss.ts) or words naming it
    if (fig.status === "not_computed" || fig.status === "not_applicable" || fig.status === "unconverged") return issues;
    let t = stripContext(text);
    t = t.replace(/^([\d,]+) cents per dollar$/, (m0, n) => {
      const lent = fig.value === null ? null : /haircut/i.test(o.field) ? 1 - fig.value : fig.value;
      if (lent === null || int(n) !== Math.round(lent * 100)) issues.push(`(b) "${m0}" is not ${lent === null ? "a value" : Math.round(lent * 100)} cents (value ${fig.value})`);
      return " ";
    });
    const r = readPhrases(o, fig, t);
    issues.push(...r.issues);
    if (/\d/.test(r.rest)) {
      // a number left over must be the figure itself, correctly rounded ("1.40 of assets held for each 1.00 of net asset value")
      const left = tokens(r.rest);
      if (fig.value === null || !left.some((k) => scaled(fig.value as number, fig.unit).some((x) => rounds(k, x)))) issues.push(`(b) gloss: no number in "${text}" reads ${fig.value} (${fig.unit})`);
    }
    return issues;
  }
  return [`data-part "${o.part}" is not one of count, interval, bound, gloss`];
}

function checkFigure(o: Obs): string[] {
  const issues: string[] = [];
  const cands = candidates(o.file, o.field);
  if (!cands.length) return [`(a) source pair not in any dataset`];
  const pageValue = o.value === "" ? null : Number(o.value);
  const same = cands.filter((c) => (c.value === null ? pageValue === null : pageValue !== null && Math.abs(c.value - pageValue) <= 1e-12 * Math.max(1, Math.abs(c.value))));
  if (!same.length) return [`(a) data-value ${o.value} not equal to dataset value(s) ${[...new Set(cands.map((c) => c.value))].slice(0, 4).join(", ")}`];
  // several dataset records may publish the same figure; read a part against the one that carries it
  const fits = (c: Fig) => (o.part === "count" ? c.trials !== undefined || c.events !== undefined : o.part === "interval" ? c.lower !== undefined : o.part === "bound" ? c.upper !== undefined : true);
  const fig = same.find((c) => c.status === o.status && fits(c)) ?? same.find((c) => c.status === o.status) ?? same[0];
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

  // a figure drawn as a mark or named in words (for example "None", "Withdrawn", or a chart mark
  // labelled "1 in 100 lower"): no number to read once the numbers of its name are set aside
  const read = stripContext(norm(text));
  if (!/\d/.test(read)) return issues;
  const toks = tokens(read);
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
    // a move in an interest rate is stated in percentage points (value x 100, the same rounding),
    // with its sign; a rate level, and every share, still needs a percent sign
    const ppMove = fig.unit === "rate" && isMarketMove(fig) && /^\s*pp\b/.test(read.slice(hit.index + hit.raw.length));
    if (ppMove) {
      const points = fig.value * 100;
      if (points > 0 && roundHalfAway(points, hit.decimals) !== 0 && hit.sign !== "+") issues.push(`(b) rate rise "${hit.raw}" shown in percentage points without a plus sign`);
    } else if ((fig.unit === "share" || fig.unit === "rate") && !/%|percent/.test(read.slice(hit.index, hit.index + hit.raw.length + 3)) && !/%/.test(read))
      issues.push(`(b) share shown without a percent sign`);
    if (fig.unit === "share" || fig.unit === "rate" || fig.unit === "pp") {
      // a market move below 1e-6 (0.0001%) is zero at any precision the page shows; a share of trials is never let round to zero
      const zero = isMarketMove(fig) ? 1e-6 : 1e-8;
      if (Math.abs(fig.value) > zero && hit.value === 0) issues.push(`(b) non-zero ${fig.unit} ${fig.value} rounds to zero ("${hit.raw}")`);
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
    // selection bars: the conditions control (.mb-conditions, one labelled select per dimension);
    // the earlier radio bar (.mb-selbar) is still read if present
    const bars = Array.from(document.querySelectorAll(".mb-selbar, .mb-conditions")).map((bar) => {
      const label = bar.querySelector(".mb-conditions__name, .mb-visually-hidden")?.textContent || "";
      const status = bar.querySelector(".mb-conditions__status, .mb-selbar__status")?.textContent || "";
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
          name: (s.labels?.[0]?.textContent || "").trim() || "Fund",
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

/** Selection bars (shared selection, crawled through the URL) and the scrubber's play button are not local controls. */
const NOT_LOCAL = ".mb-selbar, .mb-conditions";

/** Requests in flight per page, so a loader is waited on only while something is loading. */
const inflight = new WeakMap<Page, Set<Request>>();
/** States in which a loader (aria-busy) stayed on screen with nothing loading. */
const stuckLoaders = new WeakMap<Page, string[]>();

function trackRequests(page: Page) {
  const pending = new Set<Request>();
  inflight.set(page, pending);
  stuckLoaders.set(page, []);
  page.on("request", (r) => pending.add(r));
  page.on("requestfinished", (r) => pending.delete(r));
  page.on("requestfailed", (r) => pending.delete(r));
}

async function settle(page: Page) {
  const pending = inflight.get(page);
  const t0 = Date.now();
  for (;;) {
    const busy = await page.evaluate(() => document.querySelectorAll('[aria-busy="true"]').length);
    if (!busy) break;
    const elapsed = Date.now() - t0;
    if (elapsed > 15000) break;
    // a loader that stays with no request in flight is not loading anything: stop waiting on it
    if (elapsed > 600 && pending && pending.size === 0) {
      stuckLoaders.get(page)?.push(`${await page.evaluate(() => location.pathname + location.search)} (${busy} busy)`);
      break;
    }
    await page.waitForTimeout(40);
  }
  await page.waitForTimeout(60);
}

/** Opens every closed disclosure in main: "Exact figures" panels and other details, and collapsed toggles. */
async function openAll(page: Page) {
  const n = await page.evaluate(() => {
    let k = 0;
    document.querySelectorAll<HTMLButtonElement>('main button[aria-expanded="false"]').forEach((b) => (b.click(), k++));
    document.querySelectorAll<HTMLDetailsElement>("main details:not([open])").forEach((d) => ((d.open = true), k++));
    return k;
  });
  if (n) await page.waitForTimeout(30);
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

/** Dimension groups each view varies; the groups of the selection bars found on the page are added to these. */
const ROUTES: Record<string, string[][]> = {
  "/": [["fund", "market"]],
  "/funding": [["fund", "funding", "policy"], ["fund", "funding", "market"]],
  "/counterparty": [["fund", "funding", "market", "policy"]],
  "/collateral": [["fund", "funding", "market"]],
  "/stress": [["fund", "funding", "market", "policy"]],
  "/reverse-stress": [["policy"], ["fund"]],
  "/methodology": [[]],
};

/** The dimensions (and their options) of each selection bar on the page: each select's id ends in "-<dimension>". */
async function barGroups(page: Page): Promise<{ dims: string[]; options: Record<string, string[]> }[]> {
  return page.evaluate(() =>
    Array.from(document.querySelectorAll(".mb-conditions")).map((bar) => {
      const dims: string[] = [];
      const options: Record<string, string[]> = {};
      bar.querySelectorAll("select").forEach((s) => {
        const d = s.id.match(/-(fund|funding|market|policy)$/)?.[1];
        if (!d) return;
        dims.push(d);
        options[d] = Array.from(s.options).map((o) => o.value);
      });
      return { dims, options };
    }),
  );
}

function product(dims: string[]): Record<string, string>[] {
  let out: Record<string, string>[] = [{ ...DEFAULT }];
  for (const d of dims) out = out.flatMap((s) => DIMS[d].map((v) => ({ ...s, [d]: v })));
  return out;
}

type Record_ = (state: string) => Promise<string>;

/**
 * Local controls: radios, selects, ranges and pressed buttons outside the selection bars.
 * `fresh(fp)` is true the first time a figure set is met for stepping: a state whose figures
 * are identical to one already stepped is not stepped again.
 */
async function crawlLocal(page: Page, label: string, record: Record_, fresh: (fp: string) => boolean) {
  const groups = await page.evaluate((NOT_LOCAL) =>
    Array.from(document.querySelectorAll("main fieldset"))
      .filter((f) => !f.closest(NOT_LOCAL))
      .map((f, i) => ({ i, values: Array.from(f.querySelectorAll<HTMLInputElement>("input[type=radio]")).filter((x) => !x.disabled).map((x) => x.value), legend: f.querySelector("legend")?.textContent || "" })),
  NOT_LOCAL);
  for (const g of groups) {
    for (const v of g.values) {
      const clicked = await page.evaluate(
        ([i, v, NOT_LOCAL]) => {
          const f = Array.from(document.querySelectorAll("main fieldset")).filter((x) => !x.closest(NOT_LOCAL as string))[i as number];
          const input = f && Array.from(f.querySelectorAll<HTMLInputElement>("input[type=radio]")).find((x) => x.value === v);
          if (!input || input.disabled) return false;
          input.click();
          return true;
        },
        [g.i, v, NOT_LOCAL] as const,
      );
      if (!clicked) continue;
      await settle(page);
      await openAll(page);
      const fp = await record(`${label}; ${g.legend}=${v}`);
      if (fresh(fp)) await stepRanges(page, `${label}; ${g.legend}=${v}`, record);
    }
  }
  const selects = await page.evaluate((NOT_LOCAL) =>
    Array.from(document.querySelectorAll<HTMLSelectElement>("main select"))
      .filter((s) => !s.closest(NOT_LOCAL))
      .map((s, i) => ({ i, label: s.labels?.[0]?.textContent || "", values: Array.from(s.options).filter((o) => !o.disabled).map((o) => o.value) })),
  NOT_LOCAL);
  for (const s of selects) {
    for (const v of s.values) {
      const changed = await page.evaluate(
        ([i, v, NOT_LOCAL]) => {
          const el = Array.from(document.querySelectorAll<HTMLSelectElement>("main select")).filter((x) => !x.closest(NOT_LOCAL as string))[i as number];
          const opt = el && Array.from(el.options).find((o) => o.value === v);
          if (!el || !opt || opt.disabled) return false;
          const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value")!.set!;
          setter.call(el, v);
          el.dispatchEvent(new Event("input", { bubbles: true }));
          el.dispatchEvent(new Event("change", { bubbles: true }));
          return true;
        },
        [s.i, v, NOT_LOCAL] as const,
      );
      if (!changed) continue;
      await settle(page);
      await openAll(page);
      const fp = await record(`${label}; ${s.label}=${v}`);
      if (fresh(fp)) await stepRanges(page, `${label}; ${s.label}=${v}`, record);
    }
  }
  {
    const fp = await record(`${label}; after local choices`);
    if (fresh(fp)) await stepRanges(page, label, record);
  }
  // pressed buttons (policy cards, chart scale and variant toggles, condition maps); not the scrubber's play button
  const PRESSED = `main button[aria-pressed]`;
  const pressed = await page.evaluate(
    ([PRESSED, NOT_LOCAL]) => Array.from(document.querySelectorAll(PRESSED)).filter((b) => !b.closest(NOT_LOCAL) && !b.closest(".mb-scrubber")).map((b, i) => ({ i, text: (b.textContent || b.getAttribute("aria-label") || "").trim().slice(0, 30) })),
    [PRESSED, NOT_LOCAL] as const,
  );
  for (const b of pressed) {
    const clicked = await page.evaluate(
      ([PRESSED, NOT_LOCAL, i]) => {
        const el = Array.from(document.querySelectorAll<HTMLButtonElement>(PRESSED as string)).filter((x) => !x.closest(NOT_LOCAL as string) && !x.closest(".mb-scrubber"))[i as number];
        if (!el || el.disabled) return false;
        el.click();
        return true;
      },
      [PRESSED, NOT_LOCAL, b.i] as const,
    );
    if (!clicked) continue;
    await settle(page);
    await openAll(page);
    await record(`${label}; pressed "${b.text}"`);
  }
  const named = await page.evaluate(() => Array.from(document.querySelectorAll("main button")).filter((b) => /First missed payment/.test(b.textContent || "")).length);
  for (let i = 0; i < named; i++) {
    await page.evaluate((i) => {
      const el = Array.from(document.querySelectorAll<HTMLButtonElement>("main button")).filter((b) => /First missed payment/.test(b.textContent || ""))[i];
      if (el && !el.disabled) el.click();
    }, i);
    await settle(page);
    await record(`${label}; first missed payment`);
  }
}

async function stepRanges(page: Page, label: string, record: Record_) {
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

for (const [route, routeGroups] of Object.entries(ROUTES)) {
  test(`figures on ${route} trace to datasets and read correctly`, async ({ page }) => {
    test.setTimeout(900_000);
    const t0 = Date.now();
    const errors: string[] = [];
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
    page.on("pageerror", (e) => errors.push(String(e)));
    trackRequests(page);
    await page.goto(`${route}?${new URLSearchParams(DEFAULT)}`, { waitUntil: "networkidle" });
    // the view is loaded lazily: wait for its content before reading its selection bars
    await page.waitForSelector("main [data-source-file], main .mb-conditions", { timeout: 30_000 }).catch(() => {});
    await settle(page);
    await openAll(page);

    const seen = new Map<string, Obs>();
    const untagged = new Map<string, { text: string; where: string; state: string }>();
    const avail: { state: string; snap: Pick<Snapshot, "bars" | "unavailableBlocks" | "posters" | "url"> }[] = [];
    const figureSets = new Set<string>();
    const stepped = new Set<string>();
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
      // the state's figure set: every figure's source, value, status, part and text
      const fp = createHash("sha1")
        .update(snap.figures.map((f) => `${f.file}|${f.field}|${f.value}|${f.status}|${f.part}|${f.text}`).sort().join("\n"))
        .digest("hex");
      figureSets.add(fp);
      return fp;
    };
    const fresh = (fp: string) => (stepped.has(fp) ? false : (stepped.add(fp), true));

    // selection states: the route's dimension groups and those of the selection bars on the page
    const bars = await barGroups(page);
    for (const b of bars) for (const [d, opts] of Object.entries(b.options)) for (const o of opts) if (!DIMS[d].includes(o)) DIMS[d].push(o);
    const groups = [...routeGroups, ...bars.map((b) => b.dims)];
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
    const tSel = Date.now();
    // local controls at the default selection, under severe funding and for the most leveraged fund
    for (const sel of [DEFAULT, { ...DEFAULT, funding: "severe" }, { ...DEFAULT, fund: "leverage-6.4" }]) {
      await goSelection(page, route, sel);
      await openAll(page);
      await crawlLocal(page, `selection ${Object.values(sel).join("/")}`, record, fresh);
    }
    const tLocal = Date.now();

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

    // resolved equal: the pair is a dataset figure and data-value equals it; different: the pair
    // is a dataset figure but no value of it equals data-value; unresolvable: the pair is in no dataset
    let equal = 0, different = 0, unresolvable = 0;
    for (const o of seen.values()) {
      const c = candidates(o.file, o.field);
      if (!c.length) unresolvable += 1;
      else {
        const pv = o.value === "" ? null : Number(o.value);
        if (c.some((x) => (x.value === null ? pv === null : pv !== null && Math.abs(x.value - pv) <= 1e-12 * Math.max(1, Math.abs(x.value))))) equal += 1;
        else different += 1;
      }
    }
    const stuck = [...new Set(stuckLoaders.get(page) ?? [])];
    console.log(
      `${route}: ${states} states (${figureSets.size} distinct figure sets; ${done.size} selections ${((tSel - t0) / 1000).toFixed(0)}s, local ${((tLocal - tSel) / 1000).toFixed(0)}s), ` +
        `${seen.size} distinct figure renderings: ${equal} resolved equal, ${different} different, ${unresolvable} unresolvable; ` +
        `${findings.length} issues, ${new Set(availIssues).size} availability issues, ${untagged.size} untagged numeric texts, ${new Set(errors).size} console errors, ${stuck.length} loaders left with nothing loading`,
    );
    if (stuck.length) console.log(`${route}: loaders left with nothing loading: ${stuck.slice(0, 5).join("; ")}`);
    if (OUT) {
      fs.mkdirSync(OUT, { recursive: true });
      const name = route === "/" ? "overview" : route.slice(1);
      fs.writeFileSync(
        path.join(OUT, `${name}.json`),
        JSON.stringify({ route, states, figureSets: figureSets.size, figuresSeen: seen.size, resolvedEqual: equal, different, unresolvable, stuckLoaders: stuck, findings, availIssues: [...new Set(availIssues)], untagged: [...untagged.values()], errors: [...new Set(errors)], avail: route === "/stress" || route === "/counterparty" || route === "/reverse-stress" || route === "/funding" || route === "/" || route === "/collateral" ? avail : [] }, null, 1),
      );
    }
    expect.soft(findings, "figure parity").toEqual([]);
    expect.soft([...new Set(availIssues)], "availability").toEqual([]);
  });
}
