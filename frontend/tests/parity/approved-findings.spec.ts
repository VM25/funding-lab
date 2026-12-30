/*
  Approved findings and availability.

  1. The principal statements shown on the site agree with the approved evidence (numbers, not
     wording): the four principal cases by policy, solvency at failure, contract-term effects,
     the optimising policy against the rule policies (gross and net day-30 cash), the tail-law
     result in both directions, the forced dealer default, the reverse-stress frontier and the
     flat-market counts.
  2. Every stress combination without a published cell is not selectable and shows
     "Not computed"; every selectable one has a cell.

  Run from frontend/: npx playwright test tests/parity/approved-findings.spec.ts --project=chromium
*/
import { expect, test, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DATA = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../public/data");

/** Waits until the view has rendered: content in main, no dataset still loading, text no longer changing. */
async function settle(page: Page): Promise<void> {
  await page.waitForFunction(
    () => {
      const m = document.querySelector("main");
      return !!m && m.innerText.trim().length > 0 && !m.querySelector('[aria-busy="true"]');
    },
    undefined,
    { timeout: 45_000 },
  );
  let last = -1;
  for (let i = 0; i < 40; i++) {
    const n = await page.evaluate(() => (document.querySelector("main") as HTMLElement).innerText.length);
    if (n === last) return;
    last = n;
    await page.waitForTimeout(250);
  }
}

/**
  The page as text, every "Exact figures" panel and disclosure opened. First every table in main,
  in page order: a "## <caption>" line, then one line per row with the cells separated by tabs. A
  cell whose figure spans several lines (value, "95% interval a to b", count) contributes each
  line as its own tab-separated part, with the "95% interval " label dropped, so a row reads
  "label<TAB>value<TAB>a to b<TAB>...". Then "## Page" and the whole of main as one line with
  whitespace collapsed, for statements set across several elements ("96 of 96").
*/
async function text(page: Page, url: string): Promise<string> {
  await page.goto(url);
  await settle(page);
  await page.evaluate(() => document.querySelectorAll<HTMLDetailsElement>("main details").forEach((d) => (d.open = true)));
  await settle(page);
  return page.evaluate(() => {
    const main = document.querySelector("main") as HTMLElement;
    const space = (s: string) => s.replace(/[ \u00a0\u202f\u2009]+/g, " ").trim();
    const cell = (c: HTMLElement) =>
      c.innerText
        .split("\n")
        .map(space)
        .filter(Boolean)
        .map((l) => l.replace(/^95% interval /, ""))
        .join("\t");
    const tables = Array.from(main.querySelectorAll("table")).map((table) => {
      const caption = space(document.getElementById(table.getAttribute("aria-labelledby") ?? "")?.textContent ?? "");
      const lines = Array.from(table.querySelectorAll("tr")).map((tr) => Array.from(tr.children).map((c) => cell(c as HTMLElement)).join("\t"));
      return [`## ${caption}`, ...lines].join("\n");
    });
    return [...tables, `## Page ${main.innerText.replace(/\s+/g, " ").trim()}`].join("\n").replace(/\u2212/g, "-");
  });
}

/** Rows of a data table as "label<TAB>cells", by the first cell. */
function row(t: string, label: string): string {
  return t.split("\n").find((l) => l.startsWith(`${label}\t`)) ?? "";
}

/** Every row of every table whose first cell is the label, one per line. */
function rows(t: string, label: string): string {
  return t.split("\n").filter((l) => l.startsWith(`${label}\t`)).join("\n");
}

/** The rows of the table whose caption starts with the given text (header row included). */
function table(t: string, caption: string): string {
  const lines = t.split("\n");
  const start = lines.findIndex((l) => l.startsWith(`## ${caption}`));
  if (start < 0) return "";
  const end = lines.findIndex((l, i) => i > start && l.startsWith("## "));
  return lines.slice(start + 1, end < 0 ? undefined : end).join("\n");
}

/** A money cell ("USD 4.53m") as the bare figure in USD millions ("4.53"), as the earlier tables showed it. */
const millions = (s: string) => s.replace(/(-?)USD (-?[\d,.]+)m/g, "$1$2");

/**
  The two-decimal values a number shown to more decimals can stand for: "+3.675" may be +3.67 or
  +3.68, "-0.524" is -0.52. A number shown to two decimals or fewer stands only for itself.
*/
function twoDecimals(shown: string): string[] {
  const m = /^([+-]?)(\d+)\.(\d{3,})$/.exec(shown);
  if (!m) return [shown];
  const [, sign, whole, frac] = m;
  const k = frac.length;
  const n = Number(whole + frac) * 10; // in units of 10^-(k+1)
  const unit = 10 ** (k - 1); // 10^-2 in the same units
  const round = (x: number) => Math.floor((x + unit / 2) / unit);
  const out = new Set([round(n - 5), round(n + 4)].map((v) => `${sign}${Math.floor(v / 100)}.${String(v % 100).padStart(2, "0")}`));
  return [...out];
}

/**
  True when some line of `t` matches `re` as shown, or with numbers the page now shows to more
  decimals than the approved statement read at the statement's two decimals. The expected
  numbers and their two-decimal rounding are unchanged; the page's added precision is read back
  to them, never the other way round.
*/
function matchesAtTwoDecimals(t: string, re: RegExp): boolean {
  return t.split("\n").some((line) => {
    const parts = line.split(/([+-]?\d+\.\d{3,})/);
    const variants = (i: number): string[] => {
      if (i >= parts.length) return [""];
      const here = i % 2 === 1 ? [parts[i], ...twoDecimals(parts[i])] : [parts[i]];
      const rest = variants(i + 1);
      return here.flatMap((h) => rest.map((r) => h + r));
    };
    return variants(0).some((v) => re.test(v));
  });
}

const sel = (fund: string, funding: string, market: string, policy = "waterfall") => `?fund=${fund}&funding=${funding}&market=${market}&policy=${policy}`;
const H1 = sel("reference", "tightened", "rate-stressed");
const H2 = sel("reference", "severe", "rate-stressed");
const H3 = sel("leverage-6.4", "tightened", "rate-stressed");
const H4 = sel("reference", "tightened", "full-sample");

test("four principal cases by policy", async ({ page }) => {
  test.setTimeout(180_000);
  const cases: [string, Record<string, string>][] = [
    [H1, { "Never sells": "110 of 8,000", Waterfall: "23 of 8,000", Buffer: "2 of 8,000", "Borrowed buffer": "2 of 8,000" }],
    [H2, { "Never sells": "8,000 of 8,000", Waterfall: "1,705 of 8,000", Buffer: "9 of 8,000", "Borrowed buffer": "73 of 8,000" }],
    [H3, { "Never sells": "7,119 of 8,000", Waterfall: "7,107 of 8,000", Buffer: "719 of 8,000", "Borrowed buffer": "2,431 of 8,000" }],
    [H4, { "Never sells": "16 of 8,000", Waterfall: "2 of 8,000", Buffer: "0 of 8,000", "Borrowed buffer": "0 of 8,000" }],
  ];
  for (const [q, expected] of cases) {
    const t = await text(page, `/stress${q}`);
    for (const [policy, count] of Object.entries(expected)) expect.soft(row(t, policy), `${q} ${policy}`).toContain(count);
  }
  // optimising incidence with interval, H1 to H3 (0.38% [0.13, 0.87]; 2.86% [2.21, 3.63]; 32.9% [29.0, 36.9])
  expect.soft(row(await text(page, `/stress${H1}`), "Optimising")).toMatch(/0\.381\d*%.*0\.129\d* to 0\.866\d*%/);
  expect.soft(row(await text(page, `/stress${H2}`), "Optimising")).toMatch(/2\.859%.*2\.214 to 3\.630%/);
  expect.soft(row(await text(page, `/stress${H3}`), "Optimising")).toMatch(/32\.88%.*29\.02 to 36\.91%/);
});

test("solvency at failure", async ({ page }) => {
  const t = await text(page, `/${H1}`);
  expect.soft(t).toContain("96 of 96");
  // now worded "Median net asset value at failure: 0.99 to 1.06 times opening."
  expect.soft(t).toContain("net asset value at failure: 0.99 to 1.06 times opening");
});

test("policy contrasts, H2 and H3", async ({ page }) => {
  const h2 = await text(page, `/collateral${H2}`);
  const r2 = row(h2, "Borrowed buffer against Buffer");
  expect.soft(matchesAtTwoDecimals(r2, /\+0\.80 pp\t\+0\.62 to \+1\.02 pp/), r2).toBe(true);
  const h3 = await text(page, `/collateral${H3}`);
  const r3 = row(h3, "Waterfall against Never sells");
  expect.soft(matchesAtTwoDecimals(r3, /-0\.15 pp\t-0\.52 to \+0\.22 pp/), r3).toBe(true);
});

test("contract terms, H2 waterfall", async ({ page }) => {
  const t = await text(page, `/funding${H2}`);
  const expectations: [string, RegExp][] = [
    ["No standby facility (limit 0 instead of 5)", /21\.31%\t99\.89%/],
    ["Standby limit 10 instead of 5", /21\.31%\t0\.525%\t0\.45%/],
    ["All repo overnight", /21\.31%\t100%/],
    ["All repo term", /21\.31%\t4\.05%\t2\.75%/],
    ["Term renewal notice of 0 days instead of 2", /21\.31%\t100%/],
    ["One-day grace period on dealer obligations", /21\.31%\t16\.99%\t16\.51%/],
    ["Margin received from dealers cannot be reused", /21\.31%\t18\.3%.*-3\.46 to -2\.57 pp/],
  ];
  for (const [label, re] of expectations) expect.soft(row(t, label), label).toMatch(re);
});

test("optimising against rule policies, gross and net day-30 cash", async ({ page }) => {
  // "paired trials" rows are now labelled "paired outcomes"; cells read "USD 4.53m" (gross, then net of last-day financing)
  const cash = (t: string, label: string) => millions(row(t, label));
  const pp = (t: string, label: string, re: RegExp) => expect.soft(matchesAtTwoDecimals(rows(t, label), re), `${label} ${re}\n${rows(t, label)}`).toBe(true);
  const h1 = await text(page, `/collateral${H1}`);
  expect.soft(cash(h1, "Waterfall, paired outcomes")).toMatch(/^Waterfall, paired outcomes\t4\.53\t4\.52(\t|$)/);
  expect.soft(cash(h1, "Optimising, paired with Waterfall")).toMatch(/\t7\.66\t2\.97(\t|$)/);
  expect.soft(cash(h1, "Buffer, paired outcomes")).toMatch(/\t14\.50\t14\.50(\t|$)/);
  pp(h1, "Waterfall", /-0\.22 to \+0\.41 pp/);
  pp(h1, "Buffer", /\+0\.03 to \+0\.68 pp/);
  const h2 = await text(page, `/collateral${H2}`);
  expect.soft(cash(h2, "Waterfall, paired outcomes")).toMatch(/\t1\.12\t1\.08(\t|$)/);
  expect.soft(cash(h2, "Optimising, paired with Waterfall")).toMatch(/\t5\.26\t3\.24(\t|$)/);
  pp(h2, "Waterfall", /-19\.49 to -17\.42 pp/);
  pp(h2, "Buffer", /\+2\.10 to \+3\.45 pp/);
  pp(h2, "Borrowed buffer", /\+1\.36 to \+2\.56 pp/);
  const h3 = await text(page, `/collateral${H3}`);
  const w = cash(h3, "Waterfall, paired outcomes").split("\t");
  const o = cash(h3, "Optimising, paired with Waterfall").split("\t");
  expect.soft(w.length, "Waterfall, paired outcomes row").toBeGreaterThanOrEqual(3);
  expect.soft(o.length, "Optimising, paired with Waterfall row").toBeGreaterThanOrEqual(3);
  expect.soft(Number(o[2]) - Number(w[2])).toBeCloseTo(1.69, 2);
  pp(h3, "Waterfall", /-60\.39 to -52\.53 pp/);
  pp(h3, "Buffer", /\+21\.05 to \+28\.56 pp/);
  pp(h3, "Borrowed buffer", /\+0\.25 to \+9\.37 pp/);
});

test("tail law in both directions", async ({ page }) => {
  const t = await text(page, `/stress${H1}`);
  const up = row(t, "Waterfall, Reference 1.4x, severe lending, rate-stressed");
  expect.soft(matchesAtTwoDecimals(up, /861 of 4,000.*1,008 of 4,000\t\+3\.6[78] pp.*\+2\.49 to \+4\.86 pp/), up).toBe(true);
  const down = row(t, "Buffer, Leverage 6.4x, tightened lending, rate-stressed");
  expect.soft(matchesAtTwoDecimals(down, /340 of 4,000.*263 of 4,000\t-1\.9[23] pp.*-2\.80 to -1\.06 pp/), down).toBe(true);
});

test("forced dealer default", async ({ page }) => {
  const t = await text(page, `/counterparty`);
  const rows = t.split("\n").filter((l) => /^(Full-sample|Rate-stressed) market, (Normal|Tightened) funding, (Waterfall|Buffer), Dependence setting/.test(l));
  expect.soft(rows.length).toBe(16);
  const none = rows.filter((r) => (r.match(/No failure observed/g) ?? []).length === 2).length;
  expect.soft(none).toBe(12);
  const lower = rows.filter((r) => /\t-USD 0\.0\dm/.test(r));
  expect.soft(lower.length).toBe(4);
  expect.soft(lower.every((r) => /Tightened funding, Buffer/.test(r))).toBe(true);
  expect.soft(t).toMatch(/72\.\d+%/);
});

test("reverse stress frontier and search counts", async ({ page }) => {
  const t = await text(page, `/reverse-stress`);
  // The frontier table now shows bare counts. Every funding point has exactly one of the five
  // results, so the five counts are out of their sum, which must be the 192 funding points the
  // page states.
  expect.soft(t).toContain("each of 192 combinations of funding terms");
  const frontier = table(t, "Funding points by result and policy");
  const outOf = (label: string) => {
    const c = row(frontier, label).split("\t");
    const n = c.slice(1, 6).map((v) => Number(v.replace(/,/g, "")));
    const total = n.length === 5 && n.every(Number.isInteger) ? n.reduce((a, b) => a + b, 0) : NaN;
    return { c, of: (v: number) => `${v.toLocaleString("en-US")} of ${total.toLocaleString("en-US")}`, n };
  };
  const w = outOf("Waterfall");
  expect.soft(w.n.map(w.of).join("\t"), row(frontier, "Waterfall")).toBe("36 of 192\t53 of 192\t1 of 192\t24 of 192\t78 of 192");
  expect.soft([w.c[0], w.of(w.n[1]), ...w.c.slice(6, 9)].join("\t")).toBe("Waterfall\t53 of 192\t5.83\t0.83\t6.96");
  const b = outOf("Buffer");
  expect.soft(b.n.map(b.of).join("\t"), row(frontier, "Buffer")).toBe("36 of 192\t0 of 192\t0 of 192\t0 of 192\t156 of 192");
  // Search outcomes: the total, then each count as the page now words it.
  const page638 = t.slice(t.indexOf("## Page"));
  expect.soft(page638).toMatch(
    /Outcome of every search, 638 in all .*Fails with no market shock 163 Failure found 121 No failure found within the searched range 354 2 of 638 searches did not settle\b.* 15 searches switched to the full scan\b.* 40 were repeated with the full scan/,
  );
  for (const s of ["2 of 638", "15 of 475", "0.83%", "2.59%", "348 of 354"]) expect.soft(t, s).toContain(s);
  expect.soft(t).toMatch(/22 exceptions in 3,800 directions/);
});

test("flat-market counts by fund", async ({ page }) => {
  const funds: [string, number[]][] = [
    ["reference", [66, 36, 36, 36]],
    ["cash-20", [42, 0, 0, 0]],
    ["cash-5", [78, 60, 60, 60]],
    ["leverage-6.4", [166, 108, 80, 80, 60]],
    ["leverage-4.4", [116, 36, 36, 36, 66]],
    ["leverage-2.4", [114, 36, 36, 36, 40]],
  ];
  test.setTimeout(180_000);
  for (const [fund, counts] of funds) {
    const t = await text(page, `/collateral${sel(fund, "tightened", "rate-stressed")}`);
    // Exact table: policy, points with a missed payment, of which negligible, funding points.
    const block = table(t, "Funding points with a missed payment on a flat market")
      .split("\n")
      .slice(1)
      .map((l) => l.split("\t"))
      .map((c) => `${c[1]} of ${c[3]}`)
      .join("\n");
    const shown = [...block.matchAll(/^(\d+) of 192$/gm)].map((m) => Number(m[1]));
    expect.soft(shown.slice(0, counts.length), fund).toEqual(counts);
  }
});

test("stress combinations without a cell are not selectable and show Not computed", async ({ page }) => {
  const stress = JSON.parse(fs.readFileSync(path.join(DATA, "stress.json"), "utf8"));
  const cells = new Set<string>(stress.cells.map((c: { key: string }) => c.key));
  const FK: Record<string, string> = { reference: "lev14-cash10", "leverage-2.4": "lev24-cash10", "leverage-4.4": "lev44-cash10", "leverage-6.4": "lev64-cash10", "cash-5": "lev14-cash5", "cash-20": "lev14-cash20" };
  const MK: Record<string, string> = { "full-sample": "full", "rate-stressed": "rate_stressed", "equity-stressed": "equity_stressed" };
  const PK: Record<string, string> = { "never-sells": "no_sales", waterfall: "waterfall", buffer: "buffer", "borrowed-buffer": "borrowed_buffer", optimising: "rolling_horizon" };
  test.setTimeout(400_000);
  await page.goto(`/stress${H1}`);
  await settle(page);
  const problems: string[] = [];
  // The conditions bar is a row of selects; an option without a result reads "(Not computed)" and
  // is disabled, except the option already chosen, which stays enabled and is reported by the
  // bar's status line instead. Each combination is read twice, with waterfall and then buffer
  // chosen, so that every policy option is read at least once while it is not the chosen one.
  for (const current of ["waterfall", "buffer"])
    for (const fund of Object.keys(FK))
      for (const funding of ["normal", "tightened", "severe"])
        for (const market of Object.keys(MK)) {
          await page.evaluate((u) => {
            history.pushState({}, "", u);
            dispatchEvent(new PopStateEvent("popstate"));
          }, `/stress${sel(fund, funding, market, current)}`);
          await page.waitForFunction(
            (want) => {
              const bar = Array.from(document.querySelectorAll("main .mb-conditions")).find((b) =>
                Array.from(b.querySelectorAll("label")).some((l) => l.textContent === "Policy"),
              );
              const value = (name: string) => {
                const label = Array.from(bar?.querySelectorAll("label") ?? []).find((l) => l.textContent === name);
                return (label ? (document.getElementById(label.htmlFor) as HTMLSelectElement | null) : null)?.value;
              };
              return value("Fund") === want[0] && value("Lender behaviour") === want[1] && value("Market") === want[2] && value("Policy") === want[3];
            },
            [fund, funding, market, current],
          );
          const read = await page.evaluate(() => {
            const bar = Array.from(document.querySelectorAll("main .mb-conditions")).find((b) =>
              Array.from(b.querySelectorAll("label")).some((l) => l.textContent === "Policy"),
            );
            const label = Array.from(bar?.querySelectorAll("label") ?? []).find((l) => l.textContent === "Policy");
            const select = label ? (document.getElementById(label.htmlFor) as HTMLSelectElement | null) : null;
            return {
              status: bar?.querySelector(".mb-conditions__status")?.textContent ?? "",
              policies: Array.from(select?.options ?? []).map((o) => ({ value: o.value, disabled: o.disabled, note: o.textContent ?? "", chosen: o.selected })),
            };
          });
          const at = `${fund}/${funding}/${market} with ${current} chosen`;
          if (read.policies.length !== Object.keys(PK).length) problems.push(`${at}: ${read.policies.length} policy options read`);
          for (const p of read.policies) {
            const has = cells.has(`${FK[fund]}|${funding}|${MK[market]}|student_t|${PK[p.value]}`);
            if (p.chosen) {
              if (has === /Not computed/.test(read.status)) problems.push(`${at}/${p.value}: cell ${has ? "exists" : "missing"} but status reads "${read.status}"`);
              continue;
            }
            if (has === p.disabled) problems.push(`${at}/${p.value}: cell ${has ? "exists" : "missing"} but option ${p.disabled ? "disabled" : "enabled"}`);
            if (p.disabled && !/Not computed/.test(p.note)) problems.push(`${at}/${p.value}: disabled without "Not computed"`);
          }
        }
  expect(problems).toEqual([]);
});
