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

async function text(page: Page, url: string): Promise<string> {
  await page.goto(url);
  await page.waitForLoadState("networkidle");
  await page.evaluate(() => {
    document.querySelectorAll<HTMLButtonElement>('main button[aria-expanded="false"]').forEach((b) => b.click());
    document.querySelectorAll<HTMLDetailsElement>("main details").forEach((d) => (d.open = true));
  });
  await page.waitForTimeout(250);
  return page.evaluate(() => (document.querySelector("main") as HTMLElement).innerText.replace(/−/g, "-"));
}

/** Rows of a data table as "label<TAB>cells", by the first cell. */
function row(t: string, label: string): string {
  return t.split("\n").find((l) => l.startsWith(`${label}\t`)) ?? "";
}

/** Every row of every table whose first cell is the label, one per line. */
function rows(t: string, label: string): string {
  return t.split("\n").filter((l) => l.startsWith(`${label}\t`)).join("\n");
}

const sel = (fund: string, funding: string, market: string, policy = "waterfall") => `?fund=${fund}&funding=${funding}&market=${market}&policy=${policy}`;
const H1 = sel("reference", "tightened", "rate-stressed");
const H2 = sel("reference", "severe", "rate-stressed");
const H3 = sel("leverage-6.4", "tightened", "rate-stressed");
const H4 = sel("reference", "tightened", "full-sample");

test("four principal cases by policy", async ({ page }) => {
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
  expect.soft(t).toContain("0.99 to 1.06 times opening net asset value");
});

test("policy contrasts, H2 and H3", async ({ page }) => {
  const h2 = await text(page, `/collateral${H2}`);
  expect.soft(row(h2, "Borrowed buffer against Buffer")).toMatch(/\+0\.80 pp\t\+0\.62 to \+1\.02 pp/);
  const h3 = await text(page, `/collateral${H3}`);
  expect.soft(row(h3, "Waterfall against Never sells")).toMatch(/-0\.15 pp\t-0\.52 to \+0\.22 pp/);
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
  const h1 = await text(page, `/collateral${H1}`);
  expect.soft(row(h1, "Waterfall, paired trials")).toMatch(/^Waterfall, paired trials\t4\.53\t4\.52\t/);
  expect.soft(row(h1, "Optimising, paired with Waterfall")).toMatch(/\t7\.66\t2\.97\t/);
  expect.soft(row(h1, "Buffer, paired trials")).toMatch(/\t14\.50\t14\.50\t/);
  expect.soft(rows(h1, "Waterfall")).toMatch(/-0\.22 to \+0\.41 pp/);
  expect.soft(rows(h1, "Buffer")).toMatch(/\+0\.03 to \+0\.68 pp/);
  const h2 = await text(page, `/collateral${H2}`);
  expect.soft(row(h2, "Waterfall, paired trials")).toMatch(/\t1\.12\t1\.08\t/);
  expect.soft(row(h2, "Optimising, paired with Waterfall")).toMatch(/\t5\.26\t3\.24\t/);
  expect.soft(rows(h2, "Waterfall")).toMatch(/-19\.49 to -17\.42 pp/);
  expect.soft(rows(h2, "Buffer")).toMatch(/\+2\.10 to \+3\.45 pp/);
  expect.soft(rows(h2, "Borrowed buffer")).toMatch(/\+1\.36 to \+2\.56 pp/);
  const h3 = await text(page, `/collateral${H3}`);
  const w = row(h3, "Waterfall, paired trials").split("\t");
  const o = row(h3, "Optimising, paired with Waterfall").split("\t");
  expect.soft(Number(o[2]) - Number(w[2])).toBeCloseTo(1.69, 2);
  expect.soft(rows(h3, "Waterfall")).toMatch(/-60\.39 to -52\.53 pp/);
  expect.soft(rows(h3, "Buffer")).toMatch(/\+21\.05 to \+28\.56 pp/);
  expect.soft(rows(h3, "Borrowed buffer")).toMatch(/\+0\.25 to \+9\.37 pp/);
});

test("tail law in both directions", async ({ page }) => {
  const t = await text(page, `/stress${H1}`);
  expect.soft(row(t, "Reference 1.4x, Severe, Rate-stressed: Waterfall")).toMatch(/861 of 4,000.*1,008 of 4,000\t\+3\.6[78] pp.*\+2\.49 to \+4\.86 pp/);
  expect.soft(row(t, "Leverage 6.4x, Tightened, Rate-stressed: Buffer")).toMatch(/340 of 4,000.*263 of 4,000\t-1\.9[23] pp.*-2\.80 to -1\.06 pp/);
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
  expect.soft(row(t, "Waterfall")).toContain("36 of 192\t53 of 192\t1 of 192\t24 of 192\t78 of 192");
  expect.soft(t).toContain("Waterfall\t53 of 192\t5.83\t0.83\t6.96");
  expect.soft(row(t, "Buffer")).toContain("36 of 192\t0 of 192\t0 of 192\t0 of 192\t156 of 192");
  for (const s of ["121 of 638", "163 of 638", "354 of 638", "2 of 638", "15 of 638", "40 of 638", "15 of 475", "0.83%", "2.59%", "348 of 354"]) expect.soft(t, s).toContain(s);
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
  for (const [fund, counts] of funds) {
    const t = await text(page, `/collateral${sel(fund, "tightened", "rate-stressed")}`);
    const block = t.slice(t.indexOf("Funding points with a missed payment, flat market"));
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
  await page.goto(`/stress${H1}`);
  await page.waitForLoadState("networkidle");
  const problems: string[] = [];
  for (const fund of Object.keys(FK))
    for (const funding of ["normal", "tightened", "severe"])
      for (const market of Object.keys(MK)) {
        await page.evaluate((u) => {
          history.pushState({}, "", u);
          dispatchEvent(new PopStateEvent("popstate"));
        }, `/stress${sel(fund, funding, market)}`);
        await page.waitForFunction(
          ([f, fu, m]) => {
            const bar = Array.from(document.querySelectorAll(".mb-selbar")).find((b) => /Fund, funding, market and policy/.test(b.querySelector(".mb-visually-hidden")?.textContent ?? ""));
            const checked = Array.from(bar?.querySelectorAll<HTMLInputElement>("input[type=radio]:checked") ?? []).map((i) => i.value);
            return (bar?.querySelector("select") as HTMLSelectElement | null)?.value === f && checked.includes(fu) && checked.includes(m);
          },
          [fund, funding, market],
        );
        const policies = await page.evaluate(() => {
          const bar = Array.from(document.querySelectorAll(".mb-selbar")).find((b) => /Fund, funding, market and policy/.test(b.textContent ?? "") || /Fund, funding, market and policy/.test(b.querySelector(".mb-visually-hidden")?.textContent ?? ""));
          const fs = Array.from(bar?.querySelectorAll("fieldset") ?? []).find((f) => f.querySelector("legend")?.textContent === "Policy");
          return Array.from(fs?.querySelectorAll<HTMLInputElement>("input[type=radio]") ?? []).map((i) => ({ value: i.value, disabled: i.disabled, note: i.labels?.[0]?.textContent ?? "" }));
        });
        for (const p of policies) {
          const has = cells.has(`${FK[fund]}|${funding}|${MK[market]}|student_t|${PK[p.value]}`);
          if (has === p.disabled) problems.push(`${fund}/${funding}/${market}/${p.value}: cell ${has ? "exists" : "missing"} but option ${p.disabled ? "disabled" : "enabled"}`);
          if (p.disabled && !/Not computed/.test(p.note)) problems.push(`${fund}/${funding}/${market}/${p.value}: disabled without "Not computed"`);
        }
      }
  expect(problems).toEqual([]);
});
