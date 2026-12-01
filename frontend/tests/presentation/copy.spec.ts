/*
  Copy check: every visible string on every route, in its default state and in the states a
  reader can reach (selection variants, every select option, every radio, every range step,
  every button, every disclosure opened), plus accessible names, titles, alt text, the page
  title and the display strings of the published datasets. Each string is tested against the
  public-presentation rules; every hit is written to copy/<route>.hits.json for judgement.
*/
import { test, expect, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { check } from "./rules";
import { OUT, ROUTES, SELECTION_VARIANTS, slug } from "./routes";

const DIR = path.join(OUT, "copy");

async function collect(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const out: string[] = [];
    document.querySelectorAll("details").forEach((d) => d.setAttribute("open", ""));
    const body = document.body.innerText;
    for (const line of body.split(/\n+/)) out.push(line);
    const attrs = ["aria-label", "title", "alt", "aria-description", "placeholder", "aria-valuetext", "aria-roledescription"];
    for (const a of attrs) document.querySelectorAll(`[${a}]`).forEach((el) => out.push(el.getAttribute(a) ?? ""));
    document.querySelectorAll("svg title, svg desc, svg text, option, caption, .mb-visually-hidden").forEach((el) => out.push(el.textContent ?? ""));
    document.querySelectorAll("[aria-labelledby]").forEach((el) => {
      const ids = (el.getAttribute("aria-labelledby") ?? "").split(/\s+/);
      out.push(ids.map((id) => document.getElementById(id)?.textContent ?? "").join(" "));
    });
    out.push(document.title);
    out.push(document.querySelector('meta[name="description"]')?.getAttribute("content") ?? "");
    return out.map((s) => s.replace(/\s+/g, " ").trim()).filter((s) => /[A-Za-z]/.test(s));
  });
}

async function headings(page: Page): Promise<string[]> {
  return page.evaluate(() =>
    Array.from(document.querySelectorAll("h1,h2,h3,h4,h5,h6,[role=heading]")).map((h) => (h as HTMLElement).innerText.replace(/\s+/g, " ").trim()),
  );
}

async function settle(page: Page) {
  await page.waitForLoadState("networkidle").catch(() => {});
  await page.waitForTimeout(150);
}

for (const route of ROUTES) {
  test(`copy ${route}`, async ({ page }) => {
    test.setTimeout(900_000);
    const strings = new Map<string, string>();
    const heads = new Map<string, string>();
    const add = (list: string[], where: string) => {
      for (const s of list) if (!strings.has(s)) strings.set(s, where);
    };
    const addHeads = async (where: string) => {
      for (const h of await headings(page)) if (!heads.has(h)) heads.set(h, where);
    };

    for (const variant of SELECTION_VARIANTS) {
      await page.goto(route + variant);
      await page.locator("main h1").first().waitFor();
      await settle(page);
      add(await collect(page), `url ${variant || "(default)"}`);
      await addHeads(`url ${variant || "(default)"}`);
    }

    // In-page states from the default selection.
    await page.goto(route);
    await page.locator("main h1").first().waitFor();
    await settle(page);

    const selects = await page.locator("main select").count();
    for (let i = 0; i < selects; i++) {
      const sel = page.locator("main select").nth(i);
      const values = await sel.locator("option:not([disabled])").evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));
      for (const v of values) {
        await sel.selectOption(v).catch(() => {});
        await settle(page);
        add(await collect(page), `select #${i} = ${v}`);
        await addHeads(`select #${i} = ${v}`);
      }
    }

    let radios = await page.locator("main input[type=radio]:not([disabled])").count();
    for (let i = 0; i < radios; i++) {
      const r = page.locator("main input[type=radio]:not([disabled])").nth(i);
      if (!(await r.count())) break;
      const label = await r.evaluate((el) => (el as HTMLInputElement).name + "=" + (el as HTMLInputElement).value);
      await r.check({ force: true }).catch(() => {});
      await settle(page);
      add(await collect(page), `radio ${label}`);
      await addHeads(`radio ${label}`);
      radios = await page.locator("main input[type=radio]:not([disabled])").count();
    }

    const ranges = await page.locator("main input[type=range]").count();
    for (let i = 0; i < ranges; i++) {
      const r = page.locator("main input[type=range]").nth(i);
      const { min, max } = await r.evaluate((el) => ({ min: Number((el as HTMLInputElement).min || 0), max: Number((el as HTMLInputElement).max || 100) }));
      for (let v = min; v <= max; v++) {
        await r.fill(String(v)).catch(() => {});
        await page.waitForTimeout(30);
        add(await collect(page), `range #${i} = ${v}`);
      }
    }

    const buttons = await page.locator("main button:visible").count();
    const limit = Math.min(buttons, 260);
    for (let i = 0; i < limit; i++) {
      const b = page.locator("main button:visible").nth(i);
      if (!(await b.count())) break;
      const name = ((await b.getAttribute("aria-label")) ?? (await b.innerText().catch(() => ""))).slice(0, 60);
      await b.click({ timeout: 2000 }).catch(() => {});
      await page.waitForTimeout(60);
      add(await collect(page), `button "${name}"`);
      await addHeads(`button "${name}"`);
    }

    const hits = check(strings);
    const longHeads = [...heads].filter(([h]) => h.split(/\s+/).filter(Boolean).length > 8).map(([h, where]) => ({ heading: h, words: h.split(/\s+/).length, where }));
    fs.mkdirSync(DIR, { recursive: true });
    fs.writeFileSync(path.join(DIR, `${slug(route)}.strings.json`), JSON.stringify([...strings], null, 1));
    fs.writeFileSync(path.join(DIR, `${slug(route)}.hits.json`), JSON.stringify({ hits, longHeads }, null, 1));
    console.log(`${route}: ${strings.size} strings, ${hits.length} rule hits, ${longHeads.length} long headings`);
    expect.soft(longHeads, "headings over 8 words").toEqual([]);
    expect.soft(hits.filter((h) => h.rule === "dash" || h.rule === "placeholder"), "dashes and placeholders").toEqual([]);
  });
}

test("copy datasets", async () => {
  const dataDir = path.resolve(process.cwd(), "public/data");
  const SKIP = new Set(["status", "field", "file", "unit", "key", "url", "format"]);
  const strings = new Map<string, string>();
  const walk = (o: unknown, where: string, k?: string) => {
    if (Array.isArray(o)) o.forEach((v, i) => walk(v, `${where}[${i}]`, k));
    else if (o && typeof o === "object") for (const [kk, v] of Object.entries(o)) walk(v, `${where}.${kk}`, kk);
    else if (typeof o === "string" && !SKIP.has(k ?? "") && /[A-Za-z]/.test(o)) {
      if (!strings.has(o)) strings.set(o, where);
    }
  };
  for (const f of fs.readdirSync(dataDir).filter((f) => f.endsWith(".json"))) {
    walk(JSON.parse(fs.readFileSync(path.join(dataDir, f), "utf8")), f);
  }
  const hits = check(strings);
  fs.mkdirSync(DIR, { recursive: true });
  fs.writeFileSync(path.join(DIR, `datasets.strings.json`), JSON.stringify([...strings], null, 1));
  fs.writeFileSync(path.join(DIR, `datasets.hits.json`), JSON.stringify({ hits }, null, 1));
  console.log(`datasets: ${strings.size} strings, ${hits.length} rule hits`);
  expect.soft(hits.filter((h) => h.rule === "dash" || h.rule === "placeholder")).toEqual([]);
});
