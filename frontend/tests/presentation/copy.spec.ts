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

// An action on a control that cannot be operated is given up after this long, never waited on
// until the test times out.
const ACT = 3_000;

// The shared selection bar. Its states are read through the address bar (every selection variant),
// so the local crawl leaves its controls alone.
const SELECTION = ".mb-conditions";

// Upper bound on distinct local controls visited per route; reaching it fails the test rather
// than silently leaving controls unread.
const MAX_CONTROLS = 400;

async function settle(page: Page, pause = 150) {
  await page.waitForLoadState("networkidle", { timeout: 10_000 }).catch(() => {});
  // Wait on a loader only while it is still loading; one that stays is read as it stands.
  if (await page.locator('[aria-busy="true"]').count())
    await page.waitForFunction(() => !document.querySelector('[aria-busy="true"]'), null, { timeout: 2_000 }).catch(() => {});
  await page.waitForTimeout(pause);
}

type Control = { idx: number; key: string; kind: "select" | "radio" | "range" | "button"; values: string[] };

/** Every operable control in main outside the selection bar, in document order, each tagged for locating. */
async function localControls(page: Page): Promise<Control[]> {
  return page.evaluate((selection) => {
    const shown = (el: Element | null | undefined) => {
      if (!el) return false;
      const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== "hidden";
    };
    const text = (s: string | null | undefined) => (s ?? "").replace(/\s+/g, " ").trim();
    const out: { idx: number; key: string; kind: "select" | "radio" | "range" | "button"; values: string[] }[] = [];
    const count = new Map<string, number>();
    document.querySelectorAll("[data-copy-crawl]").forEach((el) => el.removeAttribute("data-copy-crawl"));
    for (const el of Array.from(document.querySelectorAll("main select, main input[type=radio], main input[type=range], main button"))) {
      if (el.closest(selection)) continue;
      const e = el as HTMLInputElement & HTMLSelectElement & HTMLButtonElement;
      if (e.disabled) continue;
      const label = text(e.getAttribute("aria-label")) || text(e.labels?.[0]?.innerText) || e.name || e.id;
      let kind: Control["kind"];
      let name: string;
      let values: string[] = [];
      if (el.tagName === "SELECT") {
        if (!shown(el)) continue;
        kind = "select";
        name = label;
        values = Array.from(e.options).filter((o) => !o.disabled).map((o) => o.value);
      } else if (el.tagName === "BUTTON") {
        if (!shown(el)) continue;
        kind = "button";
        name = text(e.getAttribute("aria-label")) || text(e.innerText);
      } else if (e.type === "radio") {
        if (!shown(el) && !Array.from(e.labels ?? []).some(shown)) continue;
        kind = "radio";
        name = `${e.name}=${e.value}`;
      } else {
        if (!shown(el)) continue;
        kind = "range";
        name = label;
        const min = Number(e.min || 0);
        const max = Number(e.max || 100);
        const step = Number(e.step) > 0 ? Number(e.step) : 1;
        for (let v = min; v <= max; v += step) values.push(String(v));
      }
      const base = `${kind} ${name}`;
      const n = (count.get(base) ?? 0) + 1;
      count.set(base, n);
      const idx = out.length;
      el.setAttribute("data-copy-crawl", String(idx));
      out.push({ idx, key: n > 1 ? `${base} (${n})` : base, kind, values });
    }
    return out;
  }, SELECTION);
}

for (const route of ROUTES) {
  test(`copy ${route}`, async ({ page }) => {
    test.setTimeout(900_000);
    const strings = new Map<string, string>();
    const heads = new Map<string, string>();
    const states = new Set<string>();
    // Reads the visible text of the current state; a state whose text is identical to one already
    // read adds nothing and is skipped.
    const read = async (where: string) => {
      const list = await collect(page);
      const sig = list.join("\n");
      if (states.has(sig)) return;
      states.add(sig);
      for (const s of list) if (!strings.has(s)) strings.set(s, where);
      for (const h of await headings(page)) if (!heads.has(h)) heads.set(h, where);
    };
    const open = async (path: string) => {
      await page.goto(path);
      await page.locator("main h1").first().waitFor({ timeout: 30_000 });
      await settle(page);
    };

    for (const variant of SELECTION_VARIANTS) {
      const where = `url ${variant || "(default)"}`;
      await open(route + variant);
      await read(where);
      // The selection bar opened: its labels and the closing control.
      const toggles = page.locator(`main ${SELECTION} button[aria-expanded="false"]`);
      for (let i = await toggles.count(); i > 0; i--) {
        await toggles.first().click({ timeout: ACT }).catch(() => {});
        await page.waitForTimeout(60);
      }
      await read(`${where}, conditions open`);
    }

    // In-page states from the default selection: every local control, every value, in document
    // order; controls that appear or change their name along the way are visited too.
    await open(route);
    const visited = new Set<string>();
    let overflow = false;
    const back = async () => {
      if (new URL(page.url()).pathname !== route) await open(route);
    };
    for (;;) {
      const next = (await localControls(page)).find((c) => !visited.has(c.key));
      if (!next) break;
      if (visited.size >= MAX_CONTROLS) {
        overflow = true;
        break;
      }
      visited.add(next.key);
      const at = () => page.locator(`[data-copy-crawl="${next.idx}"]`);
      if (next.kind === "select") {
        for (const v of next.values) {
          // Locate the select again for each option: a re-render may replace it.
          const c = (await localControls(page)).find((x) => x.key === next.key);
          if (!c) break;
          await page.locator(`[data-copy-crawl="${c.idx}"]`).selectOption(v, { timeout: ACT }).catch(() => {});
          await settle(page);
          await read(`${next.key} = ${v}`);
        }
      } else if (next.kind === "radio") {
        await at().check({ force: true, timeout: ACT }).catch(() => {});
        await settle(page);
        await read(next.key);
      } else if (next.kind === "range") {
        for (const v of next.values) {
          const c = (await localControls(page)).find((x) => x.key === next.key);
          if (!c) break;
          await page.locator(`[data-copy-crawl="${c.idx}"]`).fill(v, { timeout: ACT }).catch(() => {});
          await page.waitForTimeout(30);
          await read(`${next.key} = ${v}`);
        }
      } else {
        await at().click({ timeout: ACT }).catch(() => {});
        await page.waitForTimeout(60);
        await read(next.key);
      }
      await back();
    }

    const hits = check(strings);
    const longHeads = [...heads].filter(([h]) => h.split(/\s+/).filter(Boolean).length > 8).map(([h, where]) => ({ heading: h, words: h.split(/\s+/).length, where }));
    fs.mkdirSync(DIR, { recursive: true });
    fs.writeFileSync(path.join(DIR, `${slug(route)}.strings.json`), JSON.stringify([...strings], null, 1));
    fs.writeFileSync(path.join(DIR, `${slug(route)}.hits.json`), JSON.stringify({ hits, longHeads, controls: [...visited] }, null, 1));
    console.log(`${route}: ${states.size} states, ${visited.size} controls, ${strings.size} strings, ${hits.length} rule hits, ${longHeads.length} long headings`);
    expect.soft(overflow, `more than ${MAX_CONTROLS} local controls; not every control was visited`).toBe(false);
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
