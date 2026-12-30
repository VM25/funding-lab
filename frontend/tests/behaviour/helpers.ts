/* Shared helpers for the behaviour checks (function, layout, accessibility). */
import type { Page } from "@playwright/test";

export const ROUTES = ["/", "/funding", "/counterparty", "/collateral", "/stress", "/reverse-stress", "/methodology"] as const;

export const VIEWPORTS = [
  { name: "375", width: 375, height: 812 },
  { name: "768", width: 768, height: 1024 },
  { name: "1440", width: 1440, height: 900 },
] as const;

export const REPOSITORY = "https://github.com/VM25/funding-lab";

export type Issues = { console: string[]; pageErrors: string[]; failed: string[]; external: string[] };

/** Records console errors, page errors, failed requests and any request leaving the local host. */
export function watch(page: Page): Issues {
  const issues: Issues = { console: [], pageErrors: [], failed: [], external: [] };
  page.on("console", (m) => {
    if (m.type() === "error" || m.type() === "warning") issues.console.push(`${m.type()}: ${m.text()}`);
  });
  page.on("pageerror", (e) => issues.pageErrors.push(String(e)));
  page.on("requestfailed", (r) => {
    // A navigation away aborts in-flight requests; that is not a defect.
    const err = r.failure()?.errorText ?? "";
    if (/ABORTED|cancelled|NS_BINDING_ABORTED/i.test(err)) return;
    issues.failed.push(`${r.url()} ${err}`);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) issues.failed.push(`${r.status()} ${r.url()}`);
  });
  page.on("request", (r) => {
    const u = new URL(r.url());
    if (u.protocol === "data:" || u.protocol === "blob:") return;
    if (!["localhost", "127.0.0.1", "[::1]"].includes(u.hostname)) issues.external.push(r.url());
  });
  return issues;
}

/** Waits until the view has replaced every loading placeholder. */
export async function settle(page: Page) {
  await page.waitForLoadState("networkidle");
  await page.waitForFunction(() => !document.querySelector(".mb-ph,[aria-busy='true']") && !!document.querySelector("main h1"), null, {
    timeout: 20_000,
  });
  await page.evaluate(() => document.fonts.ready);
}

export async function open(page: Page, path: string) {
  await page.goto(path);
  await settle(page);
}

/**
 * Scrolls the page through once, top to bottom, so every section and chart that reveals on
 * scroll has revealed, waits for the entrances to finish, then returns to the top.
 */
export async function revealAll(page: Page) {
  await page.evaluate(async () => {
    const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
    const step = Math.max(200, Math.floor(window.innerHeight * 0.6));
    // The page may grow while it scrolls, so the bottom is read again on every step.
    for (let y = 0; y < document.documentElement.scrollHeight; y += step) {
      window.scrollTo({ top: y, behavior: "instant" });
      await pause(60);
    }
    window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" });
    await pause(60);
  });
  // Section entrances last 0.45s (plus up to 0.2s delay) and chart reveals 0.75s.
  await page.waitForTimeout(1000);
  await page.evaluate(() => window.scrollTo({ top: 0, behavior: "instant" }));
  await page.waitForTimeout(100);
}

export function slug(path: string) {
  return path === "/" ? "overview" : path.slice(1);
}
