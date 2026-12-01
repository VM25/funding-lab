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

export function slug(path: string) {
  return path === "/" ? "overview" : path.slice(1);
}
