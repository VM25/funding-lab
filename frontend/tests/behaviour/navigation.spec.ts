/*
  Navigation and the shared selection: links mark the current view, the selection travels in the
  address, survives reload and back/forward, invalid or uncomputed deep links stay usable,
  unknown routes show the not-found view, titles and focus follow route changes.
*/
import { expect, test } from "@playwright/test";
import { ROUTES, open, settle, watch } from "./helpers";

const NAV = [
  ["Overview", "/"],
  ["Funding", "/funding"],
  ["Counterparty", "/counterparty"],
  ["Collateral", "/collateral"],
  ["Stress", "/stress"],
  ["Reverse stress", "/reverse-stress"],
  ["Methodology", "/methodology"],
] as const;

test("every navigation link opens its view, marks it current, sets the title and moves focus", async ({ page }) => {
  const issues = watch(page);
  await open(page, "/");
  await expect(page).toHaveTitle(/MarginBound/);
  let previous = "/";
  for (const [name, path] of [...NAV.slice(1), NAV[0]]) {
    await page.locator("header nav").getByRole("link", { name, exact: true }).click();
    await expect(page).toHaveURL(new RegExp(`${path === "/" ? "/(\\?|$)" : path}`));
    await settle(page);
    const current = page.locator("header nav a[aria-current='page']");
    await expect(current).toHaveCount(1);
    await expect(current).toHaveText(name);
    if (path !== "/") await expect(page).toHaveTitle(`${name} | MarginBound`);
    else await expect(page).toHaveTitle(/^MarginBound/);
    // Focus moves to the main region (or inside it), never left on the old link.
    const focusInMain = await page.evaluate(() => !!document.activeElement?.closest("main") || document.activeElement?.id === "main");
    if (path !== previous) expect(focusInMain, `focus after navigating to ${path}`).toBe(true);
    previous = path;
    expect(await page.evaluate(() => window.scrollY), `scrolled to top on ${path}`).toBe(0);
  }
  expect(issues.console).toEqual([]);
  expect(issues.pageErrors).toEqual([]);
});

test("selection persists across views, reload and back/forward", async ({ page }) => {
  await open(page, "/stress");
  // Change lender behaviour and policy with the conditions bar at the top of the view (one native
  // select per dimension; the selected option's label is what the reader sees).
  const bar = page.locator(".mb-opening .mb-conditions");
  await expect(bar).toHaveCount(1);
  const funding = bar.getByRole("combobox", { name: "Lender behaviour", exact: true });
  const policy = bar.getByRole("combobox", { name: "Policy", exact: true });
  await funding.selectOption("severe");
  await expect(funding).toHaveValue("severe");
  await expect(funding.locator("option:checked")).toHaveText(/^Severe/);
  await policy.selectOption("buffer");
  await expect(policy).toHaveValue("buffer");
  await expect(policy.locator("option:checked")).toHaveText(/^Buffer$/);
  await expect(page).toHaveURL(/funding=severe/);
  await expect(page).toHaveURL(/policy=buffer/);
  const url = new URL(page.url());

  // Navigation links carry the selection.
  for (const [name] of NAV) {
    const href = await page.locator("header nav").getByRole("link", { name, exact: true }).getAttribute("href");
    expect(href, `${name} link carries the selection`).toContain("funding=severe");
    expect(href).toContain("policy=buffer");
  }
  await page.locator("header nav").getByRole("link", { name: "Collateral", exact: true }).click();
  await settle(page);
  await expect(page).toHaveURL(/\/collateral\?.*funding=severe/);
  // The view's own conditions bar shows the selection made on the other view.
  const collateralFunding = page.locator(".mb-opening .mb-conditions").getByRole("combobox", { name: "Lender behaviour", exact: true });
  await expect(collateralFunding).toHaveValue("severe");
  await expect(collateralFunding.locator("option:checked")).toHaveText(/^Severe/);

  await page.reload();
  await settle(page);
  await expect(page).toHaveURL(/policy=buffer/);
  await expect(collateralFunding).toHaveValue("severe");
  await expect(collateralFunding.locator("option:checked")).toHaveText(/^Severe/);

  await page.goBack();
  await settle(page);
  await expect(page).toHaveURL(new RegExp(`/stress\\?`));
  expect(new URL(page.url()).searchParams.get("funding")).toBe(url.searchParams.get("funding"));
  await expect(policy).toHaveValue("buffer");
  await expect(policy.locator("option:checked")).toHaveText(/^Buffer$/);
  await page.goForward();
  await settle(page);
  await expect(page).toHaveURL(/\/collateral\?.*policy=buffer/);
});

test("garbage selection values fall back to the default and the page works", async ({ page }) => {
  const issues = watch(page);
  for (const route of ROUTES) {
    await open(page, `${route}?fund=zzz&funding=&market=%3Cb%3E&policy=42`);
    await expect(page.locator("main h1")).toHaveCount(1);
    await expect(page.locator(".mb-loaderror")).toHaveCount(0);
  }
  expect(issues.pageErrors).toEqual([]);
  expect(issues.console).toEqual([]);
});

/** Each view: every uncomputed combination reachable by URL must say so and offer a way out. */
const FUNDS = ["reference", "leverage-2.4", "leverage-4.4", "leverage-6.4", "cash-5", "cash-20"];
const FUNDINGS = ["normal", "tightened", "severe"];
const MARKETS = ["full-sample", "rate-stressed", "equity-stressed"];
const POLICIES = ["never-sells", "waterfall", "buffer", "borrowed-buffer", "optimising"];

test("uncomputed deep links show Not computed with a way to a computed result", async ({ page }) => {
  test.setTimeout(240_000);
  // Read the real slugs from the page to stay in step with the labels: the stress view's opening
  // conditions bar has one labelled native select per dimension.
  await open(page, "/stress");
  const slugs = await page.evaluate(() => {
    const bar = document.querySelector(".mb-opening .mb-conditions");
    const vals = (label: string) => {
      const select = [...(bar?.querySelectorAll<HTMLSelectElement>("select") ?? [])].find(
        (s) => document.querySelector(`label[for="${CSS.escape(s.id)}"]`)?.textContent?.trim() === label,
      );
      return [...(select?.options ?? [])].map((o) => o.value);
    };
    return { fund: vals("Fund"), funding: vals("Lender behaviour"), market: vals("Market"), policy: vals("Policy") };
  });
  // The sweep must run over the slugs the page actually offers.
  expect(slugs.fund, "fund options in the stress conditions bar").toEqual(FUNDS);
  expect(slugs.funding, "lender behaviour options in the stress conditions bar").toEqual(FUNDINGS);
  expect(slugs.market, "market options in the stress conditions bar").toEqual(MARKETS);
  expect(slugs.policy, "policy options in the stress conditions bar").toEqual(POLICIES);
  const funds = slugs.fund;
  const fundings = slugs.funding;
  const markets = slugs.market;
  const policies = slugs.policy;

  const dead: string[] = [];
  await open(page, "/");
  for (const route of ROUTES) {
    await open(page, route);
    for (const fund of funds)
      for (const funding of fundings)
        for (const policy of policies) {
          const market = markets[(funds.indexOf(fund) + fundings.indexOf(funding)) % markets.length];
          // Client-side navigation (same as following a shared link inside the site) keeps the sweep fast.
          const target = `${route}?fund=${fund}&funding=${funding}&market=${market}&policy=${policy}`;
          await page.evaluate((t) => {
            window.history.pushState({}, "", t);
            window.dispatchEvent(new PopStateEvent("popstate"));
          }, target);
          await page
            .waitForFunction(
              (path) => location.pathname === path && !document.querySelector(".mb-ph,[aria-busy='true']") && document.querySelectorAll("main h1").length === 1,
              route,
              { timeout: 5_000 },
            )
            .catch(() => undefined);
          await page.waitForTimeout(30);
          const state = await page.evaluate(() => {
            // An option the reader can move to: enabled and not the one already chosen (the bar
            // disables every other option that has no published result).
            const otherEnabled = (root: Element) =>
              [...root.querySelectorAll<HTMLSelectElement>(".mb-conditions select")].reduce(
                (n, s) => n + [...s.options].filter((o) => !o.disabled && o.value !== s.value).length,
                0,
              );
            // The opening of the view (the old top statement) holds the answer and its conditions.
            const st = document.querySelector(".mb-opening") ?? document.querySelector("main")!;
            const status = [...st.querySelectorAll(".mb-conditions__status")].map((s) => s.textContent?.trim() ?? "").join(" ").trim();
            const unavailable = !!st.querySelector(".mb-unavailable");
            // A way out: an enabled option to move to, or a button or link in the opening. The
            // bar's own Change/Done toggle only opens the bar, so it does not count.
            const enabled = otherEnabled(st);
            const buttons = st.querySelectorAll("button:not(:disabled):not(.mb-conditions__toggle), a[href]").length;
            // Every section's conditions bar that says Not computed must itself offer a way out.
            const stuckBars = [...document.querySelectorAll("main .mb-conditions")]
              .filter((bar) => (bar.querySelector(".mb-conditions__status")?.textContent?.trim() ?? "") !== "")
              .filter((bar) => otherEnabled(bar) + bar.querySelectorAll(".mb-conditions__way button:not(:disabled)").length === 0)
              .map((bar) => bar.querySelector(".mb-conditions__name")?.textContent?.trim() ?? "?");
            return { status, unavailable, enabled, buttons, stuckBars, h1: document.querySelectorAll("main h1").length, error: !!document.querySelector(".mb-loaderror") };
          });
          const where = `${route}?fund=${fund}&funding=${funding}&market=${market}&policy=${policy}`;
          if (state.h1 !== 1 || state.error) dead.push(`${where}: view did not draw (${JSON.stringify(state)})`);
          if ((state.status || state.unavailable) && state.enabled + state.buttons === 0) dead.push(`${where}: Not computed with no way out`);
          for (const name of state.stuckBars) dead.push(`${where}: "${name}" bar says Not computed with no way out`);
        }
  }
  expect(dead).toEqual([]);
});

test("unknown routes show the not-found view with a way back", async ({ page }) => {
  const issues = watch(page);
  for (const path of ["/does-not-exist", "/funding/extra", "/stress%20x"]) {
    await open(page, path);
    await expect(page.locator("main h1")).toHaveCount(1);
    await expect(page).toHaveTitle(/Page not found \| MarginBound/);
    await expect(page.locator("main a[href^='/']").first()).toBeVisible();
    if (path !== "/funding/extra") await expect(page.locator("header nav a[aria-current='page']")).toHaveCount(0);
  }
  expect(issues.pageErrors).toEqual([]);
  expect(issues.console.filter((c) => !/404/.test(c))).toEqual([]);
});

test("skip link is the first stop and moves focus to the main region", async ({ page, browserName }) => {
  test.skip(browserName === "webkit", "WebKit on macOS leaves links out of the Tab order unless the system keyboard setting is changed");
  await open(page, "/funding");
  // In the development build React StrictMode runs the route effect twice and focuses <main> on
  // first load; start from the top of the document as a fresh visitor would.
  await page.evaluate(() => {
    document.body.tabIndex = -1;
    document.body.focus();
    document.body.removeAttribute("tabindex");
  });
  await page.keyboard.press("Tab");
  const skip = page.locator("a.mb-skip");
  await expect(skip).toBeFocused();
  await expect(skip).toBeVisible();
  await page.keyboard.press("Enter");
  await expect(page.locator("main#main")).toBeFocused();
  await page.keyboard.press("Tab");
  expect(await page.evaluate(() => !!document.activeElement?.closest("main"))).toBe(true);
});
