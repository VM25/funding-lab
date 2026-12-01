/*
  Controls on every view, with pointer and with keyboard alone: selection bars, data-table
  toggles, disclosures, day steppers (Funding, Stress), the funding-point map and failure-path
  follow (Reverse stress), the topic index (Methodology). Also a full Tab walk per view: focus is
  always visible, never trapped, and reaches the footer.
*/
import { expect, test, type Page } from "@playwright/test";
import { ROUTES, open, watch } from "./helpers";

async function focusedInfo(page: Page) {
  return page.evaluate(() => {
    const el = document.activeElement as HTMLElement | null;
    if (!el || el === document.body) return null;
    const visible = (e: Element) => {
      const cs = getComputedStyle(e);
      const outline = cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 1;
      const shadow = cs.boxShadow !== "none";
      return outline || shadow;
    };
    // Visually hidden native inputs show focus on their label.
    const label = el.id ? document.querySelector(`label[for="${CSS.escape(el.id)}"]`) : null;
    const ok = visible(el) || (!!label && visible(label)) || (!!el.closest("label") && visible(el.closest("label")!));
    // Contrast of the focus outline against what lies behind it (the nearest opaque background).
    const parse = (c: string) => (c.match(/[\d.]+/g) ?? []).map(Number);
    const L = (c: number[]) => {
      const f = (x: number) => ((x /= 255) <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
      return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]);
    };
    const target = (label && visible(label) && !visible(el) ? label : el) as HTMLElement;
    let bg = [255, 255, 255];
    for (let e: Element | null = target.parentElement; e; e = e.parentElement) {
      const c = parse(getComputedStyle(e).backgroundColor);
      if (c.length >= 3 && (c.length < 4 || c[3] > 0.5)) {
        bg = c;
        break;
      }
    }
    const oc = parse(getComputedStyle(target).outlineColor);
    const [hi, lo] = [L(oc), L(bg)].sort((a, b) => b - a);
    const focusContrast = getComputedStyle(target).outlineStyle === "none" ? 99 : (hi + 0.05) / (lo + 0.05);
    const r = el.getBoundingClientRect();
    return {
      focusContrast: Math.round(focusContrast * 100) / 100,
      bg: `rgb(${bg.slice(0, 3).join(",")})`,
      tag: el.tagName.toLowerCase(),
      text: (el.getAttribute("aria-label") ?? el.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 60),
      ok,
      inFooter: !!el.closest("footer"),
      onScreen: r.width > 0 && r.height > 0,
    };
  });
}

for (const route of ROUTES) {
  test(`tab walk ${route}: focus visible, no trap, reaches the footer`, async ({ page, browserName }) => {
    test.skip(browserName === "webkit", "WebKit on macOS leaves links out of the Tab order unless the system keyboard setting is changed");
    test.setTimeout(120_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await open(page, route);
    await page.evaluate(() => {
      document.body.tabIndex = -1;
      document.body.focus();
      document.body.removeAttribute("tabindex");
    });
    const invisible: string[] = [];
    const weak: string[] = [];
    const seen: string[] = [];
    let reachedFooter = false;
    for (let i = 0; i < 400; i++) {
      await page.keyboard.press("Tab");
      const f = await focusedInfo(page);
      if (!f) continue;
      const key = `${f.tag}:${f.text}`;
      seen.push(key);
      if (!f.ok) invisible.push(key);
      if (f.ok && f.focusContrast < 3) weak.push(`${key} (outline ${f.focusContrast}:1 on ${f.bg})`);
      if (f.inFooter) {
        reachedFooter = true;
        break;
      }
    }
    expect(reachedFooter, `Tab reaches the footer from the top (${seen.length} stops)`).toBe(true);
    expect(seen.length, "tab stops").toBeGreaterThan(5);
    expect.soft([...new Set(invisible)], "focused elements with no visible focus indicator").toEqual([]);
    expect.soft([...new Set(weak)], "focus outline below 3:1 against its background").toEqual([]);
    // Shift+Tab walks back out of the footer.
    await page.keyboard.press("Shift+Tab");
    const back = await focusedInfo(page);
    expect(back?.inFooter ?? false).toBe(false);
  });
}

for (const route of ROUTES) {
  test(`data-table toggles and disclosures ${route}`, async ({ page }) => {
    const issues = watch(page);
    await open(page, route);
    const toggles = page.getByRole("button", { name: "Show data table" });
    const n = await toggles.count();
    for (let i = 0; i < n; i++) {
      const b = page.locator("button[aria-controls]").filter({ hasText: /data table/ }).nth(i);
      const target = page.locator(`[id="${await b.getAttribute("aria-controls")}"]`);
      await expect(target).toBeHidden();
      // Keyboard: Enter opens, Space closes; pointer opens again.
      await b.focus();
      await page.keyboard.press("Enter");
      await expect(b).toHaveAttribute("aria-expanded", "true");
      await expect(b).toHaveText("Hide data table");
      await expect(target).toBeVisible();
      await expect(target.locator("table")).toHaveCount(1);
      expect(await target.locator("tbody tr").count(), "table has rows").toBeGreaterThan(0);
      await page.keyboard.press("Space");
      await expect(b).toHaveAttribute("aria-expanded", "false");
      await expect(target).toBeHidden();
      await b.click();
      await expect(target).toBeVisible();
      await b.click();
    }
    const summaries = page.locator("main details > summary");
    for (let i = 0; i < (await summaries.count()); i++) {
      const s = summaries.nth(i);
      const d = s.locator("xpath=..");
      const wasOpen = await d.evaluate((e) => (e as HTMLDetailsElement).open);
      await s.focus();
      await page.keyboard.press("Enter");
      await expect.poll(() => d.evaluate((e) => (e as HTMLDetailsElement).open)).toBe(!wasOpen);
      await page.keyboard.press("Space");
      await expect.poll(() => d.evaluate((e) => (e as HTMLDetailsElement).open)).toBe(wasOpen);
      await s.click();
      await expect.poll(() => d.evaluate((e) => (e as HTMLDetailsElement).open)).toBe(!wasOpen);
    }
    expect(issues.console).toEqual([]);
    expect(issues.pageErrors).toEqual([]);
  });
}

for (const route of ROUTES) {
  test(`selection bar and segmented controls by keyboard ${route}`, async ({ page }) => {
    await open(page, route);
    const groups = page.locator("main fieldset:has(input[type=radio])");
    const count = await groups.count();
    const problems: string[] = [];
    for (let g = 0; g < count; g++) {
      const group = groups.nth(g);
      if (!(await group.isVisible())) continue;
      const checked = group.locator("input[type=radio]:checked");
      if ((await checked.count()) === 0) continue;
      const enabled = group.locator("input[type=radio]:not(:disabled)");
      if ((await enabled.count()) < 2) continue;
      const legend = await group.evaluate((f, g) => (f.querySelector("legend")?.textContent ?? f.getAttribute("aria-label") ?? `group ${g}`).trim(), g);
      const before = await checked.getAttribute("value");
      const mainBefore = await page.locator("main").innerText();
      const urlBefore = page.url();
      await checked.focus();
      await page.keyboard.press("ArrowRight");
      await page.waitForTimeout(150);
      const after = await group.locator("input[type=radio]:checked").getAttribute("value");
      if (after === before) {
        // At the end of the row ArrowRight wraps or stops; try the other direction.
        await page.keyboard.press("ArrowLeft");
        await page.waitForTimeout(150);
      }
      const now = await group.locator("input[type=radio]:checked").getAttribute("value");
      if (now === before) problems.push(`${legend}: arrow keys do not change the choice`);
      else {
        const focusedInGroup = await group.evaluate((el) => el.contains(document.activeElement));
        if (!focusedInGroup) problems.push(`${legend}: focus left the group after an arrow key`);
        const changed = (await page.locator("main").innerText()) !== mainBefore || page.url() !== urlBefore;
        if (!changed) problems.push(`${legend}: content does not change with the choice`);
      }
      // Pointer: click the original label back.
      const original = group.locator(`input[value="${before}"]`);
      // The native input sits over its label and takes the pointer.
      await original.click({ timeout: 5_000 });
      await expect(original, `${legend}: pointer selects the option`).toBeChecked();
    }
    // Native selects: keyboard choice changes the URL or the content.
    const selects = page.locator("main select");
    for (let i = 0; i < (await selects.count()); i++) {
      const sel = selects.nth(i);
      if (!(await sel.isVisible())) continue;
      const opts = await sel.locator("option:not(:disabled)").evaluateAll((o) => (o as HTMLOptionElement[]).map((x) => x.value));
      if (opts.length < 2) continue;
      const before = await sel.inputValue();
      const mainBefore = await page.locator("main").innerText();
      const next = opts.find((v) => v !== before)!;
      await sel.selectOption(next);
      await page.waitForTimeout(150);
      const label = (await sel.evaluate((s) => (s as HTMLSelectElement).labels?.[0]?.textContent ?? "select")).trim();
      if ((await page.locator("main").innerText()) === mainBefore) problems.push(`select "${label}": content does not change`);
      await sel.selectOption(before);
    }
    expect(problems).toEqual([]);
  });
}

test("funding day stepper: buttons, range keys and chart selection", async ({ page }) => {
  await open(page, "/funding");
  const stepper = page.locator(".funding__stepper");
  const out = stepper.locator("output");
  const panel = page.locator(".funding__panel");
  const range = stepper.locator("input[type=range]");
  const start = Number(await range.inputValue());
  await expect(panel).toHaveAttribute("data-day", String(start));
  const prev = stepper.getByRole("button", { name: "Previous day" });
  const next = stepper.getByRole("button", { name: "Next day" });
  if (await prev.isEnabled()) {
    await prev.click();
    await expect(panel).toHaveAttribute("data-day", String(start - 1));
    await expect(out).toContainText(`Day ${start - 1}`);
    await next.click();
  }
  await expect(panel).toHaveAttribute("data-day", String(start));
  await range.focus();
  await page.keyboard.press("Home");
  const min = await range.getAttribute("min");
  await expect(panel).toHaveAttribute("data-day", String(min));
  await expect(prev).toBeDisabled();
  await page.keyboard.press("ArrowRight");
  await expect(panel).toHaveAttribute("data-day", String(Number(min) + 1));
  await page.keyboard.press("End");
  const max = await range.getAttribute("max");
  await expect(panel).toHaveAttribute("data-day", String(max));
  await expect(next).toBeDisabled();
  await expect(range).toHaveAttribute("aria-valuetext", `Day ${max}`);
  // Keyboard on the buttons.
  await prev.focus();
  await page.keyboard.press("Enter");
  await expect(panel).toHaveAttribute("data-day", String(Number(max) - 1));
  await page.keyboard.press("Space");
  await expect(panel).toHaveAttribute("data-day", String(Number(max) - 2));
  // Pointer on the chart.
  const hits = page.locator(".funding__hit");
  if ((await hits.count()) > 3) {
    await hits.nth(2).click({ force: true });
    await expect(panel).not.toHaveAttribute("data-day", String(Number(max) - 2));
  }
});

test("stress path explorer: scenario choice, stepper and first missed payment", async ({ page }) => {
  await open(page, "/stress");
  const sec = page.locator("section[aria-labelledby='stress-path-h']");
  const stepper = sec.locator(".stress__stepper");
  const out = stepper.locator("output");
  const range = stepper.locator("input[type=range]");
  const first = await out.textContent();
  await stepper.getByRole("button", { name: "Next day" }).click();
  await expect(out).not.toHaveText(first ?? "");
  await range.focus();
  await page.keyboard.press("Home");
  await expect(out).toHaveText("Day 0");
  await page.keyboard.press("ArrowRight");
  await expect(out).toHaveText("Day 1");
  const fail = stepper.getByRole("button", { name: "First missed payment" });
  if (await fail.count()) {
    await fail.focus();
    await page.keyboard.press("Enter");
    await expect(fail).toBeDisabled();
    const dayText = await out.textContent();
    expect(dayText).toMatch(/^Day \d+$/);
  }
  // Scenario radios change the path.
  const radios = sec.locator("fieldset input[type=radio]");
  if ((await radios.count()) > 1) {
    const chartBefore = await sec.locator("svg").first().innerHTML();
    await sec.locator("fieldset input[type=radio]:checked").focus();
    await page.keyboard.press("ArrowDown");
    await page.waitForTimeout(200);
    expect(await sec.locator("svg").first().innerHTML()).not.toBe(chartBefore);
  }
  // Availability grid: selecting a cell sets the selection.
  const cell = page.locator(".stress__gc-btn[aria-pressed='false']").first();
  const before = page.url();
  await cell.focus();
  await page.keyboard.press("Enter");
  await expect.poll(() => page.url()).not.toBe(before);
  await expect(page.locator(".stress__gc-btn[aria-pressed='true']")).toHaveCount(1);
});

test("reverse stress: map selection by pointer and arrow keys, failure-path follow", async ({ page }) => {
  await open(page, "/reverse-stress");
  const detailHeading = page.locator("#reverse-detail-h");
  const cells = page.locator(".reverse-map [role=gridcell][tabindex]");
  expect(await cells.count()).toBeGreaterThan(10);
  // Exactly one cell in the tab order (roving tabindex).
  await expect(page.locator(".reverse-map [role=gridcell][tabindex='0']")).toHaveCount(1);
  const terms = page.locator(".reverse-detail__terms");
  const before = await terms.innerText();
  await cells.nth(5).click();
  await expect(cells.nth(5)).toHaveAttribute("aria-selected", "true");
  const afterClick = await terms.innerText();
  expect(afterClick).not.toBe(before);
  await expect(cells.nth(5)).toBeFocused();
  await page.keyboard.press("ArrowRight");
  const sel = page.locator(".reverse-map [role=gridcell][aria-selected='true']");
  await expect(sel).toHaveCount(1);
  await expect(sel).toBeFocused();
  expect(await terms.innerText()).not.toBe(afterClick);
  await page.keyboard.press("ArrowDown");
  await expect(sel).toBeFocused();
  await page.keyboard.press("Home");
  await page.keyboard.press("PageUp");
  await expect(page.locator(".reverse-map [role=gridcell][tabindex='0']")).toHaveCount(1);
  await expect(detailHeading).toBeVisible();

  // Find a point with a failure that can be followed, then follow it by keyboard.
  const follow = page.getByRole("button", { name: "Follow this failure day by day" });
  for (let i = 0; i < (await cells.count()) && (await follow.count()) === 0; i++) await cells.nth(i).click();
  await expect(follow.first()).toBeVisible();
  await follow.first().focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#reverse-paths-h, [id$='-h'][tabindex='-1']").filter({ hasText: "Failing shocks followed day by day" })).toBeFocused();
  const pathSelect = page.getByLabel("Failure path", { exact: true });
  await expect(pathSelect).toBeVisible();
  const options = await pathSelect.locator("option").evaluateAll((o) => (o as HTMLOptionElement[]).map((x) => x.value));
  if (options.length > 1) {
    const chart = page.locator("figure:has-text('Free cash until the missed payment') svg").first();
    const svgBefore = await chart.innerHTML();
    await pathSelect.selectOption(options.find((v) => v !== (options[0] ?? ""))!);
    await expect.poll(() => chart.innerHTML()).not.toBe(svgBefore);
  }
});

test("methodology topic index: links move to the topic and mark it current", async ({ page }) => {
  for (const width of [1440, 375]) {
    await page.setViewportSize({ width, height: 900 });
    await open(page, "/methodology");
    const links = page.locator("nav[aria-label='Methodology topics'] a");
    const n = await links.count();
    expect(n).toBeGreaterThan(5);
    for (const i of [n - 1, Math.floor(n / 2), 1]) {
      const link = links.nth(i);
      const id = (await link.getAttribute("href"))!.slice(1);
      await link.focus();
      await page.keyboard.press("Enter");
      await expect(page).toHaveURL(new RegExp(`#${id}$`));
      const heading = page.locator(`[id="${id}"] h2, [id="${id}"] h3`).first();
      await expect(heading).toBeFocused();
      // The topic heading is in the viewport and not hidden under a sticky bar.
      const pos = await heading.evaluate((h) => {
        const r = h.getBoundingClientRect();
        const sticky = [...document.querySelectorAll<HTMLElement>("nav[aria-label='Methodology topics'], header")]
          .filter((e) => /sticky|fixed/.test(getComputedStyle(e).position))
          .map((e) => e.getBoundingClientRect())
          .filter((s) => s.left < r.right && s.right > r.left);
        const covered = sticky.some((s) => s.bottom > r.top + 2 && s.top < r.bottom);
        return { top: r.top, bottom: r.bottom, vh: innerHeight, covered };
      });
      expect(pos.top, `topic ${id} heading in view at ${width}`).toBeGreaterThanOrEqual(-1);
      expect(pos.bottom).toBeLessThanOrEqual(pos.vh);
      expect(pos.covered, `topic ${id} heading covered by a sticky bar at ${width}`).toBe(false);
      await expect.poll(() => page.locator(`nav[aria-label='Methodology topics'] a[aria-current='location']`).getAttribute("href"), { timeout: 3000 }).toBe(`#${id}`);
    }
    // Pointer.
    await links.nth(2).click();
    await expect(page).toHaveURL(new RegExp(`${(await links.nth(2).getAttribute("href"))!}$`));
  }
});
