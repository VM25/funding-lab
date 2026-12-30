/*
  Controls on every view, with pointer and with keyboard alone: selection bars, data-table
  toggles, disclosures, day scrubbers (Funding, Stress), the funding-point map and failure-path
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
      // Pointer: click the original option back, on what the reader sees: the label that wraps a
      // visually hidden input (scenario and recipe cards), or the native input itself where it
      // sits over its label (the segmented switch).
      const original = group.locator(`input[value="${before}"]`);
      const wrapping = original.locator("xpath=ancestor::label[1]");
      const face = (await wrapping.count()) > 0 ? wrapping : original;
      await face.click({ timeout: 5_000 });
      await expect(original, `${legend}: pointer selects the option`).toBeChecked();
    }
    // Native selects: keyboard choice changes the URL or the content.
    // Each select is held by its id: a choice can add or remove other selects, which would shift
    // a positional locator onto a different control.
    const selectIds = await page.locator("main select").evaluateAll((els) => els.map((e) => e.id));
    for (let i = 0; i < selectIds.length; i++) {
      const sel = selectIds[i] ? page.locator(`[id="${selectIds[i]}"]`) : page.locator("main select").nth(i);
      if ((await sel.count()) === 0 || !(await sel.isVisible())) continue;
      const opts = await sel.locator("option:not(:disabled)").evaluateAll((o) => (o as HTMLOptionElement[]).map((x) => x.value));
      if (opts.length < 2) continue;
      const before = await sel.inputValue();
      const mainBefore = await page.locator("main").innerText();
      const next = opts.find((v) => v !== before)!;
      await sel.selectOption(next);
      await page.waitForTimeout(150);
      const label = (await sel.evaluate((s) => (s as HTMLSelectElement).labels?.[0]?.textContent ?? "select")).trim();
      if ((await page.locator("main").innerText()) === mainBefore) problems.push(`select "${label}": content does not change`);
      // Put the choice back when it is still offered (some selects list choices relative to the
      // current conditions, so the earlier value can leave the list).
      const offered = await sel.locator("option:not(:disabled)").evaluateAll((o) => (o as HTMLOptionElement[]).map((x) => x.value));
      if (offered.includes(before)) await sel.selectOption(before);
    }
    expect(problems).toEqual([]);
  });
}


test("funding day stepper: buttons, range keys and chart selection", async ({ page }) => {
  await open(page, "/funding");
  // The day scrubber under the cash runway; the day panel below names the chosen day.
  const stepper = page.locator(".funding-scrub .mb-scrubber");
  const out = stepper.locator(".mb-scrubber__readout");
  const panel = page.locator(".funding-day__name .mb-figure");
  const range = stepper.locator("input[type=range]");
  const min = Number(await range.getAttribute("min"));
  const max = Number(await range.getAttribute("max"));
  const start = Number(await range.inputValue());
  await expect(panel).toHaveText(`Day ${start}`);
  const prev = stepper.getByRole("button", { name: "Previous day" });
  const next = stepper.getByRole("button", { name: "Next day" });
  if (await prev.isEnabled()) {
    await prev.click();
    await expect(panel).toHaveText(`Day ${start - 1}`);
    await expect(out).toHaveText(`Day ${start - 1} of ${max}`);
    await next.click();
  }
  await expect(panel).toHaveText(`Day ${start}`);
  await range.focus();
  await page.keyboard.press("Home");
  await expect(panel).toHaveText(`Day ${min}`);
  await expect(prev).toBeDisabled();
  await page.keyboard.press("ArrowRight");
  await expect(panel).toHaveText(`Day ${min + 1}`);
  await page.keyboard.press("End");
  await expect(panel).toHaveText(`Day ${max}`);
  await expect(next).toBeDisabled();
  await expect(range).toHaveAttribute("aria-valuetext", `Day ${max} of ${max}`);
  // Keyboard on the buttons.
  await prev.focus();
  await page.keyboard.press("Enter");
  await expect(panel).toHaveText(`Day ${max - 1}`);
  await page.keyboard.press("Space");
  await expect(panel).toHaveText(`Day ${max - 2}`);
  // Pointer on the chart: a press early in the month picks an early day.
  const chart = page.locator(".funding-runway svg.mbc-svg[role=group]");
  await chart.scrollIntoViewIfNeeded();
  const box = (await chart.boundingBox())!;
  await chart.click({ position: { x: box.width * 0.2, y: box.height * 0.4 } });
  await expect(panel).not.toHaveText(`Day ${max - 2}`);
});

test("stress path explorer: scenario choice, stepper and first missed payment", async ({ page }) => {
  await open(page, "/stress");
  const sec = page.locator("section[aria-labelledby='stress-paths-title']");
  const stepper = sec.locator(".mb-scrubber");
  const out = stepper.locator(".mb-scrubber__readout");
  const range = stepper.locator("input[type=range]");
  const max = await range.getAttribute("max");
  const first = await out.textContent();
  await stepper.getByRole("button", { name: "Next day" }).click();
  await expect(out).not.toHaveText(first ?? "");
  await range.focus();
  await page.keyboard.press("Home");
  await expect(out).toHaveText(`Day 0 of ${max}`);
  await page.keyboard.press("ArrowRight");
  await expect(out).toHaveText(`Day 1 of ${max}`);
  // Scenario radios change the path, and choosing a scenario goes to its first missed payment
  // (the day table then reads "Missed" for the policy that misses it).
  const radios = sec.locator("fieldset input[type=radio]");
  const n = await radios.count();
  expect(n, "scenarios to choose from").toBeGreaterThan(1);
  const chart = sec.locator("svg.mbc-svg").first();
  let followedFailure = false;
  for (let k = 0; k < n && !followedFailure; k++) {
    const chartBefore = await chart.innerHTML();
    await sec.locator("fieldset input[type=radio]:checked").focus();
    await page.keyboard.press("ArrowDown");
    await page.waitForTimeout(200);
    expect(await chart.innerHTML(), "the path changes with the scenario").not.toBe(chartBefore);
    const outcome = await sec.locator("label.stress-case:has(input:checked) .stress-case__out").innerText();
    const days = [...outcome.matchAll(/\bday (\d+)/gi)].map((m) => Number(m[1]));
    if (days.length === 0) continue;
    const fail = Math.min(...days);
    await expect(range).toHaveValue(String(fail));
    await expect(out).toHaveText(`Day ${fail} of ${max}`);
    await expect(sec.locator(".stress-daystatus").filter({ hasText: /^Missed: / }).first()).toBeVisible();
    followedFailure = true;
  }
  expect(followedFailure, "a scenario with a missed payment opens on that day").toBe(true);
  // Condition map: selecting a square sets the selection.
  const cell = page.locator(".stress-sq[aria-pressed='false']").first();
  const before = page.url();
  await cell.focus();
  await page.keyboard.press("Enter");
  await expect.poll(() => page.url()).not.toBe(before);
  await expect(page.locator(".stress-sq[aria-pressed='true']")).toHaveCount(1);
});

test("reverse stress: map selection by pointer and arrow keys, failure-path follow", async ({ page }) => {
  await open(page, "/reverse-stress");
  const detailHeading = page.locator("#reverse-point-h");
  // The map is one focusable plot (a single tab stop); arrow keys move the selected point.
  const mapBox = page.locator(".reverse-answer__map");
  const map = mapBox.locator("svg.mbc-svg[role=group]");
  // The plot area of the map (the exact-figures table below it is a separate, scrollable stop).
  const plot = mapBox.locator(".mbc-plot");
  const cells = map.locator("g.mbc-bm-cell:not(.is-missing)");
  expect(await cells.count()).toBeGreaterThan(10);
  // Exactly one stop in the tab order for the whole lattice.
  await expect(plot.locator("[tabindex='0']")).toHaveCount(1);
  await expect(map).toHaveAttribute("tabindex", "0");
  await expect(map.locator("[tabindex]")).toHaveCount(0);
  const terms = page.locator(".reverse-point__terms");
  const before = await terms.innerText();
  await cells.nth(5).click();
  await expect(cells.nth(5)).toHaveClass(/\bis-selected\b/);
  const afterClick = await terms.innerText();
  expect(afterClick).not.toBe(before);
  await expect(map).toBeFocused();
  await page.keyboard.press("ArrowRight");
  const sel = map.locator("g.mbc-bm-cell.is-selected");
  await expect(sel).toHaveCount(1);
  await expect(map).toBeFocused();
  await expect(cells.nth(5)).not.toHaveClass(/\bis-selected\b/);
  expect(await terms.innerText()).not.toBe(afterClick);
  await page.keyboard.press("ArrowDown");
  await expect(map).toBeFocused();
  await expect(sel).toHaveCount(1);
  await page.keyboard.press("Home");
  await page.keyboard.press("PageUp");
  await expect(plot.locator("[tabindex='0']")).toHaveCount(1);
  await expect(detailHeading).toBeVisible();

  // Find a point with a failure that can be followed, then follow it by keyboard.
  const follow = page.getByRole("button", { name: "Follow this failure day by day" });
  for (let i = 0; i < (await cells.count()) && (await follow.count()) === 0; i++) await cells.nth(i).click();
  await expect(follow.first()).toBeVisible();
  await follow.first().focus();
  await page.keyboard.press("Enter");
  const pathsHeading = page.locator("#reverse-paths-title");
  await expect(pathsHeading).toHaveText("Day by day to the missed payment");
  await expect(pathsHeading).toBeFocused();
  const pathSelect = page.getByLabel("Failure path", { exact: true });
  await expect(pathSelect).toBeVisible();
  const options = await pathSelect.locator("option").evaluateAll((o) => (o as HTMLOptionElement[]).map((x) => x.value));
  if (options.length > 1) {
    const chart = page.locator("figure:has-text('Free cash until the missed payment') svg.mbc-svg").first();
    const svgBefore = await chart.innerHTML();
    const current = await pathSelect.inputValue();
    await pathSelect.selectOption(options.find((v) => v !== current)!);
    await expect.poll(() => chart.innerHTML()).not.toBe(svgBefore);
  }
});

test("methodology topic index: links move to the topic and mark it current", async ({ page }) => {
  const esc = (t: string) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const width of [1440, 375]) {
    await page.setViewportSize({ width, height: 900 });
    await open(page, "/methodology");
    const nav = page.locator("nav[aria-label='Methodology topics']");
    const links = nav.locator("a");
    const n = await links.count();
    expect(n).toBeGreaterThan(5);
    // Wide screens list the topics as links; under 1024px the same topics sit in one select.
    const narrow = width < 1024;
    const picker = nav.getByLabel("Topic", { exact: true });
    if (narrow) await expect(picker).toBeVisible();
    else await expect(links.first()).toBeVisible();
    const heading = page.locator("#methodology-panel-title");
    const headings = new Set<string>();
    for (const i of [n - 1, Math.floor(n / 2), 1]) {
      const link = links.nth(i);
      const href = (await link.getAttribute("href"))!;
      const id = href.split("#")[1];
      if (narrow) {
        await picker.focus();
        await picker.selectOption(id);
      } else {
        await link.focus();
        await page.keyboard.press("Enter");
      }
      await expect(page).toHaveURL(new RegExp(`#${esc(id)}$`));
      await expect(heading).toBeFocused();
      headings.add((await heading.innerText()).trim());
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
      await expect.poll(() => nav.locator("a[aria-current='true']").getAttribute("href"), { timeout: 3000 }).toBe(href);
      if (narrow) await expect(picker).toHaveValue(id);
    }
    expect(headings.size, `each topic shows its own heading at ${width}`).toBe(3);
    // Pointer: a topic link on wide screens, the next-topic link under the panel on a phone.
    const target = narrow ? page.locator(".methodology-turn__next") : links.nth(2);
    const targetHref = (await target.getAttribute("href"))!;
    await target.click();
    await expect(page).toHaveURL(new RegExp(`${esc(targetHref)}$`));
    await expect.poll(() => nav.locator("a[aria-current='true']").getAttribute("href"), { timeout: 3000 }).toBe(targetHref);
  }
});
