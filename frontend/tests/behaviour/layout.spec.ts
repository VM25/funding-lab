/*
  Every route at 375, 768 and 1440 wide: loads cleanly (no console or page error, no failed or
  external request), no horizontal page scroll, wide content scrolls in focusable regions, no
  clipped or overlapping text in the opening, chart labels inside their chart and apart, masthead
  layout (one-line navigation at desktop, the "Views" menu under 1024px), repository links.
  The page is scrolled through first, so every section and chart that reveals on scroll is measured.
  Run in all three engines: npx playwright test tests/behaviour/layout.spec.ts
*/
import { expect, test, type Page } from "@playwright/test";
import { REPOSITORY, ROUTES, VIEWPORTS, open, revealAll, watch } from "./helpers";

/** The masthead switches from the one-line navigation to the "Views" menu under this width. */
const MENU_BELOW = 1024;

/** Where the current view's navigation link sits and how it is marked. */
async function currentLink(page: Page, route: string) {
  return page.evaluate((route) => {
    const links = [...document.querySelectorAll<HTMLAnchorElement>("header nav a")];
    const current = links.filter((a) => a.getAttribute("aria-current") === "page");
    const a = current[0];
    if (!a) return { count: 0 } as const;
    const r = a.getBoundingClientRect();
    const nav = a.closest("nav")!.getBoundingClientRect();
    const list = a.closest("ul") ?? a.closest("nav")!;
    const cs = getComputedStyle(a);
    const ls = getComputedStyle(list);
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    // How a link looks: weight, colour and the marker drawn after it.
    const look = (el: Element) => {
      const s = getComputedStyle(el);
      const after = getComputedStyle(el, "::after");
      return [s.fontWeight, s.color, after.content, after.backgroundColor, after.width, after.height].join("|");
    };
    const other = links.find((l) => l !== a);
    return {
      count: current.length,
      text: (a.textContent ?? "").trim(),
      path: new URL(a.href).pathname,
      routeMatches: new URL(a.href).pathname === route,
      inNav: r.left >= nav.left - 1 && r.right <= nav.right + 1,
      inViewport: r.width > 0 && r.height > 0 && r.left >= -1 && r.right <= window.innerWidth + 1 && r.top >= -1 && r.bottom <= window.innerHeight + 1,
      shown: cs.visibility === "visible" && ls.visibility === "visible" && Number(ls.opacity) === 1 && Number(cs.opacity) === 1,
      onTop: !!hit && (hit === a || a.contains(hit)),
      markedApart: !!other && look(a) !== look(other),
    };
  }, route);
}

for (const vp of VIEWPORTS) {
  for (const route of ROUTES) {
    test(`layout ${route} @${vp.name}`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      const issues = watch(page);
      await open(page, route);
      // Sections and charts reveal on scroll: scroll through once so all of them are drawn and measured.
      await revealAll(page);
      // Let late effects (resize observers, lazy charts) run.
      await page.waitForTimeout(300);

      const report = await page.evaluate(({ repo, width }) => {
        const out: string[] = [];
        const de = document.documentElement;
        if (de.scrollWidth > de.clientWidth) out.push(`page scrolls horizontally: scrollWidth ${de.scrollWidth} > clientWidth ${de.clientWidth}`);
        if (document.body.scrollWidth > de.clientWidth) out.push(`body wider than viewport: ${document.body.scrollWidth}`);

        const desc = (el: Element) => {
          const cls = (el.getAttribute("class") ?? "").split(/\s+/).filter(Boolean).slice(0, 2).join(".");
          return `${el.tagName.toLowerCase()}${cls ? "." + cls : ""} "${(el.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 50)}"`;
        };

        // Overflowing elements: anything wider than its scroll container must sit in a focusable region.
        const scrollers = [...document.querySelectorAll<HTMLElement>("main *")].filter((el) => {
          const cs = getComputedStyle(el);
          return /(auto|scroll)/.test(cs.overflowX) && el.scrollWidth > el.clientWidth + 1;
        });
        for (const s of scrollers) {
          const focusable =
            s.tabIndex >= 0 || !!s.closest("[tabindex='0']") || !!s.querySelector("[tabindex='0'], a[href], button, input, select, summary");
          const named = s.getAttribute("role") === "region" ? !!(s.getAttribute("aria-label") || s.getAttribute("aria-labelledby")) : true;
          if (!focusable) out.push(`scrolling content is not keyboard reachable: ${desc(s)}`);
          if (!named) out.push(`scroll region has no name: ${desc(s)}`);
        }

        // Elements reaching outside the viewport while not inside a horizontal scroll container.
        const inScroller = (el: Element) => {
          for (let p = el.parentElement; p; p = p.parentElement) {
            const cs = getComputedStyle(p);
            if (/(auto|scroll|hidden|clip)/.test(cs.overflowX) && p !== document.body && p !== de) return true;
          }
          return false;
        };
        const textish = document.querySelectorAll("main h1, main h2, main h3, main h4, main p, main button, main label, main legend, main select, main summary, main dt, main dd, main li, header a, footer a, footer p");
        for (const el of textish) {
          const r = el.getBoundingClientRect();
          if (r.width === 0 || r.height === 0) continue;
          if ((r.right > width + 1 || r.left < -1) && !inScroller(el)) out.push(`outside viewport (${Math.round(r.left)}..${Math.round(r.right)}): ${desc(el)}`);
          const cs = getComputedStyle(el);
          if (/(hidden|clip)/.test(cs.overflowX) && el.scrollWidth > el.clientWidth + 2 && cs.textOverflow !== "ellipsis" && !el.classList.contains("mb-visually-hidden"))
            out.push(`text clipped horizontally (${el.scrollWidth} > ${el.clientWidth}): ${desc(el)}`);
        }

        // Single words wider than their box (unbroken long tokens) in headings and controls.
        for (const el of document.querySelectorAll<HTMLElement>("main h1, main h2, main h3, main button, main label, main legend")) {
          if (el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).overflowX === "visible") {
            const parent = el.parentElement!.getBoundingClientRect();
            const r = el.getBoundingClientRect();
            if (el.scrollWidth > parent.width + 2 || r.left + el.scrollWidth > parent.right + 2) out.push(`content wider than box (${el.scrollWidth} > ${el.clientWidth}): ${desc(el)}`);
          }
        }

        // Opening (the first viewport of every view): its blocks must not overlap each other. The
        // copy and the answer, the parts of each (title, lede, actions, aside; conditions, answer
        // visual), and the parts of the shared conditions bar down to each term.
        const st = document.querySelector("main .mb-opening");
        if (!st) out.push("view has no opening (.mb-opening)");
        if (st) {
          const kids = [
            ...st.querySelectorAll(
              ":scope > *, .mb-opening__copy > *, .mb-opening__answer > *, .mb-opening__conditions > *, .mb-conditions > *, .mb-conditions__terms > *",
            ),
          ].filter((k) => k.getBoundingClientRect().height > 0);
          for (let i = 0; i < kids.length; i++)
            for (let j = i + 1; j < kids.length; j++) {
              if (kids[i].contains(kids[j]) || kids[j].contains(kids[i])) continue;
              const a = kids[i].getBoundingClientRect();
              const b = kids[j].getBoundingClientRect();
              const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
              const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
              if (ox > 2 && oy > 2) out.push(`opening blocks overlap (${Math.round(ox)}x${Math.round(oy)}): ${desc(kids[i])} / ${desc(kids[j])}`);
            }
        }

        // Every chart frame has drawn its plot (the reserve box is replaced once the width is known).
        for (const reserve of document.querySelectorAll("main .mbc-reserve"))
          out.push(`chart plot never drawn in "${reserve.closest("figure")?.querySelector(".mbc-title")?.textContent?.trim().slice(0, 50) ?? "chart"}"`);

        // Chart labels: inside their SVG, and not on top of one another. Every chart plot (the
        // chart kit's svg.mbc-svg, whether an image or a focusable group) and any other svg image.
        for (const svg of document.querySelectorAll<SVGSVGElement>("main svg.mbc-svg, main svg[role='img']")) {
          const box = svg.getBoundingClientRect();
          if (box.width === 0) continue;
          const texts = [...svg.querySelectorAll("text")].filter((t) => (t.textContent ?? "").trim() && getComputedStyle(t).visibility !== "hidden" && getComputedStyle(t).opacity !== "0");
          const rects = texts.map((t) => t.getBoundingClientRect());
          const title = svg.closest("figure")?.querySelector(".mbc-title")?.textContent?.trim().slice(0, 50) ?? svg.getAttribute("aria-label") ?? "chart";
          texts.forEach((t, i) => {
            const r = rects[i];
            if (r.width === 0) return;
            if (r.left < box.left - 1.5 || r.right > box.right + 1.5 || r.top < box.top - 1.5 || r.bottom > box.bottom + 1.5)
              out.push(`chart label cut by the chart edge in "${title}": "${t.textContent?.trim().slice(0, 40)}" (${Math.round(r.left - box.left)},${Math.round(r.top - box.top)} ${Math.round(r.width)}x${Math.round(r.height)} in ${Math.round(box.width)}x${Math.round(box.height)})`);
          });
          for (let i = 0; i < texts.length; i++)
            for (let j = i + 1; j < texts.length; j++) {
              const a = rects[i];
              const b = rects[j];
              if (!a.width || !b.width) continue;
              const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
              const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
              // Allow glyph-box contact; flag real collisions.
              if (ox > 3 && oy > Math.min(a.height, b.height) * 0.35)
                out.push(`chart labels overlap in "${title}": "${texts[i].textContent?.trim().slice(0, 30)}" / "${texts[j].textContent?.trim().slice(0, 30)}"`);
            }
        }

        // Masthead and repository links.
        const navLinks = [...document.querySelectorAll<HTMLElement>("header nav a")];
        const tops = new Set(navLinks.map((a) => Math.round(a.getBoundingClientRect().top)));
        const nav = document.querySelector<HTMLElement>("header nav")!;
        const navInfo = { lines: tops.size, scrolls: nav.scrollWidth > nav.clientWidth, scrollWidth: nav.scrollWidth, clientWidth: nav.clientWidth };
        const repoInNav = !!document.querySelector(`header a[href="${repo}"]`);
        const repoInFooter = !!document.querySelector(`footer a[href="${repo}"]`);
        if (!repoInNav) out.push("repository link missing from the masthead");
        if (!repoInFooter) out.push("repository link missing from the footer");
        return { out, navInfo };
      }, { repo: REPOSITORY, width: vp.width });

      if (vp.width === 1440) {
        expect.soft(report.navInfo.lines, "masthead navigation on one line at 1440").toBe(1);
        expect.soft(report.navInfo.scrolls, "masthead navigation does not scroll at 1440").toBe(false);
      }
      const menuButton = page.locator("header").getByRole("button", { name: "Views" });
      if (vp.width < MENU_BELOW) {
        // Narrow: the "Views" menu button is visible, opens the list, and the list marks the current
        // view; every link in it is reachable on screen and at least 24px tall.
        await expect.soft(menuButton, `"Views" menu button visible at ${vp.name}`).toBeVisible();
        await expect.soft(menuButton).toHaveAttribute("aria-expanded", "false");
        await menuButton.click();
        await expect.soft(menuButton).toHaveAttribute("aria-expanded", "true");
        // Wait for the menu's entrance to finish before measuring.
        await expect
          .poll(async () => {
            const c = await currentLink(page, route);
            return c.count === 1 && c.shown;
          }, { timeout: 3000 })
          .toBe(true);
        const cur = await currentLink(page, route);
        expect.soft(cur, `current view marked in the open "Views" menu at ${vp.name}`).toMatchObject({
          count: 1,
          routeMatches: true,
          inViewport: true,
          shown: true,
          onTop: true,
          markedApart: true,
        });
        const small = await page.evaluate(() =>
          [...document.querySelectorAll<HTMLAnchorElement>("header nav a")]
            .map((a) => ({ text: (a.textContent ?? "").trim(), r: a.getBoundingClientRect() }))
            .filter(({ r }) => r.height < 24 || r.width === 0 || r.left < -1 || r.right > window.innerWidth + 1 || r.bottom > window.innerHeight + 1)
            .map(({ text, r }) => `${text} (${Math.round(r.left)},${Math.round(r.top)} ${Math.round(r.width)}x${Math.round(r.height)})`),
        );
        expect.soft(small, `menu links not reachable on screen or under 24px tall at ${vp.name}`).toEqual([]);
        await page.keyboard.press("Escape");
        await expect.soft(menuButton).toHaveAttribute("aria-expanded", "false");
      } else {
        // Wide: no menu button; the current view link is visible in the one-line navigation and marked.
        await expect.soft(menuButton, `"Views" menu button hidden at ${vp.name}`).toBeHidden();
        const cur = await currentLink(page, route);
        expect.soft(cur, `current view link visible and marked in the masthead at ${vp.name} (nav ${JSON.stringify(report.navInfo)})`).toMatchObject({
          count: 1,
          routeMatches: true,
          inNav: true,
          inViewport: true,
          shown: true,
          onTop: true,
          markedApart: true,
        });
      }

      expect.soft(report.out, "layout problems").toEqual([]);
      expect.soft(issues.console, "console errors and warnings").toEqual([]);
      expect.soft(issues.pageErrors, "page errors").toEqual([]);
      expect.soft(issues.failed, "failed requests").toEqual([]);
      expect.soft(issues.external, "requests to other hosts").toEqual([]);
    });
  }
}

test("hidden gallery is not linked and is marked noindex", async ({ page }) => {
  for (const route of ROUTES) {
    await open(page, route);
    await expect(page.locator("a[href*='_system']")).toHaveCount(0);
  }
  await page.goto("/_system");
  await expect(page.locator("meta[name='robots']")).toHaveAttribute("content", /noindex/);
});
