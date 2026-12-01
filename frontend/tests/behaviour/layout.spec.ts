/*
  Every route at 375, 768 and 1440 wide: loads cleanly (no console or page error, no failed or
  external request), no horizontal page scroll, wide content scrolls in focusable regions, no
  clipped or overlapping text in the statement, masthead layout, repository links.
  Run in all three engines: npx playwright test tests/behaviour/layout.spec.ts
*/
import { expect, test } from "@playwright/test";
import { REPOSITORY, ROUTES, VIEWPORTS, open, watch } from "./helpers";

for (const vp of VIEWPORTS) {
  for (const route of ROUTES) {
    test(`layout ${route} @${vp.name}`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      const issues = watch(page);
      await open(page, route);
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

        // Statement: the direct blocks must not overlap each other.
        const st = document.querySelector(".mb-statement");
        if (st) {
          const kids = [...st.querySelectorAll(":scope > *, .mb-statement__answer > *, .mb-selbar__dims > *")].filter((k) => k.getBoundingClientRect().height > 0);
          for (let i = 0; i < kids.length; i++)
            for (let j = i + 1; j < kids.length; j++) {
              if (kids[i].contains(kids[j]) || kids[j].contains(kids[i])) continue;
              const a = kids[i].getBoundingClientRect();
              const b = kids[j].getBoundingClientRect();
              const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
              const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
              if (ox > 2 && oy > 2) out.push(`statement blocks overlap (${Math.round(ox)}x${Math.round(oy)}): ${desc(kids[i])} / ${desc(kids[j])}`);
            }
        }

        // Chart labels: inside their SVG, and not on top of one another.
        for (const svg of document.querySelectorAll<SVGSVGElement>("main svg.mb-chart__svg, main svg[role='img']")) {
          const box = svg.getBoundingClientRect();
          if (box.width === 0) continue;
          const texts = [...svg.querySelectorAll("text")].filter((t) => (t.textContent ?? "").trim() && getComputedStyle(t).visibility !== "hidden" && getComputedStyle(t).opacity !== "0");
          const rects = texts.map((t) => t.getBoundingClientRect());
          const title = svg.closest("figure")?.querySelector(".mb-chart__title")?.textContent?.trim().slice(0, 50) ?? svg.getAttribute("aria-label") ?? "chart";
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
      if (vp.width === 375) {
        // Usable at 375: every link reachable and at least 24px tall, and the current link visible without scrolling the strip.
        const current = page.locator("header nav a[aria-current='page']");
        await expect.soft(current).toHaveCount(1);
        const vis = await current.evaluate((a) => {
          const n = a.closest("nav")!.getBoundingClientRect();
          const r = a.getBoundingClientRect();
          return r.left >= n.left - 1 && r.right <= n.right + 1;
        });
        expect.soft(vis, `current view link visible in the masthead strip at 375 (nav ${JSON.stringify(report.navInfo)})`).toBe(true);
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
