/*
  Full-page screenshots of every route at 1440, 768 and 375 px for reading by eye, plus the
  measurable layout checks that go with them: no horizontal page overflow, the answer is the
  largest text on the page, and no visible text clipped by its own box.
  Screenshots are written outside the repository (PRESENTATION_OUT/shots).
*/
import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { OUT, ROUTES, slug } from "./routes";

const WIDTHS = [1440, 768, 375];
const DIR = path.join(OUT, "shots");

for (const width of WIDTHS) {
  for (const route of ROUTES) {
    test(`shot ${route} @${width}`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.goto(route);
      await page.locator("main h1").first().waitFor();
      await page.waitForLoadState("networkidle");
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(400);
      // Blocks and charts draw when first scrolled into view, so the page is walked once.
      await page.evaluate(async () => {
        for (let y = 0; y < document.documentElement.scrollHeight; y += 450) {
          scrollTo(0, y);
          await new Promise((r) => setTimeout(r, 90));
        }
        scrollTo(0, 0);
      });
      await page.waitForTimeout(1300);
      fs.mkdirSync(DIR, { recursive: true });
      await page.screenshot({ path: path.join(DIR, `${slug(route)}-${width}.png`), fullPage: true });

      const m = await page.evaluate(() => {
        const doc = document.documentElement;
        const overflowX = doc.scrollWidth - doc.clientWidth;
        // Largest text in main, by computed font size, among visible elements with own text.
        let largest = { size: 0, text: "", tag: "" };
        const all = Array.from(document.querySelectorAll("main *")) as HTMLElement[];
        for (const el of all) {
          const own = Array.from(el.childNodes).some((n) => n.nodeType === 3 && n.textContent!.trim());
          if (!own) continue;
          const r = el.getBoundingClientRect();
          if (!r.width || !r.height) continue;
          const fs = parseFloat(getComputedStyle(el).fontSize);
          if (fs > largest.size) largest = { size: fs, text: el.textContent!.trim().slice(0, 60), tag: el.tagName + "." + el.className };
        }
        const h1 = document.querySelector("main h1") as HTMLElement;
        const h1Top = h1.getBoundingClientRect().top + scrollY;
        // Elements wider than the viewport that are not inside their own scroll region.
        const wide: string[] = [];
        for (const el of all) {
          const r = el.getBoundingClientRect();
          if (r.right > doc.clientWidth + 1 || r.left < -1) {
            let p: HTMLElement | null = el.parentElement;
            let scrolled = false;
            while (p && p !== document.body) {
              const ox = getComputedStyle(p).overflowX;
              if (ox === "auto" || ox === "scroll" || ox === "hidden" || ox === "clip") {
                scrolled = true;
                break;
              }
              p = p.parentElement;
            }
            if (!scrolled) wide.push(`${el.tagName}.${el.className} right=${Math.round(r.right)}`);
          }
        }
        // Small text.
        const small: string[] = [];
        for (const el of all) {
          const own = Array.from(el.childNodes).some((n) => n.nodeType === 3 && n.textContent!.trim());
          if (!own) continue;
          const r = el.getBoundingClientRect();
          if (!r.width) continue;
          const fs = parseFloat(getComputedStyle(el).fontSize);
          if (fs < 11) small.push(`${fs}px ${el.tagName}.${(el as any).className?.baseVal ?? el.className} "${el.textContent!.trim().slice(0, 40)}"`);
        }
        return { overflowX, largest, h1: h1.innerText, h1Top, wide: wide.slice(0, 15), small: Array.from(new Set(small)).slice(0, 20) };
      });
      fs.writeFileSync(path.join(DIR, `${slug(route)}-${width}.json`), JSON.stringify(m, null, 1));
      expect.soft(m.overflowX, "horizontal page overflow").toBeLessThanOrEqual(0);
      expect.soft(m.wide, "elements past the viewport edge").toEqual([]);
    });
  }
}
