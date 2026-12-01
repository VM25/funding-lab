/*
  Standing items on every route and the prohibited aesthetics, read from computed styles:
  page title, standing statement, repository link in navigation and footer, outbound links,
  hidden reference page, favicon and description, no radius, shadows, gradients outside
  state patterns, no looping animation, self-hosted Archivo only, no console errors or
  failed requests.
*/
import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { OUT, ROUTES, slug } from "./routes";

const REPO = "https://github.com/VM25/funding-lab";
const STATEMENT = "Modelled results for a synthetic institution. Not an estimate for any actual fund.";
const DIR = path.join(OUT, "standing");

for (const route of ROUTES) {
  test(`standing ${route}`, async ({ page }) => {
    const errors: string[] = [];
    const failed: string[] = [];
    const external: string[] = [];
    page.on("console", (m) => {
      if (m.type() === "error" || m.type() === "warning") errors.push(`${m.type()}: ${m.text()}`);
    });
    page.on("pageerror", (e) => errors.push(`pageerror: ${e.message}`));
    page.on("requestfailed", (r) => failed.push(`${r.url()} ${r.failure()?.errorText}`));
    page.on("response", (r) => {
      if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`);
    });
    page.on("request", (r) => {
      const u = new URL(r.url());
      if (u.hostname !== "localhost" && u.hostname !== "127.0.0.1") external.push(r.url());
    });

    await page.goto(route);
    await page.locator("main h1").first().waitFor();
    await page.waitForLoadState("networkidle");
    await page.evaluate(() => document.fonts.ready);

    const r = await page.evaluate(() => {
      const links = Array.from(document.querySelectorAll("a[href]")) as HTMLAnchorElement[];
      const outbound = links.filter((a) => a.host !== location.host).map((a) => ({ href: a.href, text: a.innerText.trim(), inFooter: !!a.closest("footer"), inNav: !!a.closest("header") }));
      const navSystem = links.some((a) => a.pathname === "/_system");
      const icon = document.querySelector('link[rel~="icon"]')?.getAttribute("href") ?? null;
      const desc = document.querySelector('meta[name="description"]')?.getAttribute("content") ?? null;
      const robots = document.querySelector('meta[name="robots"]')?.getAttribute("content") ?? null;
      const footer = (document.querySelector("footer") as HTMLElement)?.innerText ?? "";
      const style: string[] = [];
      const fonts = new Set<string>();
      const anims: string[] = [];
      for (const el of Array.from(document.querySelectorAll("body *")) as HTMLElement[]) {
        const cs = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        const visible = r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && cs.opacity !== "0";
        if (!visible) continue;
        const tag = `${el.tagName.toLowerCase()}.${(el as any).className?.baseVal ?? el.className}`;
        const radius = [cs.borderTopLeftRadius, cs.borderTopRightRadius, cs.borderBottomLeftRadius, cs.borderBottomRightRadius];
        if (radius.some((x) => parseFloat(x) > 0)) style.push(`radius ${radius.join(" ")} ${tag}`);
        if (cs.boxShadow !== "none") style.push(`box-shadow ${cs.boxShadow} ${tag}`);
        if (cs.textShadow !== "none") style.push(`text-shadow ${cs.textShadow} ${tag}`);
        if (cs.filter !== "none") style.push(`filter ${cs.filter} ${tag}`);
        if (cs.backdropFilter && cs.backdropFilter !== "none") style.push(`backdrop ${cs.backdropFilter} ${tag}`);
        if (/gradient/.test(cs.backgroundImage) && !/repeating-linear-gradient/.test(cs.backgroundImage)) style.push(`gradient ${cs.backgroundImage} ${tag}`);
        if (cs.animationName !== "none") anims.push(`animation ${cs.animationName} ${cs.animationDuration} x${cs.animationIterationCount} ${tag}`);
        if (cs.transitionDuration.split(",").some((d) => parseFloat(d) > 0))
          anims.push(`transition ${cs.transitionProperty} ${cs.transitionDuration} ${tag}`);
        fonts.add(cs.fontFamily);
      }
      // Radius on SVG rects.
      document.querySelectorAll("svg rect[rx], svg rect[ry]").forEach((rc) => {
        if (parseFloat(rc.getAttribute("rx") ?? "0") > 0 || parseFloat(rc.getAttribute("ry") ?? "0") > 0) style.push(`svg rect rx ${rc.getAttribute("class")}`);
      });
      document.querySelectorAll("svg linearGradient, svg radialGradient, svg filter").forEach((g) => style.push(`svg ${g.tagName} ${g.id}`));
      const imgs = Array.from(document.querySelectorAll("img, picture, video, canvas")).map((i) => i.tagName);
      const loadedFaces = Array.from(document.fonts).filter((f) => f.status === "loaded").map((f) => f.family);
      return { title: document.title, outbound, navSystem, icon, desc, robots, footer, style: Array.from(new Set(style)), fonts: Array.from(fonts), anims: Array.from(new Set(anims)), imgs, loadedFaces: Array.from(new Set(loadedFaces)) };
    });

    const favicon = await page.request.get("/favicon.ico");
    const report = { ...r, errors, failed, external, faviconStatus: favicon.status(), faviconType: favicon.headers()["content-type"] };
    fs.mkdirSync(DIR, { recursive: true });
    fs.writeFileSync(path.join(DIR, `${slug(route)}.json`), JSON.stringify(report, null, 1));

    expect.soft(r.title).not.toBe("MarginBound");
    expect.soft(r.footer).toContain(STATEMENT);
    expect.soft(r.outbound.some((l) => l.href.startsWith(REPO) && l.inNav)).toBe(true);
    expect.soft(r.outbound.some((l) => l.href.startsWith(REPO) && l.inFooter)).toBe(true);
    if (route !== "/methodology") expect.soft(r.outbound.filter((l) => !l.href.startsWith(REPO))).toEqual([]);
    expect.soft(r.navSystem).toBe(false);
    expect.soft(r.icon, "favicon link").not.toBeNull();
    expect.soft(r.desc).not.toBeNull();
    expect.soft(r.style, "radius, shadow, gradient, filter").toEqual([]);
    expect.soft(r.anims.filter((a) => /xinfinite/.test(a))).toEqual([]);
    expect.soft(r.fonts.every((f) => f.startsWith('"Archivo Variable"'))).toBe(true);
    expect.soft(errors).toEqual([]);
    expect.soft(failed).toEqual([]);
    expect.soft(external).toEqual([]);
    expect.soft(r.imgs).toEqual([]);
  });
}

test("hidden reference page carries noindex", async ({ page }) => {
  await page.goto("/_system");
  await page.waitForLoadState("networkidle");
  const robots = await page.locator('meta[name="robots"]').getAttribute("content");
  expect(robots).toContain("noindex");
});
