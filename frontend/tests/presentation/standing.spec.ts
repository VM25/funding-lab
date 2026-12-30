/*
  Standing items on every route and the prohibited aesthetics, read from computed styles:
  page title, standing statement, repository link in navigation and footer, outbound links,
  hidden reference page, favicon and description, no radius beyond the control radius (8px, or
  50% on a round mark of at most 24px), no shadows, no gradients outside state patterns, no
  looping animation, only the self-hosted variable families the app imports, no console errors
  or failed requests.
*/
import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { OUT, ROUTES, slug } from "./routes";

const REPO = "https://github.com/VM25/funding-lab";
const STATEMENT = "Modelled results for a synthetic institution. Not an estimate for any actual fund.";
const DIR = path.join(OUT, "standing");

// The largest radius allowed (the control radius in src/styles/tokens.css), and the largest round
// mark (a dot, the slider thumb) that may be drawn with a 50% radius.
const MAX_RADIUS_PX = 8;
const MAX_ROUND_MARK_PX = 24;

// The font families the app self-hosts: every @fontsource-variable package imported under src/,
// with the family name its stylesheet declares.
const FAMILIES: string[] = (() => {
  const src = path.resolve(process.cwd(), "src");
  const files: string[] = [];
  const walk = (d: string) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      if (e.isDirectory()) walk(path.join(d, e.name));
      else if (/\.(tsx?|css)$/.test(e.name)) files.push(path.join(d, e.name));
    }
  };
  walk(src);
  const families = new Set<string>();
  for (const f of files) {
    for (const m of fs.readFileSync(f, "utf8").matchAll(/import\s+["'](@fontsource-variable\/[^"']+)["']/g)) {
      const spec = m[1].endsWith(".css") ? m[1] : `${m[1]}/index.css`;
      const css = fs.readFileSync(path.resolve(process.cwd(), "node_modules", spec), "utf8");
      for (const fm of css.matchAll(/font-family:\s*['"]([^'"]+)['"]/g)) families.add(fm[1]);
    }
  }
  return [...families];
})();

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
      // Requests to the site's own host (local or deployed) are not outside requests.
      const own = new URL(process.env.SITE_URL ?? "http://localhost:5173").hostname;
      if (u.hostname !== own && u.hostname !== "localhost" && u.hostname !== "127.0.0.1") external.push(r.url());
    });

    await page.goto(route);
    await page.locator("main h1").first().waitFor();
    await page.waitForLoadState("networkidle");
    await page.evaluate(() => document.fonts.ready);

    const r = await page.evaluate(({ maxRadius, maxMark }) => {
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
        // A corner may be "8px" or "8px 4px" (elliptical); every length in it is checked.
        const roundMark = r.width <= maxMark && r.height <= maxMark;
        const allowed = (corner: string) =>
          corner.split(/\s+/).every((v) => (v.endsWith("%") ? parseFloat(v) === 0 || (parseFloat(v) === 50 && roundMark) : parseFloat(v) <= maxRadius));
        if (!radius.every(allowed)) style.push(`radius ${radius.join(" ")} ${Math.round(r.width)}x${Math.round(r.height)} ${tag}`);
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
      // Radius on SVG rects, held to the same limits.
      document.querySelectorAll("svg rect[rx], svg rect[ry]").forEach((rc) => {
        const b = rc.getBoundingClientRect();
        const roundMark = b.width <= maxMark && b.height <= maxMark;
        const ok = (v: string | null) => !v || (v.trim().endsWith("%") ? parseFloat(v) === 0 || (parseFloat(v) === 50 && roundMark) : parseFloat(v) <= maxRadius);
        if (!ok(rc.getAttribute("rx")) || !ok(rc.getAttribute("ry"))) style.push(`svg rect rx ${rc.getAttribute("rx")} ry ${rc.getAttribute("ry")} ${rc.getAttribute("class")}`);
      });
      document.querySelectorAll("svg linearGradient, svg radialGradient, svg filter").forEach((g) => style.push(`svg ${g.tagName} ${g.id}`));
      // No raster images. The one exception is the trial field's canvas (src/charts/TrialField.tsx),
      // which draws up to 8,000 marks that would be too slow as page elements: it must be hidden
      // from assistive technology inside a field that carries the figure as its accessible name.
      const imgs = Array.from(document.querySelectorAll("img, picture, video, canvas"))
        .filter((i) => {
          if (i.tagName !== "CANVAS") return true;
          const field = i.closest(".mbc-tf__field");
          return !(i.getAttribute("aria-hidden") === "true" && field && (field.getAttribute("aria-label") ?? "").trim());
        })
        .map((i) => i.tagName);
      const loadedFaces = Array.from(document.fonts).filter((f) => f.status === "loaded").map((f) => f.family);
      return { title: document.title, outbound, navSystem, icon, desc, robots, footer, style: Array.from(new Set(style)), fonts: Array.from(fonts), anims: Array.from(new Set(anims)), imgs, loadedFaces: Array.from(new Set(loadedFaces)) };
    }, { maxRadius: MAX_RADIUS_PX, maxMark: MAX_ROUND_MARK_PX });

    const favicon = await page.request.get("/favicon.ico");
    const report = { ...r, errors, failed, external, faviconStatus: favicon.status(), faviconType: favicon.headers()["content-type"] };
    fs.mkdirSync(DIR, { recursive: true });
    fs.writeFileSync(path.join(DIR, `${slug(route)}.json`), JSON.stringify(report, null, 1));

    expect.soft(r.title).not.toBe("MarginBound");
    // The two sentences sit in separate elements, so the text may break between them.
    expect.soft(r.footer.replace(/\s+/g, " ")).toContain(STATEMENT);
    expect.soft(r.outbound.some((l) => l.href.startsWith(REPO) && l.inNav)).toBe(true);
    expect.soft(r.outbound.some((l) => l.href.startsWith(REPO) && l.inFooter)).toBe(true);
    if (route !== "/methodology") expect.soft(r.outbound.filter((l) => !l.href.startsWith(REPO))).toEqual([]);
    expect.soft(r.navSystem).toBe(false);
    expect.soft(r.icon, "favicon link").not.toBeNull();
    expect.soft(r.desc).not.toBeNull();
    expect.soft(r.style, "radius, shadow, gradient, filter").toEqual([]);
    expect.soft(r.anims.filter((a) => /xinfinite/.test(a))).toEqual([]);
    expect.soft(FAMILIES.length, "self-hosted variable families imported by the app").toBeGreaterThan(0);
    expect.soft(r.fonts.filter((f) => !FAMILIES.some((fam) => f.startsWith(`"${fam}"`))), `font families other than ${FAMILIES.join(", ")}`).toEqual([]);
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
