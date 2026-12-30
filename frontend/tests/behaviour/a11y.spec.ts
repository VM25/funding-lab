/*
  Accessibility: axe (WCAG 2.0, 2.1, 2.2 A and AA) on every view in its default state and in
  further states; heading order, landmarks, chart text alternatives, target sizes, contrast of
  the colour tokens and of chart marks, reduced motion, and no information by colour alone.
*/
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { ROUTES, open, revealAll } from "./helpers";

const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22a", "wcag22aa"];

type Finding = { rule: string; impact: string; help: string; targets: string[] };

async function axe(page: Page, state: string): Promise<Finding[]> {
  const res = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  return res.violations.map((v) => ({
    rule: v.id,
    impact: v.impact ?? "",
    help: `${state}: ${v.help}`,
    targets: v.nodes.slice(0, 6).map((n) => `${n.target.join(" ")}${n.failureSummary ? ` | ${n.failureSummary.split("\n").slice(1, 2).join("")}` : ""}`),
  }));
}

/** States beyond the default for each interactive view. */
const STATES: Record<string, { name: string; act: (page: Page) => Promise<void> }[]> = {
  "/": [
    { name: "severe funding, buffer", act: async (p) => p.goto("/?fund=reference&funding=severe&market=equity-stressed&policy=buffer") },
    { name: "tables open", act: async (p) => openTables(p) },
  ],
  "/funding": [
    { name: "severe, never sells, day 1", act: async (p) => { await p.goto("/funding?fund=reference&funding=severe&market=rate-stressed&policy=never-sells"); await p.locator("main .mb-scrubber__input").first().focus(); await p.keyboard.press("Home"); } },
    { name: "other fund (not computed)", act: async (p) => p.goto("/funding?fund=leverage-6.4&funding=tightened&market=rate-stressed&policy=waterfall") },
    { name: "tables open", act: async (p) => openTables(p) },
  ],
  "/counterparty": [
    { name: "all segmented options moved", act: async (p) => moveAllSegmented(p) },
    { name: "tables open", act: async (p) => openTables(p) },
  ],
  "/collateral": [
    { name: "normal, optimising", act: async (p) => p.goto("/collateral?fund=reference&funding=normal&market=full-sample&policy=optimising") },
    { name: "tables open", act: async (p) => openTables(p) },
  ],
  "/stress": [
    { name: "uncomputed combination", act: async (p) => p.goto("/stress?fund=leverage-2.4&funding=normal&market=rate-stressed&policy=optimising") },
    { name: "path at failure, tables open", act: async (p) => { await pathAtFailure(p); await openTables(p); } },
  ],
  "/reverse-stress": [
    { name: "never sells (map not computed)", act: async (p) => p.goto("/reverse-stress?fund=reference&funding=tightened&market=rate-stressed&policy=never-sells") },
    { name: "point selected and followed, tables open", act: async (p) => { await p.locator("main g.mbc-bm-cell").nth(20).click(); const f = p.getByRole("button", { name: "Follow this failure day by day" }); if (await f.count()) await f.click(); await openTables(p); } },
  ],
  "/methodology": [
    { name: "topic chosen, tables open", act: async (p) => { await p.locator("nav[aria-label='Methodology topics'] a").nth(4).click(); await openTables(p); } },
  ],
};

/** Moves the stress path explorer's day scrubber to the first missed payment, when a policy misses one. */
async function pathAtFailure(page: Page) {
  const marker = page.locator("#stress-paths .mb-scrubber__marker--stress").first();
  if (!(await marker.count())) return;
  const input = page.locator("#stress-paths .mb-scrubber__input");
  const max = Number(await input.getAttribute("max"));
  const pct = await marker.evaluate((m) => parseFloat((m as HTMLElement).style.left));
  await input.fill(String(Math.round((pct / 100) * max)));
}

async function openTables(page: Page) {
  const buttons = page.getByRole("button", { name: "Show data table" });
  while ((await buttons.count()) > 0) await buttons.first().click();
  const closed = page.locator("main details:not([open]) > summary");
  while ((await closed.count()) > 0) await closed.first().click();
}

async function moveAllSegmented(page: Page) {
  const groups = page.locator("main fieldset:has(input[type=radio])");
  for (let i = 0; i < (await groups.count()); i++) {
    const last = groups.nth(i).locator("input[type=radio]:not(:disabled)").last();
    if (await last.isVisible()) await last.click();
  }
}

for (const route of ROUTES) {
  test(`axe ${route}`, async ({ page }) => {
    test.setTimeout(120_000);
    const all: Finding[] = [];
    for (const width of [1440, 375]) {
      await page.setViewportSize({ width, height: 900 });
      await open(page, route);
      await revealAll(page);
      all.push(...(await axe(page, `default @${width}`)));
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    for (const st of STATES[route] ?? []) {
      await open(page, route);
      await st.act(page);
      await page.waitForLoadState("networkidle");
      await page.waitForTimeout(250);
      await revealAll(page);
      all.push(...(await axe(page, st.name)));
    }
    const serious = all.filter((f) => f.impact === "serious" || f.impact === "critical");
    const moderate = all.filter((f) => f.impact === "moderate" || f.impact === "minor");
    test.info().annotations.push({ type: "axe", description: JSON.stringify(all, null, 1) });
    expect.soft(serious, "serious or critical axe violations").toEqual([]);
    expect.soft(moderate, "moderate or minor axe violations").toEqual([]);
  });
}

for (const route of [...ROUTES, "/not-a-page"]) {
  test(`structure ${route}: headings, landmarks, chart alternatives, names`, async ({ page }) => {
    await open(page, route);
    await openTables(page);
    const r = await page.evaluate(() => {
      const out: string[] = [];
      const h1 = document.querySelectorAll("h1");
      if (h1.length !== 1) out.push(`h1 count ${h1.length}`);
      let prev = 0;
      for (const h of document.querySelectorAll<HTMLElement>("h1, h2, h3, h4, h5, h6")) {
        if (h.closest("[hidden], .mb-visually-hidden")) continue;
        const lvl = Number(h.tagName[1]);
        if (prev && lvl > prev + 1) out.push(`heading level skips from h${prev} to h${lvl}: "${h.textContent?.trim().slice(0, 60)}"`);
        prev = lvl;
      }
      const count = (sel: string) => document.querySelectorAll(sel).length;
      if (count("body > #root > header, #root > header, header.mb-masthead") !== 1) out.push("banner landmark count");
      if (count("main") !== 1) out.push("main count");
      if (count("footer") < 1) out.push("footer missing");
      if (!document.querySelector("header nav[aria-label]")) out.push("masthead nav has no name");
      // Charts: every SVG of meaning has a name, and every chart frame offers a table.
      const nameOf = (svg: Element) => {
        const ids = (svg.getAttribute("aria-labelledby") ?? "").split(/\s+/).filter(Boolean);
        return (svg.getAttribute("aria-label") ?? "") + ids.map((i) => document.getElementById(i)?.textContent ?? "").join(" ");
      };
      for (const svg of document.querySelectorAll<SVGElement>("main svg")) {
        const r = svg.getBoundingClientRect();
        if (r.width < 60 || r.height < 40) continue;
        if (svg.closest("[aria-hidden='true']")) continue;
        const role = svg.getAttribute("role");
        const name = nameOf(svg);
        // A chart operated from the keyboard (tabindex 0) is a named group; every other chart is a named image.
        const roleOk = role === "img" || (role === "group" && svg.getAttribute("tabindex") === "0");
        if (!roleOk || !name.trim()) out.push(`chart without a text alternative: svg in "${svg.closest("figure, section")?.querySelector("h2,h3,h4")?.textContent?.trim().slice(0, 60)}"`);
      }
      for (const fig of document.querySelectorAll<HTMLElement>("main figure")) {
        if (!fig.querySelector("svg")) continue;
        const hasTable = !!fig.querySelector("table") || !!fig.querySelector("button[aria-controls]") || !!fig.parentElement?.querySelector("table");
        // A figure that is not a chart frame (a tally of one estimate, the make-up of one shock) may
        // instead name its image with every value it draws: a name with figures in it that holds
        // each number printed in the drawing.
        const drawn = [...fig.querySelectorAll<SVGSVGElement>("svg")].filter((s) => !s.closest("[aria-hidden='true']"));
        const statesAll =
          !fig.matches(".mbc") &&
          drawn.length > 0 &&
          drawn.every((s) => {
            const name = nameOf(s);
            const printed = [...s.querySelectorAll("text")].flatMap((t) => (t.textContent ?? "").match(/[-+\u2212]?\d[\d,.]*%?/g) ?? []);
            return s.getAttribute("role") === "img" && /\d/.test(name) && printed.every((n) => name.includes(n));
          });
        if (!hasTable && !statesAll)
          out.push(`chart with no data table: "${(fig.querySelector("h2,h3,h4,figcaption") ?? fig.querySelector("svg[aria-label]"))?.textContent?.trim().slice(0, 60) || fig.className}"`);
      }
      return out;
    });
    expect(r).toEqual([]);
  });
}

for (const width of [375, 1440]) {
  test(`target sizes at ${width}`, async ({ page }) => {
    test.setTimeout(120_000);
    await page.setViewportSize({ width, height: 900 });
    const small: string[] = [];
    for (const route of ROUTES) {
      await open(page, route);
      await openTables(page);
      const found = await page.evaluate(() => {
        const sel = "a[href], button, select, summary, input:not([type=hidden]), [role=gridcell][tabindex], [tabindex='0']";
        const els = [...document.querySelectorAll<HTMLElement>(sel)].filter((e) => {
          const r = e.getBoundingClientRect();
          return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== "hidden" && !e.closest("[hidden]");
        });
        const rects = els.map((e) => {
          // A visually hidden native input is operated through its label.
          if (e.matches("input") && e.getBoundingClientRect().width <= 2) {
            const l = e.id ? document.querySelector(`label[for="${CSS.escape(e.id)}"]`) : e.closest("label");
            if (l) return l.getBoundingClientRect();
          }
          return e.getBoundingClientRect();
        });
        const out: string[] = [];
        els.forEach((e, i) => {
          const r = rects[i];
          if (r.width >= 24 && r.height >= 24) return;
          if (e.classList.contains("mb-skip")) return;
          // Inline exception: a link inside a sentence.
          if (e.matches("a") && e.closest("p, li, dd, td, figcaption") && getComputedStyle(e).display === "inline") return;
          // Scroll regions are not pointer targets.
          if (e.getAttribute("role") === "region") return;
          // Spacing exception: a 24px circle centred on the target touches no other target.
          const cx = r.left + r.width / 2;
          const cy = r.top + r.height / 2;
          const clash = rects.some((o, j) => {
            if (j === i || els[j].contains(e) || e.contains(els[j])) return false;
            const dx = Math.max(o.left - cx, 0, cx - o.right);
            const dy = Math.max(o.top - cy, 0, cy - o.bottom);
            return Math.hypot(dx, dy) < 12;
          });
          if (clash) out.push(`${e.tagName.toLowerCase()} "${(e.getAttribute("aria-label") ?? e.textContent ?? "").trim().slice(0, 40)}" ${Math.round(r.width)}x${Math.round(r.height)}`);
        });
        return out;
      });
      small.push(...found.map((f) => `${route}: ${f}`));
    }
    expect([...new Set(small)]).toEqual([]);
  });
}

/** WCAG relative luminance and contrast ratio. */
function lum(hex: string) {
  const v = hex.replace("#", "");
  const c = [0, 2, 4].map((i) => parseInt(v.slice(i, i + 2), 16) / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}
function ratio(a: string, b: string) {
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

test("contrast of token pairs", async ({ page }) => {
  await open(page, "/");
  // Tokens are read as each surface resolves them: the deep and field bands remap ink, failure and focus tokens
  const surfaces = await page.evaluate(() => {
    const names = ["ground", "ground-deep", "ground-lift", "ink", "ink-soft", "ink-muted", "field", "on-field", "on-field-soft", "on-field-fail", "state-free", "state-free-text", "state-owed", "state-fail", "state-fail-text", "state-fail-deep", "state-none", "focus", "focus-on-dark", "policy-never", "policy-waterfall", "policy-buffer", "policy-borrowed", "policy-optimising"];
    const read = (el: Element) => {
      const cs = getComputedStyle(el);
      return Object.fromEntries(names.map((n) => [n, cs.getPropertyValue(`--${n}`).trim()]));
    };
    const probe = (cls: string) => {
      const d = document.createElement("div");
      d.className = cls;
      document.body.appendChild(d);
      const v = read(d);
      d.remove();
      return v;
    };
    return { root: read(document.documentElement), deep: probe("mb-band mb-band--deep"), field: probe("mb-band mb-band--field") };
  });
  const t = surfaces.root;
  const surfaceOf: Record<string, Record<string, string>> = { ground: surfaces.root, "ground-lift": surfaces.root, "ground-deep": surfaces.deep, field: surfaces.field };
  const failures: string[] = [];
  const table: string[] = [];
  const check = (fg: string, bg: string, min: number) => {
    const s = surfaceOf[bg] ?? t;
    const r = ratio(s[fg], t[bg]);
    table.push(`${fg} on ${bg}: ${r.toFixed(2)} (needs ${min})`);
    if (r < min) failures.push(`${fg} ${s[fg]} on ${bg} ${t[bg]}: ${r.toFixed(2)} < ${min}`);
  };
  for (const bg of ["ground", "ground-deep", "ground-lift"]) {
    for (const fg of ["ink", "ink-soft", "ink-muted", "state-fail-text", "state-free-text"]) check(fg, bg, 4.5);
    for (const fg of ["state-free", "state-owed", "state-fail", "state-none", "focus", "policy-never", "policy-waterfall", "policy-buffer", "policy-borrowed", "policy-optimising"]) check(fg, bg, 3);
  }
  for (const fg of ["on-field", "on-field-soft", "on-field-fail"]) check(fg, "field", 4.5);
  check("focus", "field", 3);
  for (const bg of ["ink", "state-fail-deep", "state-owed"]) check("focus-on-dark", bg, 3);
  check("on-field", "state-fail-deep", 4.5);
  check("ground", "ink", 4.5);
  test.info().annotations.push({ type: "contrast", description: table.join("\n") });
  expect(failures).toEqual([]);
});

test("contrast of chart marks against their background", async ({ page }) => {
  test.setTimeout(120_000);
  const low: string[] = [];
  for (const route of ROUTES) {
    await open(page, route);
    await revealAll(page);
    const found = await page.evaluate(() => {
      const parse = (c: string) => {
        const m = c.match(/rgba?\(([^)]+)\)/);
        if (!m) return null;
        const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number);
        return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 };
      };
      const L = (c: { r: number; g: number; b: number }) => {
        const f = (x: number) => ((x /= 255) <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
        return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b);
      };
      const bgOf = (el: Element) => {
        for (let e: Element | null = el; e; e = e.parentElement) {
          if (e instanceof SVGElement && !(e instanceof SVGSVGElement)) continue;
          const c = parse(getComputedStyle(e).backgroundColor);
          if (c && c.a > 0.5) return c;
        }
        return parse(getComputedStyle(document.body).backgroundColor)!;
      };
      const out: string[] = [];
      const chart = 'main svg:is([role=img], [role=group][tabindex="0"])';
      const marks = document.querySelectorAll<SVGGraphicsElement>(["path", "circle", "rect", "polyline", "line"].map((t) => `${chart} ${t}`).join(", "));
      for (const m of marks) {
        const cls = m.getAttribute("class") ?? "";
        // Grid, ticks, hit areas and the selected-day column are not data marks.
        if (/grid|tick|hit|track|rule-soft|domain|ax__|selcol/.test(cls)) continue;
        const box = m.getBoundingClientRect();
        if (box.width === 0 && box.height === 0) continue;
        // A bar segment that carries its own printed value does not rely on the fill alone.
        if (m.tagName === "rect" && (m.parentElement?.querySelector("text")?.textContent ?? "").trim()) continue;
        const cs = getComputedStyle(m);
        if (cs.visibility === "hidden" || Number(cs.opacity) < 0.3) continue;
        // A mark drawn over another opaque mark (a bar across a filled cell) is read against that mark.
        const box2 = m.getBoundingClientRect();
        let under: ReturnType<typeof parse> = null;
        for (let s = m.previousElementSibling; s && !under; s = s.previousElementSibling) {
          if (!(s instanceof SVGGeometryElement)) continue;
          const b = s.getBoundingClientRect();
          if (b.left > box2.left || b.right < box2.right || b.top > box2.top || b.bottom < box2.bottom) continue;
          const sf = getComputedStyle(s).fill;
          const c = sf.startsWith("url") ? null : parse(sf);
          if (c && c.a > 0.5) under = c;
        }
        const bg = under ?? bgOf(m.ownerSVGElement ?? m);
        const same = (paint: string) => {
          const c = parse(paint);
          return !!c && c.r === bg.r && c.g === bg.g && c.b === bg.b;
        };
        const contrast = (paint: string | null) => {
          const c = paint ? parse(paint) : null;
          if (!c || c.a < 0.5) return 0;
          const [a, b] = [L(c), L(bg)].sort((x, y) => y - x);
          return (a + 0.05) / (b + 0.05);
        };
        // A line has no interior to fill; a fill equal to the background is a hollow mark's knock-out, not an edge.
        const fillR = m.tagName !== "line" && cs.fill !== "none" && !cs.fill.startsWith("url") && Number(cs.fillOpacity) > 0.5 && !same(cs.fill) ? contrast(cs.fill) : 0;
        const strokeR = cs.stroke !== "none" && Number(cs.strokeOpacity) > 0.5 && parseFloat(cs.strokeWidth) > 0 ? contrast(cs.stroke) : 0;
        if (!fillR && !strokeR) continue;
        // A mark is identified by its strongest edge: a hollow ring by its stroke, a bar by its fill or outline.
        const r = Math.max(fillR, strokeR);
        const paint = r === fillR ? cs.fill : cs.stroke;
        if (r < 3) {
          const title = m.closest("figure")?.querySelector("h2,h3,h4")?.textContent?.trim().slice(0, 50) ?? "chart";
          out.push(`"${title}" ${m.tagName}.${cls.split(" ")[0] || "-"} ${paint} on rgb(${bg.r},${bg.g},${bg.b}) = ${r.toFixed(2)}`);
        }
      }
      return [...new Set(out)];
    });
    low.push(...found.map((f) => `${route}: ${f}`));
  }
  expect(low).toEqual([]);
});

test("reduced motion: no movement animations, and data positions are kept", async ({ browser }) => {
  const results: string[] = [];
  for (const motion of ["no-preference", "reduce"] as const) {
    const ctx = await browser.newContext({ reducedMotion: motion, viewport: { width: 1440, height: 900 } });
    const page = await ctx.newPage();
    await open(page, "/stress");
    await pathAtFailure(page);
    await page.waitForTimeout(400);
    // The day cursor, the missed-payment marks and the day markers of the path explorer.
    const stress = await page.evaluate(() =>
      [...document.querySelectorAll<SVGGraphicsElement>("#stress-paths .mbc-cursor, #stress-paths .mbc-marker")].map((g) => Math.round(g.getBoundingClientRect().left)),
    );
    await open(page, "/collateral");
    // Lent-against bars of the holdings chart and the counted-value bars of the coverage figures.
    const lent = await page.evaluate(() =>
      [...document.querySelectorAll<Element>("main .mbc-plot rect.mbc-inv-free, main .collateral-cover__counted")].map((r) => Math.round(r.getBoundingClientRect().width)),
    );
    // Interact and record running animations that move things.
    await open(page, "/counterparty");
    const groups = page.locator("main fieldset:has(input[type=radio])");
    const moving: string[] = [];
    for (let i = 0; i < Math.min(4, await groups.count()); i++) {
      const last = groups.nth(i).locator("input[type=radio]:not(:disabled)").last();
      await last.click();
      moving.push(
        ...(await page.evaluate(() =>
          document
            .getAnimations()
            .filter((a) => {
              const kf = (a.effect as KeyframeEffect | null)?.getKeyframes() ?? [];
              const props = a instanceof CSSTransition ? [a.transitionProperty] : kf.flatMap((k) => Object.keys(k));
              return props.some((p) => /transform|translate|scale|rotate|left|top/.test(p));
            })
            .map((a) => `${(a as CSSAnimation).animationName ?? (a as CSSTransition).transitionProperty} on ${((a.effect as KeyframeEffect).target as Element)?.className}`),
        )),
      );
    }
    results.push(JSON.stringify({ motion, stress, lent, moving }));
    if (motion === "reduce") expect.soft(moving, "movement animations under reduced motion").toEqual([]);
    await ctx.close();
  }
  const [normal, reduced] = results.map((r) => JSON.parse(r));
  expect.soft(normal.stress.length, "stress path cursor and markers found").toBeGreaterThan(0);
  expect.soft(normal.lent.length, "collateral lending-value bars found").toBeGreaterThan(0);
  expect.soft(reduced.stress, "stress path cursor and dot keep their day position under reduced motion").toEqual(normal.stress);
  expect.soft(reduced.lent, "collateral lending-value bars keep their width under reduced motion").toEqual(normal.lent);
});

test("no information by colour alone in policy and state charts", async ({ page }) => {
  test.setTimeout(120_000);
  const problems: string[] = [];
  for (const route of ROUTES) {
    await open(page, route);
    const found = await page.evaluate(() => {
      const root = getComputedStyle(document.documentElement);
      const policy = ["never", "waterfall", "buffer", "borrowed", "optimising"].map((p) => root.getPropertyValue(`--policy-${p}`).trim().toLowerCase());
      const toHex = (c: string) => {
        const m = c.match(/\d+(\.\d+)?/g);
        if (!m || c === "none") return "";
        return "#" + m.slice(0, 3).map((x) => Number(x).toString(16).padStart(2, "0")).join("");
      };
      const out: string[] = [];
      for (const svg of document.querySelectorAll<SVGSVGElement>('main svg:is([role=img], [role=group][tabindex="0"])')) {
        const title = svg.closest("figure")?.querySelector("h2,h3,h4")?.textContent?.trim().slice(0, 50) ?? "chart";
        const sig = new Map<string, Set<string>>();
        for (const el of svg.querySelectorAll<SVGGraphicsElement>("path, circle, rect, line, polyline, polygon")) {
          const cs = getComputedStyle(el);
          const s = toHex(cs.stroke);
          const f = toHex(cs.fill);
          const col = policy.find((p) => p === s || p === f);
          if (!col) continue;
          const shape = el.tagName === "path" ? `path:${(el.getAttribute("d") ?? "").replace(/[-\d.e]+/g, "").slice(0, 40)}` : el.tagName;
          const dash = cs.strokeDasharray === "none" ? "solid" : cs.strokeDasharray.replace(/px/g, "");
          const hollow = f === col ? "filled" : "hollow";
          if (!sig.has(col)) sig.set(col, new Set());
          sig.get(col)!.add(`${shape}|${dash}|${hollow}`);
        }
        const cols = [...sig.keys()];
        // Rows or series labelled directly with the policy name do not rely on colour.
        const names = ["Never sells", "Waterfall", "Buffer", "Borrowed buffer", "Optimising"].filter((n) =>
          [...svg.querySelectorAll("text")].some((t) => (t.textContent ?? "").trim().startsWith(n)),
        );
        if (names.length >= cols.length) continue;
        for (let i = 0; i < cols.length; i++)
          for (let j = i + 1; j < cols.length; j++) {
            const a = [...sig.get(cols[i])!].sort().join(",");
            const b = [...sig.get(cols[j])!].sort().join(",");
            if (a === b) out.push(`"${title}": two policies drawn identically apart from colour (${cols[i]} / ${cols[j]}: ${a})`);
          }
        // Free and pledged in one chart: pledged must be hatched.
        const text = svg.textContent ?? "";
        const fills = [...svg.querySelectorAll("*")].flatMap((e) => [e.getAttribute("fill"), getComputedStyle(e).fill]);
        const hatched = (f: string | null) => {
          const id = f?.match(/url\(["']?#([^"')]+)/)?.[1];
          return !!id && document.getElementById(id)?.tagName.toLowerCase() === "pattern";
        };
        if (/Pledged/i.test(text) && /Free/i.test(text) && !fills.some(hatched)) out.push(`"${title}": free and pledged without a hatch`);
      }
      return out;
    });
    problems.push(...found.map((f) => `${route}: ${f}`));
  }
  expect(problems).toEqual([]);
});
