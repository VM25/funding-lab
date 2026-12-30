/*
  Inventory: the fund's holdings as blocks, one per asset, on one USD scale. Each block
  splits into what is free to use (liquid) and what is pledged (hatched, never told apart by
  colour alone). Inside the free part, the slice a lender does not lend against, the haircut,
  is drawn open: outlined in liquid, unfilled. What remains filled is the borrowing capacity
  the free holding still gives.

  import { Inventory } from "../../charts";

  <Inventory
    title="What the fund holds and what is already pledged"
    reading="Most Treasuries are free; the haircut takes a thin slice of each."
    rows={inventory.map((r) => ({
      key: r.asset.key, label: r.asset.label, holding: r.holding,
      free: r.locations.find((l) => l.key === "free")!.value,
      pledged: r.locations.filter((l) => l.key !== "free").map((l) => ({ key: l.key, label: l.label, value: l.value })),
      lending: capacityFor(r.asset.key), lendingLabel: "Lent against in tightened funding",
      haircut: eligibilityFor(r.asset.key)?.standby_haircut }))}
    remaining={[{ key: "line", label: "Undrawn uncommitted line", figure: cfg.uncommitted_line }]} />

  Props
    title, reading, note, level   as ChartFrame
    rows        { key, label, holding?: Figure, free: Figure, pledged: { key, label, value }[],
                lending?: Figure | null (what a lender advances against the free part; null when
                the asset is not accepted), lendingLabel?: string, haircut?: Figure,
                note?: string }[]. USD millions.
    remaining   { key, label, figure }[]: borrowing capacity that remains outside the holdings
                (undrawn lines, standby limit), listed under the blocks with exact figures
    selectedKey, onSelect   emphasis of one asset (others recede); arrow keys move between assets

  Pledged segments of zero value are skipped. At 375px every block keeps the full width, the
  asset label sits above its block and the exact values move into the readout.
*/
import type { KeyboardEvent } from "react";
import type { Figure } from "../data/core";
import { formatValue } from "../ui/format";
import { sourceAttrs } from "../ui/Num";
import { AxisX, linearTicks } from "./Axis";
import { ChartFrame, PlotSvg } from "./ChartFrame";
import { HatchDefs, useHatch } from "./glyphs";
import { stepKey, textWidth, useActive } from "./interaction";
import { ChartNum } from "./num";
import { niceCeil, numTick } from "./theme";

export type InventoryRow = {
  key: string;
  label: string;
  holding?: Figure;
  free: Figure;
  pledged: { key: string; label: string; value: Figure }[];
  lending?: Figure | null;
  lendingLabel?: string;
  haircut?: Figure;
  note?: string;
};

type InventoryProps = {
  title: string;
  reading: string;
  note?: string;
  level?: 2 | 3 | 4;
  rows: InventoryRow[];
  remaining?: { key: string; label: string; figure: Figure }[];
  selectedKey?: string;
  onSelect?: (key: string) => void;
};

const v = (f?: Figure | null) => (f && f.value !== null && f.status === "computed" ? f.value : 0);

export function Inventory({ title, reading, note, level, rows, remaining, selectedKey, onSelect }: InventoryProps) {
  const [active, setActive] = useActive(rows.length);
  const hatch = useHatch();
  const focus = active !== null ? rows[active] : rows.find((r) => r.key === selectedKey);

  const readout = focus ? (
    <>
      <span className="mbc-readout__name">
        <strong>{focus.label}</strong>
      </span>
      {focus.holding && (
        <span>
          Held <ChartNum figure={focus.holding} />
        </span>
      )}
      <span className="is-liquid">
        Free <ChartNum figure={focus.free} />
      </span>
      {focus.lending ? (
        <span>
          {focus.lendingLabel ?? "Lent against"} <ChartNum figure={focus.lending} />
          {focus.haircut && (
            <>
              {" "}after a haircut of <ChartNum figure={focus.haircut} />
            </>
          )}
        </span>
      ) : focus.lending === null ? (
        <span>Not accepted as collateral for borrowing</span>
      ) : null}
      {focus.pledged
        .filter((p) => v(p.value) > 0)
        .map((p) => (
          <span key={p.key}>
            {p.label} <ChartNum figure={p.value} />
          </span>
        ))}
    </>
  ) : (
    <span className="mbc-readout__hint">Point at an asset, or use the arrow keys, to read the exact amounts.</span>
  );

  const keyDown = (e: KeyboardEvent<SVGSVGElement>) => {
    if ((e.key === "Enter" || e.key === " ") && active !== null && onSelect) {
      e.preventDefault();
      onSelect(rows[active].key);
      return;
    }
    const next = stepKey(e, active, rows.length);
    if (next !== undefined) setActive(next);
  };

  const pledgedKeys = Array.from(new Map(rows.flatMap((r) => r.pledged.map((p) => [p.key, p.label] as const))).entries());

  return (
    <ChartFrame
      title={title}
      reading={reading}
      note={note}
      level={level}
      readout={readout}
      height={rows.length * 64 + 58}
      controls={<InventoryKey remaining={remaining} />}
      exact={{
        caption: title,
        columns: [
          { key: "label", header: "Asset" },
          { key: "holding", header: "Held", align: "right" },
          { key: "free", header: "Free to use", align: "right" },
          { key: "lending", header: "Lent against", align: "right" },
          ...pledgedKeys.map(([key, label]) => ({ key, header: label, align: "right" as const })),
        ],
        rows: rows.map((r) => {
          const row: Record<string, unknown> = { label: r.label, holding: r.holding ?? null, free: r.free, lending: r.lending ?? (r.lending === null ? "Not accepted" : null) };
          r.pledged.forEach((p) => (row[p.key] = p.value));
          return row as Record<string, never>;
        }),
      }}
    >
      {({ width, height, readoutId }) => {
        const narrow = width < 560;
        const max = niceCeil(Math.max(...rows.map((r) => v(r.holding) || v(r.free) + r.pledged.reduce((s, p) => s + v(p.value), 0)), 1));
        const margin = { top: 6, right: narrow ? 8 : 92, bottom: 46, left: 0 };
        const w = width - margin.left - margin.right;
        const x = (val: number) => (val / max) * w;
        const ticks = linearTicks(0, max, narrow ? 3 : 5);
        const rowH = 64;
        const barH = 20;
        return (
          <PlotSvg
            width={width}
            height={height}
            margin={margin}
            label={`${title}. Up and down arrows move between assets.`}
            describedBy={readoutId}
            focusable
            onKeyDown={keyDown}
            onPointer={(_px, py) => setActive(Math.max(0, Math.min(rows.length - 1, Math.floor(py / rowH))))}
            onLeave={() => setActive(null)}
            defs={<HatchDefs ids={hatch} />}
          >
            {({ h }) => (
              <>
                {ticks.map((t) => (
                  <line key={t} className="mbc-grid" x1={x(t)} x2={x(t)} y1={0} y2={h} />
                ))}
                <AxisX scale={x} ticks={ticks} y={h} width={w} title="Market value, USD millions" format={numTick} />
                {rows.map((r, i) => {
                  const y = i * rowH + 22;
                  const emph = (!selectedKey && active === null) || r.key === selectedKey || active === i;
                  const free = v(r.free);
                  const lend = r.lending ? Math.min(free, v(r.lending)) : null;
                  let cursor = x(free);
                  const total = v(r.holding) || free + r.pledged.reduce((s, p) => s + v(p.value), 0);
                  const totalText = r.holding ? formatValue(v(r.holding), "usd_m") : "";
                  return (
                    <g key={r.key} className={emph ? "mbc-inv" : "mbc-inv is-recede"} onClick={() => onSelect?.(r.key)}>
                      <text className={`mbc-label mbc-halo${emph ? " is-strong" : ""}`} x={0} y={y - 8}>
                        {r.label}
                        {r.note && <tspan className="mbc-sub"> {r.note}</tspan>}
                      </text>
                      {/* Free: what a lender advances (filled) and the haircut slice (open). */}
                      {free > 0 && lend !== null && (
                        <g {...sourceAttrs(r.lending as Figure)}>
                          <rect className="mbc-inv-free" x={0} y={y} width={Math.max(1, x(lend))} height={barH} />
                          {free - lend > 0 && (
                            <rect className="mbc-inv-haircut" x={x(lend) + 0.75} y={y + 0.75} width={Math.max(0.5, x(free - lend) - 1.5)} height={barH - 1.5} />
                          )}
                        </g>
                      )}
                      {free > 0 && lend === null && <rect className="mbc-inv-free is-ineligible" x={0} y={y} width={x(free)} height={barH} {...sourceAttrs(r.free)} />}
                      {r.pledged
                        .filter((p) => v(p.value) > 0)
                        .map((p) => {
                          const x0 = cursor + 1.5;
                          const wd = Math.max(1, x(v(p.value)) - 1.5);
                          cursor += x(v(p.value));
                          return (
                            <g key={p.key} {...sourceAttrs(p.value)}>
                              <rect className="mbc-inv-pledged" x={x0} y={y} width={wd} height={barH} fill={`url(#${hatch.pledged})`} />
                              {!narrow && wd > textWidth(p.label, 10.5) + 10 && (
                                <text className="mbc-inv-in mbc-halo" x={x0 + 6} y={y + barH + 13}>
                                  {p.label}
                                </text>
                              )}
                            </g>
                          );
                        })}
                      {free > 0 && !narrow && lend !== null && x(free - lend) > 46 && (
                        <text className="mbc-inv-in mbc-halo is-liquid" x={x(lend) + 6} y={y + barH + 13}>
                          haircut
                        </text>
                      )}
                      {!narrow && totalText && (
                        <text className="mbc-value mb-figure" x={x(total) + 8} y={y + barH / 2} dy="0.34em" {...(r.holding ? sourceAttrs(r.holding) : {})}>
                          {totalText}
                        </text>
                      )}
                    </g>
                  );
                })}
              </>
            )}
          </PlotSvg>
        );
      }}
    </ChartFrame>
  );
}

/** Key of the block treatments in words, with the capacity that remains outside the holdings. */
export function InventoryKey({ remaining }: { remaining?: { key: string; label: string; figure: Figure }[] }) {
  const hatch = useHatch();
  return (
    <div className="mbc-inv-key">
      <svg width="0" height="0" aria-hidden="true" style={{ position: "absolute" }}>
        <defs>
          <HatchDefs ids={hatch} />
        </defs>
      </svg>
      <span>
        <svg width="22" height="12" aria-hidden="true">
          <rect className="mbc-inv-free" width="22" height="12" />
        </svg>
        Free, lent against
      </span>
      <span>
        <svg width="22" height="12" aria-hidden="true">
          <rect className="mbc-inv-haircut" x="0.75" y="0.75" width="20.5" height="10.5" />
        </svg>
        Free, haircut not lent against
      </span>
      <span>
        <svg width="22" height="12" aria-hidden="true">
          <rect className="mbc-inv-pledged" width="22" height="12" fill={`url(#${hatch.pledged})`} />
        </svg>
        Pledged
      </span>
      {remaining?.map((r) => (
        <span key={r.key} className="mbc-inv-remaining">
          {r.label} <ChartNum figure={r.figure} />
        </span>
      ))}
    </div>
  );
}
