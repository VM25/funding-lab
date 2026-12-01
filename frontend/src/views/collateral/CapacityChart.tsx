/*
  Local chart for the Collateral view: each asset as three aligned bars.
    Held at opening   free (solid teal) then each pledge (hatched), market value
    Repo value        the free holding after the selected funding regime's repo haircut
    Standby value     the free holding after the standby facility haircut
  The haircut is the dashed, unfilled remainder of the free holding, so the cut in capacity
  is visible against what is held. Built on the shared ChartFrame, axis, patterns and tokens;
  the shared ResourceBars has no haircut treatment.
*/
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, ChartFrame, StateKeys, STATE_FILL } from "../../charts";
import { DataTable, figureText, formatShare, formatUsdM, formatValue, sourceAttrs } from "../../ui";

export type Pledge = { key: string; label: string; figure: Figure };

export type CapacityAsset = {
  key: string;
  label: string;
  holding: Figure;
  free: Figure;
  pledges: Pledge[];
  /** Repo lending value under the selected regime; null when the asset is not accepted. */
  repo: Figure | null;
  repoHaircut?: Figure;
  standby: Figure;
  standbyHaircut: Figure;
};

type Props = {
  title: string;
  reading: string;
  assets: CapacityAsset[];
  fundingName: string;
  level?: 2 | 3;
};

const MARGIN = { top: 4, right: 14, bottom: 4, left: 2 };
const TITLE_H = 28;
const TEXT_H = 18;
const HELD_H = 28;
const BAR_H = 14;
const ROW_GAP = 10;
const HELD_ROW = TEXT_H + HELD_H + ROW_GAP;
const CAP_ROW = TEXT_H + BAR_H + ROW_GAP;
const GROUP_GAP = 26;
const GROUP_H = TITLE_H + HELD_ROW + 2 * CAP_ROW + GROUP_GAP;
const AXIS_H = 50;
const COL_GAP = 56;
const TWO_COLS = 760;

const val = (f: Figure | null | undefined) => (f && f.status === "computed" && f.value !== null ? f.value : 0);

function layout(innerWidth: number, n: number) {
  const cols = innerWidth >= TWO_COLS && n > 1 ? 2 : 1;
  const perCol = Math.ceil(n / cols);
  const colW = (innerWidth - (cols - 1) * COL_GAP) / cols;
  return { cols, perCol, colW };
}

export function CapacityChart({ title, reading, assets, fundingName, level = 3 }: Props) {
  const max = Math.max(1, ...assets.map((a) => val(a.holding)));

  const tableRows = assets.flatMap((a) => [
    { key: `${a.key}-held`, asset: a.label, measure: "Held at opening, market value", figure: a.holding },
    { key: `${a.key}-free`, asset: a.label, measure: "Free, market value", figure: a.free },
    ...a.pledges.map((p) => ({ key: `${a.key}-${p.key}`, asset: a.label, measure: `${p.label}, market value`, figure: p.figure })),
    ...(a.repo
      ? [{ key: `${a.key}-repo`, asset: a.label, measure: `Repo lending value, ${fundingName} funding`, figure: a.repo }]
      : []),
    { key: `${a.key}-standby`, asset: a.label, measure: "Standby lending value", figure: a.standby },
  ]);

  return (
    <ChartFrame
      title={title}
      reading={reading}
      level={level}
      margin={MARGIN}
      height={(w) => {
        const { perCol } = layout(w - MARGIN.left - MARGIN.right, assets.length);
        return MARGIN.top + perCol * GROUP_H + AXIS_H + MARGIN.bottom;
      }}
      keys={
        <span className="mb-keys">
          <StateKeys states={["free", "pledged"]} labels={{ free: "Free", pledged: "Pledged" }} />
          <span className="mb-key">
            <span className="collateral__cutkey" aria-hidden="true" />
            Haircut: value not lent against
          </span>
        </span>
      }
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "asset", header: "Asset" },
            { key: "measure", header: "Measure" },
            { key: "figure", header: "USD millions", align: "right", num: { bare: true } },
          ]}
          rows={tableRows}
        />
      }
    >
      {({ innerWidth }) => {
        const { cols, perCol, colW } = layout(innerWidth, assets.length);
        const x = scaleLinear().domain([0, max]).range([0, colW]).nice();
        const ticks = x.ticks(colW < 420 ? 4 : 6);
        const plotH = perCol * GROUP_H - GROUP_GAP;
        return (
          <>
            {Array.from({ length: cols }, (_, c) => (
              <g key={`col-${c}`} transform={`translate(${c * (colW + COL_GAP)},0)`}>
                <AxisBottom
                  scale={x}
                  ticks={ticks}
                  format={(v) => formatValue(v, "usd_m", { bare: true, digits: 0 })}
                  label="USD millions"
                  innerWidth={colW}
                  innerHeight={plotH + 6}
                />
              </g>
            ))}
            {assets.map((a, i) => {
              const c = Math.floor(i / perCol);
              const r = i % perCol;
              const gx = c * (colW + COL_GAP);
              const gy = r * GROUP_H;
              const free = val(a.free);
              const rowY = (k: number) => TITLE_H + (k > 0 ? HELD_ROW + (k - 1) * CAP_ROW : 0);
              let cursor = free;
              const pledgeMarks = a.pledges
                .filter((p) => val(p.figure) > 0)
                .map((p) => {
                  const from = cursor;
                  cursor += val(p.figure);
                  return { p, from, to: cursor };
                });
              const capRow = (k: number, label: string, fig: Figure | null, haircut?: Figure) => {
                const y0 = rowY(k);
                const lent = val(fig);
                const ratio = free > 0 ? Math.min(1, lent / free) : 0;
                return (
                  <g {...(fig ? sourceAttrs(fig) : {})} role="img" aria-label={`${a.label}, ${label}: ${fig ? figureText(fig) : "not accepted"}`}>
                    <text className="collateral__rowlabel" x={0} y={y0 + 12}>
                      {label}
                      {haircut && (
                        <tspan className="collateral__rowsub">
                          , <tspan {...sourceAttrs(haircut)}>{haircut.value !== null ? formatShare(haircut.value) : figureText(haircut)}</tspan> haircut
                        </tspan>
                      )}
                    </text>
                    <text className="collateral__rowvalue" x={colW} y={y0 + 12} textAnchor="end">
                      {fig ? formatUsdM(lent) : "Not accepted"}
                    </text>
                    {fig && free > 0 && (
                      <>
                        <rect className="collateral__cut" x={0.5} y={y0 + TEXT_H + 0.5} width={Math.max(0, x(free) - 1)} height={BAR_H - 1} />
                        <rect
                          className="collateral__lent"
                          data-motion="move"
                          x={0}
                          y={y0 + TEXT_H}
                          width={x(free)}
                          height={BAR_H}
                          style={{ transform: `scaleX(${ratio})` }}
                        />
                      </>
                    )}
                  </g>
                );
              };
              /* Gridlines run only through the bar bands, never through titles, labels or totals */
              const bands: [number, number][] = [
                [rowY(0) + TEXT_H, HELD_H],
                ...(a.repo ? [[rowY(1) + TEXT_H, BAR_H] as [number, number]] : []),
                [rowY(2) + TEXT_H, BAR_H],
              ];
              return (
                <g key={a.key} transform={`translate(${gx},${gy})`}>
                  {ticks.map((t) =>
                    bands.map(([y, h]) => <line key={`${t}-${y}`} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={y} y2={y + h} />),
                  )}
                  <text className={`collateral__asset${colW < 480 ? " is-narrow" : ""}`} x={0} y={17}>
                    {a.label}
                  </text>
                  <g {...sourceAttrs(a.holding)} role="img" aria-label={`${a.label}, held at opening: ${figureText(a.holding)}`}>
                    <text className="collateral__rowlabel" x={0} y={rowY(0) + 12}>
                      Held at opening
                    </text>
                    <text className="collateral__rowvalue" x={colW} y={rowY(0) + 12} textAnchor="end">
                      {formatUsdM(val(a.holding))}
                    </text>
                  </g>
                  {free > 0 && (
                    <g {...sourceAttrs(a.free)} role="img" aria-label={`${a.label}, free: ${figureText(a.free)}`}>
                      <rect x={0} y={rowY(0) + TEXT_H} width={x(free)} height={HELD_H} fill={STATE_FILL.free} />
                      {x(free) >= 44 && (
                        <text className="collateral__segval is-light" x={5} y={rowY(0) + TEXT_H + 18}>
                          {formatValue(free, "usd_m", { bare: true })}
                        </text>
                      )}
                    </g>
                  )}
                  {pledgeMarks.map(({ p, from, to }) => {
                    const w = x(to) - x(from);
                    const text = `${p.label} ${formatValue(val(p.figure), "usd_m", { bare: true })}`;
                    const fits = w >= text.length * 6 + 10;
                    const short = formatValue(val(p.figure), "usd_m", { bare: true });
                    const fitsShort = w >= short.length * 6.2 + 10;
                    return (
                      <g key={p.key} {...sourceAttrs(p.figure)} role="img" aria-label={`${a.label}, ${p.label}: ${figureText(p.figure)}`}>
                        <rect className="collateral__pledged" x={x(from)} y={rowY(0) + TEXT_H} width={w} height={HELD_H} fill={STATE_FILL.pledged} />
                        <line className="collateral__sep" x1={x(from)} x2={x(from)} y1={rowY(0) + TEXT_H} y2={rowY(0) + TEXT_H + HELD_H} />
                        {(fits || fitsShort) && (
                          <text className="collateral__segval is-boxed" x={x(from) + 5} y={rowY(0) + TEXT_H + 18}>
                            {fits ? text : short}
                          </text>
                        )}
                      </g>
                    );
                  })}
                  {capRow(1, "Repo lending value", a.repo, a.repo ? a.repoHaircut : undefined)}
                  {capRow(2, "Standby lending value", a.standby, a.standbyHaircut)}
                </g>
              );
            })}
          </>
        );
      }}
    </ChartFrame>
  );
}
