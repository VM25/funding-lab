/*
  A local chart for figures that vary with the dependence setting (wrong-way dependence,
  expected credit loss). x is the setting, y the figure; each series has its own dash and
  marker, intervals are drawn as whiskers, and series are labelled at their right end.
  The shared IntervalDotPlot draws one figure per row, so this variant is kept in the view.
*/
import type { ReactNode } from "react";
import { line } from "d3-shape";
import { scaleLinear } from "d3-scale";
import type { Figure } from "../../data/core";
import { AxisBottom, AxisLeft, ChartFrame, MarkerPath, type MarkerShape } from "../../charts";
import { figureText, formatValue, sourceAttrs } from "../../ui";

export type SettingPoint = { x: number; xLabel: string; figure: Figure };
export type SettingSeries = { key: string; label: string; dash: string; marker: MarkerShape; points: SettingPoint[] };

type Props = {
  title: string;
  reading: string;
  series: SettingSeries[];
  yLabel: string;
  yMax: number;
  yFormat: (v: number) => string;
  reference?: { y: number; label: string };
  table: ReactNode;
  intervalLabel?: string;
};

export function SettingChart({ title, reading, series, yLabel, yMax, yFormat, reference, table, intervalLabel = "95% interval" }: Props) {
  const xs = Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.x)))).sort((a, b) => a - b);
  const xLabels = new Map(series.flatMap((s) => s.points.map((p) => [p.x, p.xLabel] as const)));
  return (
    <ChartFrame
      level={3}
      title={title}
      reading={reading}
      height={(w) => Math.min(320, Math.max(240, w * 0.62))}
      margin={{ top: 14, right: 112, bottom: 52, left: 64 }}
      minWidth={300}
      table={table}
      keys={
        <span className="mb-keys">
          {series.map((s) => (
            <span key={s.key} className="mb-key">
              <svg width={30} height={14} aria-hidden="true" focusable="false">
                <line x1={0} x2={30} y1={7} y2={7} stroke="var(--ink)" strokeWidth={2} strokeDasharray={s.dash} />
                <MarkerPath shape={s.marker} x={15} y={7} size={9} color="var(--ink)" />
              </svg>
              {s.label}
            </span>
          ))}
          {reference && (
            <span className="mb-key">
              <svg width={30} height={14} aria-hidden="true" focusable="false">
                <line className="counterparty__refkey" x1={0} x2={30} y1={7} y2={7} />
              </svg>
              {reference.label}
            </span>
          )}
        </span>
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleLinear()
          .domain([xs[0] ?? 0, xs[xs.length - 1] ?? 1])
          .range([0, innerWidth]);
        const y = scaleLinear().domain([0, yMax]).range([innerHeight, 0]).nice();
        return (
          <>
            <AxisLeft scale={y} ticks={y.ticks(5)} format={yFormat} label={yLabel} innerWidth={innerWidth} innerHeight={innerHeight} grid />
            {reference && (
              <g className="counterparty__ref">
                <line x1={0} x2={innerWidth} y1={y(reference.y)} y2={y(reference.y)} />
              </g>
            )}
            {series.map((s) => {
              const pts = s.points.filter((p) => p.figure.status === "computed" && p.figure.value !== null);
              const d = line<SettingPoint>()
                .x((p) => x(p.x))
                .y((p) => y(p.figure.value as number))(pts);
              const last = pts[pts.length - 1];
              return (
                <g key={s.key} className="counterparty__sseries">
                  {d && <path className="counterparty__sline" d={d} strokeDasharray={s.dash} />}
                  {pts.map((p) => {
                    const f = p.figure;
                    const cx = x(p.x);
                    const cy = y(f.value as number);
                    return (
                      <g key={p.x} {...sourceAttrs(f)} role="img" aria-label={`${s.label}, ${p.xLabel}: ${figureText(f, { interval: true, intervalLabel })}`}>
                        {f.lower !== undefined && f.upper !== undefined && Math.abs(y(f.lower) - y(f.upper)) > 1 && (
                          <>
                            <line className="counterparty__whisker" x1={cx} x2={cx} y1={y(f.lower)} y2={y(f.upper)} />
                            <line className="counterparty__whisker" x1={cx - 4} x2={cx + 4} y1={y(f.lower)} y2={y(f.lower)} />
                            <line className="counterparty__whisker" x1={cx - 4} x2={cx + 4} y1={y(f.upper)} y2={y(f.upper)} />
                          </>
                        )}
                        <MarkerPath shape={s.marker} x={cx} y={cy} size={9} color="var(--ink)" />
                      </g>
                    );
                  })}
                  {last && (
                    <text className="counterparty__end" x={innerWidth + 10} y={y(last.figure.value as number)} dy="0.32em">
                      {s.label}
                    </text>
                  )}
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={xs}
              format={(v) => xLabels.get(v) ?? formatValue(v, "ratio", { digits: 1 })}
              label="Dependence setting"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}
