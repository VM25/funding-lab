/*
  How the waterfall and buffer maps differ: outcome counts across the same 192 funding points,
  as one stacked bar per policy, then the least severe shock statistics.
*/
import { scaleLinear } from "d3-scale";
import { AxisBottom, ChartFrame, PolicyMarker } from "../../charts";
import type { Figure } from "../../data/core";
import type { FrontierSummary, ReverseData } from "../../data/reverse";
import { DataTable, POLICIES, formatCount, sourceAttrs, type PolicyKey } from "../../ui";
import { POLICY_KEY, type CellKind } from "./model";
import { KIND_LABEL, MarkKeys, OutOf, type Ramp } from "./parts";

type Seg = { kind: CellKind; figure: Figure };

function segments(s: FrontierSummary): Seg[] {
  return [
    { kind: "flat", figure: s.flatPathFailure },
    { kind: "severity", figure: s.converged },
    { kind: "unconverged", figure: s.unconverged },
    { kind: "negligible", figure: s.negligibleOnly },
    { kind: "none-found", figure: s.noFailureFound },
  ];
}

export function PolicyCompare({ data, ramp }: { data: ReverseData; ramp: Ramp }) {
  const bars = data.frontier.policies
    .map((p) => ({ key: p.key, label: p.label, slug: POLICIES.find((x) => POLICY_KEY[x.value] === p.key)?.value as PolicyKey | undefined, s: data.frontier.summary[p.key] }))
    .filter((b) => b.s);
  const total = Math.max(1, ...bars.map((b) => b.s.points.value ?? 0));
  const mid = ramp.colour((ramp.lo + ramp.hi) / 2);

  const fill = (k: CellKind) =>
    k === "flat" ? "url(#mb-fail-flat)" : k === "severity" ? mid : k === "unconverged" ? "url(#mb-hatch-none)" : k === "negligible" ? "url(#reverse-speck)" : "var(--ground-lift)";

  const countRows = bars.map((b) => {
    const row: Record<string, unknown> = { key: b.key, policy: b.label };
    for (const seg of segments(b.s)) row[seg.kind] = seg.figure;
    return row;
  });

  return (
    <div className="mb-stack reverse-compare" style={{ ["--stack-gap" as string]: "var(--space-7)" }}>
      <ChartFrame
        title="Outcome at each funding point, by policy"
        reading="Both policies fail with no market shock at the same funding points; beyond those, a market shock breaks the fund only under the waterfall policy within the searched range."
        height={bars.length * 64 + 70}
        margin={{ top: 12, right: 16, bottom: 56, left: 104 }}
        minWidth={480}
        keys={
          <MarkKeys
            kinds={["flat", "unconverged", "negligible", "none-found"]}
            extra={
              <li className="reverse-keys__item">
                <span className="reverse-mark" style={{ width: 14, height: 14, background: mid }} aria-hidden="true" />
                <span>{KIND_LABEL.severity}, search settled</span>
              </li>
            }
          />
        }
        table={
          <DataTable
            caption="Outcome at each funding point, by policy, count of funding points"
            hideCaption
            rowKey="key"
            columns={[
              { key: "policy", header: "Policy" },
              ...segments(bars[0].s).map((seg) => ({
                key: seg.kind,
                header: KIND_LABEL[seg.kind],
                align: "right" as const,
                render: (row: Record<string, unknown>) => <OutOf figure={row[seg.kind] as Figure} />,
              })),
            ]}
            rows={countRows}
          />
        }
      >
        {({ innerWidth }) => {
          const x = scaleLinear().domain([0, total]).range([0, innerWidth]);
          const band = 64;
          return (
            <>
              <defs>
                <pattern id="reverse-speck" width="8" height="8" patternUnits="userSpaceOnUse">
                  <rect width="8" height="8" fill="var(--ground-lift)" />
                  <rect x="2.5" y="2.5" width="3" height="3" fill="var(--state-fail)" />
                </pattern>
              </defs>
              {bars.map((b, i) => {
                let acc = 0;
                const y = i * band + 8;
                return (
                  <g key={b.key}>
                    {b.slug && <PolicyMarker policy={b.slug} x={-94} y={y + 18} size={10} />}
                    <text className="reverse-compare__bar" x={-84} y={y + 18} dy="0.32em">
                      {b.label}
                    </text>
                    {segments(b.s).map((seg) => {
                      const v = seg.figure.value ?? 0;
                      const x0 = x(acc);
                      acc += v;
                      const w = x(acc) - x0;
                      if (v <= 0) return null;
                      const light = false;
                      return (
                        <g key={seg.kind} {...sourceAttrs(seg.figure)}>
                          <rect
                            x={x0}
                            y={y}
                            width={Math.max(0, w - 1)}
                            height={36}
                            fill={fill(seg.kind)}
                            className={`reverse-compare__seg reverse-compare__seg--${seg.kind}`}
                          >
                            <title>{`${b.label}: ${KIND_LABEL[seg.kind]}, ${formatCount(v)}`}</title>
                          </rect>
                          {w >= 26 && (
                            <text
                              className={`reverse-compare__val${light ? " is-light" : ""}${seg.kind === "flat" || seg.kind === "negligible" || seg.kind === "unconverged" ? " is-boxed" : ""}`}
                              x={x0 + 6}
                              y={y + 18}
                              dy="0.32em"
                            >
                              {formatCount(v)}
                            </text>
                          )}
                        </g>
                      );
                    })}
                  </g>
                );
              })}
              <AxisBottom
                scale={x}
                ticks={x.ticks(6).filter((t) => Number.isInteger(t))}
                format={(v) => formatCount(v)}
                label="Funding points, count"
                innerWidth={innerWidth}
                innerHeight={bars.length * band}
              />
            </>
          );
        }}
      </ChartFrame>

      <DataTable
        caption="Least severe failing shock found across funding points, severity"
        rowKey="key"
        columns={[
          { key: "policy", header: "Policy" },
          { key: "converged", header: "Points with a settled least severe shock", align: "right", render: (r) => <OutOf figure={r.converged as Figure} /> },
          { key: "median", header: "Median", align: "right" },
          { key: "smallest", header: "Smallest", align: "right" },
          { key: "largest", header: "Largest", align: "right" },
        ]}
        rows={bars.map((b) => ({ key: b.key, policy: b.label, converged: b.s.converged, median: b.s.median, smallest: b.s.smallest, largest: b.s.largest }))}
        note={bars
          .filter((b) => b.s.median.note)
          .map((b) => `${b.label}: ${b.s.median.note}.`)
          .join(" ")}
      />
    </div>
  );
}
