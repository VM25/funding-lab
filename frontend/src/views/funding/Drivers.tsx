/*
  Failure drivers: which obligation binds under each policy (fund, funding and market from the
  shared selection), and how single contract terms move failure incidence.
*/
import { useState } from "react";
import { scaleSqrt } from "d3-scale";
import type { Figure } from "../../data/core";
import type { CollateralData } from "../../data/collateral";
import type { ContractTermContrast, FundingData } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import { SelectionBar, useSelection } from "../../app/selection";
import { AxisBottom, ChartFrame, MarkerPath, PolicyKey, POLICY_STYLE } from "../../charts";
import {
  DataTable,
  Notice,
  Num,
  POLICIES,
  Segmented,
  Select,
  Unavailable,
  formatOutOf,
  formatShare,
  fundLabel,
  fundingLabel,
  marketLabel,
  sourceAttrs,
  type PolicyKey as PolicySlug,
} from "../../ui";
import { PpNum, ppText } from "./PpNum";
import { findResilience, fundOf, fundingOf, marketOf, policyOf, policyResult, resilienceAvailable, termCases } from "./model";

/* ---------- Which obligation binds ---------- */

export function BindingObligations({ data, inst }: { data: FundingData; inst: InstitutionData }) {
  const { selection } = useSelection();
  const available = resilienceAvailable(inst);
  const row = findResilience(inst, selection);

  const body = (() => {
    if (!row || !row.computed) {
      return <Unavailable>{row?.reason?.note ?? "This combination of fund, funding and market conditions was not modelled. Nothing is estimated or filled in."}</Unavailable>;
    }
    const rows = POLICIES.map((p) => {
      const result = policyResult(row.policies, p.value);
      const binding = data.binding_obligations.find(
        (b) =>
          fundOf(b.configuration) === selection.fund &&
          fundingOf(b.funding) === selection.funding &&
          marketOf(b.market) === selection.market &&
          policyOf(b.policy) === p.value,
      );
      return { key: p.value, policy: p.value, incidence: result?.incidence, binding };
    });
    return (
      <DataTable
        caption="Obligation missed first, by policy"
        hideCaption
        rowKey="key"
        columns={[
          { key: "policy", header: "Policy", render: (r) => <PolicyKey policy={r.policy as PolicySlug} /> },
          {
            key: "incidence",
            header: "Trials ending in a missed payment",
            align: "right",
            render: (r) => (r.incidence ? <Num figure={r.incidence} count interval /> : "Not computed"),
          },
          {
            key: "obligation",
            header: "Obligation missed first, most often",
            render: (r) =>
              r.binding ? (
                <span className="funding__binding">
                  <strong>{r.binding.leading.obligation.label}</strong>
                  <span>
                    {r.binding.leading.counterparty.label}, due by {r.binding.leading.deadline.time}
                  </span>
                </span>
              ) : r.incidence && r.incidence.status === "no_failure_observed" ? (
                <Num figure={r.incidence} />
              ) : (
                <span className="funding__muted">Not computed</span>
              ),
          },
          {
            key: "share",
            header: "Share of the failing trials",
            align: "right",
            render: (r) => (r.binding ? <Num figure={r.binding.share} count interval /> : ""),
          },
        ]}
        rows={rows}
        note="Trials of the synthetic fund over the horizon, with fat-tailed market moves. Shares count failing trials only, so few failures give wide intervals."
      />
    );
  })();

  return (
    <section className="funding__drivers" aria-labelledby="funding-binding-h">
      <h2 id="funding-binding-h" className="mb-h2">
        Which obligation is missed first?
      </h2>
      <p className="mb-lede">Across simulated outcomes over the horizon: how often each policy misses a payment, and which obligation is missed first.</p>
      <SelectionBar availability={available} dims={["fund", "funding", "market"]} label="Selection for the obligation missed first" />
      {body}
      <Notice tone="fail" title="Liquidity, not insolvency">
        {data.failure_definition}
      </Notice>
    </section>
  );
}

/* ---------- How contract terms move failure ---------- */

const POLICY_CHOICES: PolicySlug[] = ["waterfall", "buffer"];

function Sampling({ c }: { c: ContractTermContrast }) {
  return (
    <>
      {c.every_trial ? "Every trial, " : "Targeted sample, "}
      <Num figure={c.pairs} /> pairs
    </>
  );
}

/**
  An incidence exported as computed with value 0 is a zero-failure result: worded "No failure
  observed" with the trial count. The export carries no one-sided bound for these rows, so none is shown.
*/
function Incidence({ figure }: { figure: Figure }) {
  if (figure.status !== "computed" || figure.value !== 0 || figure.trials === undefined) return <Num figure={figure} />;
  return (
    <span className="mb-n mb-n--body mb-n--nfo" {...sourceAttrs(figure)}>
      <span className="mb-n__word">No failure observed</span>
      <span className="mb-n__aside">
        <span>{formatOutOf(0, figure.trials)}</span>
      </span>
    </span>
  );
}

function TermChart({ title, reading, rows, policy }: { title: string; reading: string; rows: ContractTermContrast[]; policy: PolicySlug }) {
  const ROW = 58;
  const color = POLICY_STYLE[policy].color;
  return (
    <ChartFrame
      title={title}
      reading={reading}
      height={rows.length * ROW + 64}
      margin={{ top: 8, right: 16, bottom: 52, left: 12 }}
      minWidth={560}
      keys={
        <span className="mb-keys">
          <span className="mb-key">
            <svg width={14} height={14} aria-hidden="true" focusable="false">
              <MarkerPath shape="ring" x={7} y={7} size={11} color="var(--ink)" />
            </svg>
            Reference terms
          </span>
          <span className="mb-key">
            <svg width={14} height={14} aria-hidden="true" focusable="false">
              <MarkerPath shape={POLICY_STYLE[policy].marker} x={7} y={7} size={10} color={color} />
            </svg>
            With the term changed
          </span>
          <span className="mb-key">
            <span className="funding__swatch-up" aria-hidden="true" />
            More failure
          </span>
          <span className="mb-key">
            <span className="funding__swatch-down" aria-hidden="true" />
            Less failure
          </span>
          <span className="mb-key">
            <span className="funding__swatch-sample" aria-hidden="true" />
            Targeted sample
          </span>
        </span>
      }
      table={
        <DataTable
          caption={title}
          hideCaption
          rowKey="key"
          columns={[
            { key: "label", header: "Term changed" },
            { key: "reference_incidence", header: "Reference terms", align: "right", render: (r) => <Incidence figure={r.reference_incidence} /> },
            { key: "variant_incidence", header: "With the change", align: "right", render: (r) => <Incidence figure={r.variant_incidence} /> },
            {
              key: "variant_economic_incidence",
              header: "With the change, excluding negligible failures",
              align: "right",
              render: (r) => (r.variant_economic_incidence ? <Num figure={r.variant_economic_incidence} /> : "Same"),
            },
            { key: "change", header: "Change, percentage points", align: "right", render: (r) => <PpNum figure={r.change} interval /> },
            { key: "pairs", header: "Trials compared", render: (r) => <Sampling c={r} /> },
          ]}
          rows={rows.map((r) => ({ ...r }))}
        />
      }
    >
      {({ innerWidth, innerHeight }) => {
        const x = scaleSqrt().domain([0, 1]).range([0, innerWidth]);
        const ticks = [0, 0.01, 0.05, 0.2, 0.5, 1];
        return (
          <>
            {ticks.map((t) => (
              <line key={t} className="mb-ax__grid" x1={x(t)} x2={x(t)} y1={0} y2={innerHeight} />
            ))}
            {rows.map((r, i) => {
              const top = i * ROW;
              const cy = top + 38;
              const ref = r.reference_incidence.value ?? 0;
              const v = r.variant_incidence.value ?? 0;
              const ch = r.change.value ?? 0;
              const dir = ch > 0 ? "up" : ch < 0 ? "down" : "flat";
              const lo = r.change.lower;
              const hi = r.change.upper;
              const x1 = x(ref);
              const x2 = x(v);
              const head = dir === "flat" ? 0 : dir === "up" ? -1 : 1;
              return (
                <g key={r.key} className={`funding__trow is-${dir}${r.every_trial ? "" : " is-sample"}`} {...sourceAttrs(r.change)}>
                  <text className="funding__trow-label" x={0} y={top + 16}>
                    {r.label}
                  </text>
                  <text className="funding__trow-value" x={innerWidth} y={top + 16} textAnchor="end" {...sourceAttrs(r.change)}>
                    {ppText(r.change, false)}
                  </text>
                  <line className="funding__trow-track" x1={0} x2={innerWidth} y1={cy} y2={cy} />
                  {lo !== undefined && hi !== undefined && (
                    <line
                      className="funding__trow-int"
                      x1={x(Math.min(1, Math.max(0, ref + lo)))}
                      x2={x(Math.min(1, Math.max(0, ref + hi)))}
                      y1={cy}
                      y2={cy}
                    />
                  )}
                  {dir !== "flat" && Math.abs(x2 - x1) > 22 && (
                    <>
                      <line className="funding__trow-arrow" x1={x1} x2={x2 + head * 14} y1={cy} y2={cy} />
                      <path className="funding__trow-head" d={`M${x2 + head * 6} ${cy} l${head * 9} -5 v10 Z`} />
                    </>
                  )}
                  <MarkerPath shape="ring" x={x1} y={cy} size={12} color="var(--ink)" />
                  <g {...sourceAttrs(r.variant_incidence)}>
                    <MarkerPath shape={POLICY_STYLE[policy].marker} x={x2} y={cy} size={10} color={color} />
                  </g>
                </g>
              );
            })}
            <AxisBottom
              scale={x}
              ticks={ticks}
              format={(t) => formatShare(t, t === 0 ? 0 : undefined)}
              label="Trials ending in a missed payment, % (square-root scale)"
              innerWidth={innerWidth}
              innerHeight={innerHeight}
            />
          </>
        );
      }}
    </ChartFrame>
  );
}

function OutOf({ figure }: { figure: Figure }) {
  if (figure.value === null || figure.trials === undefined) return <Num figure={figure} />;
  return (
    <span className="mb-n mb-n--body" {...sourceAttrs(figure)}>
      <span className="mb-n__value">{formatOutOf(figure.value, figure.trials)}</span>
    </span>
  );
}

export function ContractTermsEffect({ data, collateral }: { data: FundingData; collateral?: CollateralData }) {
  const { selection } = useSelection();
  const cases = termCases(data, { fund: fundLabel, funding: fundingLabel, market: marketLabel });
  const match = cases.find((c) => c.fund === selection.fund && c.funding === selection.funding && c.market === selection.market);
  const fallback = cases.find((c) => c.fund === "reference" && c.funding === "severe") ?? cases[0];
  const [caseKey, setCaseKey] = useState((match ?? fallback).key);
  const [policy, setPolicy] = useState<PolicySlug>(POLICY_CHOICES.includes(selection.policy) ? selection.policy : "waterfall");
  const current = cases.find((c) => c.key === caseKey) ?? fallback;

  const inCase = data.contract_terms.filter(
    (c) => fundOf(c.configuration) === current.fund && fundingOf(c.funding) === current.funding && marketOf(c.market) === current.market,
  );
  const policies = new Set(inCase.map((c) => policyOf(c.policy)));
  const shownPolicy = policies.has(policy) ? policy : (POLICY_CHOICES.find((p) => policies.has(p)) ?? "waterfall");
  const rows = inCase.filter((c) => policyOf(c.policy) === shownPolicy);
  const sampled = rows.some((r) => !r.every_trial);

  const flatTerms = [...new Set(data.flat_by_variant.map((f) => f.key))];
  const reference = collateral?.flat_outcomes.filter((f) => fundOf(f.configuration) === "reference");
  const flatRows = [
    ...(reference
      ? [
          {
            key: "reference",
            label: "Reference terms",
            waterfall: reference.find((f) => policyOf(f.policy) === "waterfall")?.failing,
            buffer: reference.find((f) => policyOf(f.policy) === "buffer")?.failing,
          },
        ]
      : []),
    ...flatTerms.map((k) => {
      const items = data.flat_by_variant.filter((f) => f.key === k);
      return {
        key: k,
        label: items[0].label,
        waterfall: items.find((f) => policyOf(f.policy) === "waterfall")?.failing,
        buffer: items.find((f) => policyOf(f.policy) === "buffer")?.failing,
      };
    }),
  ];

  return (
    <section className="mb-section funding__section" aria-labelledby="funding-terms-effect-h">
      <h2 id="funding-terms-effect-h" className="mb-h2">
        How one contract term moves failure
      </h2>
      <p className="mb-lede">
        Each term is changed alone and compared with the reference terms on the same trials. Available for selected cases under the waterfall and buffer policies.
      </p>
      <div className="funding__term-controls">
        <Select
          label="Case"
          value={current.key}
          options={cases.map((c) => ({ value: c.key, label: c.label }))}
          onChange={setCaseKey}
        />
        <Segmented
          legend="Policy"
          name="funding-term-policy"
          value={shownPolicy}
          options={POLICY_CHOICES.map((p) => ({
            value: p,
            label: POLICIES.find((o) => o.value === p)?.label ?? p,
            disabled: !policies.has(p),
            note: policies.has(p) ? undefined : "Not computed",
          }))}
          onChange={(v) => setPolicy(v as PolicySlug)}
        />
      </div>
      {rows.length === 0 ? (
        <Unavailable>No contract-term changes are available for this case and policy.</Unavailable>
      ) : (
        <TermChart
          title="Failure with each term changed"
          reading={`${current.label}, ${POLICIES.find((o) => o.value === shownPolicy)?.label ?? shownPolicy} policy. Each row moves from the reference terms (ring) to the changed term; the line around the changed term spans the 95% interval of the change.`}
          rows={rows}
          policy={shownPolicy}
        />
      )}
      <div className="funding__notes">
        <Notice title="Read each change alone">
          Intervals hold for each change separately, not jointly across terms.
          {rows.some((r) => r.key === "repo_tenor:all_overnight") &&
            " Near-certain failure under all-overnight repo follows from the path with no market move failing, not from rare moves."}
        </Notice>
        {sampled && (
          <Notice title="Targeted samples">
            Rows marked as a targeted sample compare fewer paired trials, weighted to the trials that matter; the change is estimated, not counted.
          </Notice>
        )}
      </div>

      <div className="funding__flat">
        <h3 className="mb-h3">Funding combinations that fail with no market move</h3>
        <p className="mb-small">
          Reference fund on a flat market, over the grid of funding terms. Exact counts, not estimates. The larger standby limit covers fewer combinations; each count states the total.
        </p>
        <DataTable
          caption="Funding combinations failing on a flat market, by contract term"
          hideCaption
          rowKey="key"
          columns={[
            { key: "label", header: "Contract terms" },
            { key: "waterfall", header: "Waterfall", align: "right", render: (r) => (r.waterfall ? <OutOf figure={r.waterfall} /> : "Not computed") },
            { key: "buffer", header: "Buffer", align: "right", render: (r) => (r.buffer ? <OutOf figure={r.buffer} /> : "Not computed") },
          ]}
          rows={flatRows}
        />
      </div>
    </section>
  );
}
