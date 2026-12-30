/*
  Collateral view. The question: what can the fund still pledge? The answer is drawn first, as
  the fund's holdings split into free, haircut and pledged, under the chosen lender behaviour.
  Below, each section does one job in its own layout family:
    a dollar of each asset, lent against         aside: limits beside a ruler matrix
    already pledged, against what is required    split: repo lender beside the two dealers,
                                                 three across at desktop width
    five ways to meet a cash call                ledger rows read down, a radio group
    how often each policy misses a payment       wide: trial fields, then figure and intervals
    two policies on the same trials              stack: a measure switch over change bars
    cash left on day 30                          trail: chart wide left, readings right
    optimising, on a targeted sample             ledger: figure, table and paired cash
    failures with prices held flat               grouped small multiples of funding points
  Every number is a published figure carrying its source attributes.
*/
import { useMemo, useState } from "react";
import {
  SelectionBar,
  useSelection,
  type Availability,
} from "../../app/selection";
import {
  ChangeBars,
  Dumbbell,
  IntervalCompare,
  Inventory,
  TrialFieldGroup,
  ChartNum,
  rangeText,
  type ChangeRow,
  type DumbbellRow,
} from "../../charts";
import type { CollateralData } from "../../data/collateral";
import { useDataset, type Figure } from "../../data/core";
import type { FundingData } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import type { MetaData } from "../../data/meta";
import {
  Comparison,
  DataTable,
  DatasetGate,
  Disclosure,
  Empty,
  Loading,
  Metric,
  Note,
  Num,
  Opening,
  Section,
  Switch,
  Unavailable,
  fundLabel,
  fundingLabel,
  formatRange,
  FUNDS,
  policyLabel,
  sourceAttrs,
  type PolicyKey,
} from "../../ui";
import { Coverage, type CoverageGroup } from "./Coverage";
import { HaircutMatrix, buildAssets } from "./HaircutMatrix";
import { PointFields, type PointRow } from "./PointFields";
import { Recipes } from "./Recipes";
import {
  byPolicy,
  collateralConfig,
  hasCell,
  inCell,
  institutionConfig,
  makeLookup,
  policyRows,
  reasonText,
  resilienceRow,
  type CollateralConfig,
  type Lookup,
} from "./data";
import "./collateral.css";

/* Column headers of the optimising table. Each cell repeats its header in a key that shows only
   under 640px, where the rows stack (collateral.css) instead of scrolling sideways. */
const OPT_HEAD = {
  base: "Rule policy, share missing a payment",
  change: "Change, optimising less rule policy",
  cost: "Change in mean cost, USD millions",
};

/* The 95% interval of an optimising cell, on a line of its own under the value. The range never
   splits, so a narrow column breaks only after "95% interval". */
function OptInterval({ figure, cost = false }: { figure: Figure; cost?: boolean }) {
  const { lower, upper } = figure;
  if (figure.status !== "computed" || figure.value === null || lower === undefined || upper === undefined) return null;
  const range = cost ? formatRange(lower, upper, figure.unit, { bare: true, digits: 3 }) : rangeText(figure);
  return (
    <span className="collateral-opt__ci" {...sourceAttrs(figure, "interval")}>
      95% interval <span className="collateral-opt__range">{range}</span>
    </span>
  );
}

type Loaded<T> = {
  data: T | undefined;
  error: string | undefined;
  loading: boolean;
};

function both<A, B>(a: Loaded<A>, b: Loaded<B>): Loaded<[A, B]> {
  return {
    loading: a.loading || b.loading,
    error: a.error ?? b.error,
    data:
      a.data !== undefined && b.data !== undefined
        ? [a.data, b.data]
        : undefined,
  };
}

export default function CollateralView() {
  const collateral = useDataset<CollateralData>("collateral");
  const institution = useDataset<InstitutionData>("institution");
  const funding = useDataset<FundingData>("funding");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="collateral">
      <DatasetGate state={both(collateral, institution)} shape="opening">
        {([c, i]) => (
          <CollateralBody c={c} inst={i} funding={funding} meta={meta.data} />
        )}
      </DatasetGate>
    </div>
  );
}

type BodyProps = {
  c: CollateralData;
  inst: InstitutionData;
  funding: Loaded<FundingData>;
  meta?: MetaData;
};

function CollateralBody({ c, inst, funding, meta }: BodyProps) {
  const { selection, setSelection } = useSelection();
  const lk = useMemo(() => makeLookup(c), [c]);
  const cfg = collateralConfig(c, selection.fund);
  const profile = institutionConfig(c, inst, selection.fund);
  const [asset, setAsset] = useState<string | undefined>(undefined);

  const regimes = useMemo(
    () =>
      (funding.data?.regimes ?? []).map((r) => {
        const slug = lk.funding.fromKey(r);
        return { slug, regime: r, name: slug ? fundingLabel(slug) : r.label };
      }),
    [funding.data, lk],
  );
  const regime = regimes.find((r) => r.slug === selection.funding)?.regime;
  const lenderWords = `${fundingLabel(selection.funding).toLowerCase()} lending`;

  const inventoryRows = useMemo(() => {
    if (!cfg || !profile) return [];
    return profile.inventory.flatMap((inv) => {
      const cap = cfg.capacity.find((x) => x.asset.key === inv.asset.key);
      const elig = c.eligibility.find((e) => e.asset.key === inv.asset.key);
      if (!cap || !elig) return [];
      const sameSource = (f: Figure) =>
        f.source.file === cap.free.source.file &&
        f.source.field === cap.free.source.field;
      const repoEntry = cap.repo_lending_value.find(
        (r) => lk.funding.fromKey(r) === selection.funding,
      );
      const byRepo = elig.repo && !!repoEntry?.value;
      return [
        {
          key: inv.asset.key,
          label: inv.asset.label,
          holding: inv.holding,
          free: cap.free,
          pledged: inv.locations
            .filter((l) => !sameSource(l.value))
            .map((l) => ({ key: l.key, label: l.label, value: l.value })),
          lending: byRepo ? repoEntry!.value : cap.standby_lending_value,
          lendingLabel: byRepo
            ? `Repo lends against, ${lenderWords}`
            : "Standby facility lends against",
          haircut: byRepo ? regime?.repo_haircut : elig.standby_haircut,
          note: byRepo ? undefined : "standby facility only",
        },
      ];
    });
  }, [c, cfg, profile, lk, selection.funding, regime, lenderWords]);

  if (!cfg || !profile) {
    return (
      <Opening
        title="What can still be pledged?"
        lede="No published inventory for this fund."
        answer={
          <Unavailable height={320}>
            No published inventory for this fund.
          </Unavailable>
        }
      />
    );
  }

  const enc = cfg.encumbrance;
  const otherFunds = FUNDS.map((f, i) => ({
    f,
    cfg: c.configurations[i],
  })).filter((x) => x.cfg);

  return (
    <>
      <Opening
        className="collateral-opening"
        title="What can still be pledged?"
        lede="Holdings of the synthetic fund at the opening close: free, already pledged, and what lenders still advance after haircuts."
        conditions={
          <SelectionBar dims={["fund", "funding"]} label="Holdings shown for" />
        }
        answer={
          <Inventory
            level={2}
            title="Holdings by asset, USD millions"
            reading="Free holdings split into what a lender advances and the haircut kept back; hatched holdings are already pledged."
            rows={inventoryRows}
            remaining={[
              {
                key: "line",
                label: "Uncommitted line above the opening repo",
                figure: cfg.uncommitted_line,
              },
              {
                key: "standby",
                label: "Standby facility limit",
                figure: cfg.standby_limit,
              },
            ]}
            selectedKey={asset}
            onSelect={(k) => setAsset((cur) => (cur === k ? undefined : k))}
            note={
              regime
                ? `${fundingLabel(selection.funding)} lending. ${regime.description}`
                : undefined
            }
          />
        }
        aside={
          <Metric
            label="Treasury notes pledged nowhere"
            figure={enc.unencumbered_treasuries}
            tone="liquid"
            gloss="Market value at the opening close, before any haircut"
            compare={
              <Comparison
                title="Same measure, other funds"
                items={otherFunds.map(({ f, cfg: oc }) => ({
                  id: f.value,
                  label: f.short,
                  figure: oc.encumbrance.unencumbered_treasuries,
                  current: f.value === selection.fund,
                }))}
              />
            }
          />
        }
      />

      <DollarSection
        c={c}
        cfg={cfg}
        lk={lk}
        regimes={regimes}
        funding={funding}
        asset={asset}
      />
      <PledgedSection cfg={cfg} profile={profile} />

      <Section
        id="collateral-policies"
        className="collateral-ledger"
        title="Five ways to meet a cash call"
        reading="Each policy reads across: what happens when cash runs short, then what happens to collateral. Choosing one follows that policy's line through every chart below."
      >
        <Recipes
          policies={c.policies}
          lk={lk}
          value={selection.policy}
          onChange={(p) => setSelection({ policy: p })}
        />
        <Note lead="Every policy" className="collateral-ledger__rules">
          {c.common_rules}
        </Note>
      </Section>

      <Results c={c} inst={inst} lk={lk} meta={meta} />
      <FlatSection c={c} lk={lk} />
    </>
  );
}

/* ---------- A dollar of each asset, lent against ---------- */

type RegimeEntry = {
  slug: ReturnType<Lookup["funding"]["fromKey"]>;
  regime: FundingData["regimes"][number];
  name: string;
};

function DollarSection({
  c,
  cfg,
  lk,
  regimes,
  funding,
  asset,
}: {
  c: CollateralData;
  cfg: CollateralConfig;
  lk: Lookup;
  regimes: RegimeEntry[];
  funding: Loaded<FundingData>;
  asset?: string;
}) {
  const { selection } = useSelection();
  const assets = buildAssets(c.eligibility, regimes, selection.funding);

  const regimeCols = c.funding_regimes.map((r) => {
    const slug = lk.funding.fromKey(r);
    return { key: r.key, label: slug ? fundingLabel(slug) : r.label };
  });
  const lendRows = cfg.capacity.map((cap) => {
    const row: Record<string, unknown> = {
      key: cap.asset.key,
      asset: cap.asset.label,
      free: cap.free,
      standby: cap.standby_lending_value,
    };
    for (const rc of regimeCols)
      row[`repo-${rc.key}`] =
        cap.repo_lending_value.find((r) => r.key === rc.key)?.value ??
        "Not accepted";
    return row;
  });

  return (
    <Section
      id="collateral-dollar"
      layout="aside"
      title="What a dollar of each asset secures"
      reading="Each ruler is one US dollar of market value. Filled is what the lender advances or the dealer counts; open is the haircut kept back."
      side={
        <Note lead="Limits still apply">
          The standby facility lends at most <Num figure={cfg.standby_limit} />,
          with equities securing at most <Num figure={cfg.equity_max_share} />{" "}
          of a draw. Uncommitted borrowing is capped at{" "}
          <Num figure={cfg.uncommitted_line} /> above the opening repo.
        </Note>
      }
    >
      {funding.data ? (
        <HaircutMatrix
          assets={assets}
          selectedAsset={asset}
          caption="Haircut or valuation by asset and agreement"
        />
      ) : funding.loading ? (
        <Loading shape="table" />
      ) : (
        <Unavailable height={240}>
          Repo haircuts could not be loaded. Reload the page to try again.
        </Unavailable>
      )}
      <Disclosure summary="Lending value in USD millions">
        <DataTable
          caption="Lending value of free holdings by lender behaviour"
          hideCaption
          rowKey="key"
          columns={[
            { key: "asset", header: "Asset" },
            { key: "free", header: "Free, market value", num: { bare: true } },
            ...regimeCols.map((rc) => ({
              key: `repo-${rc.key}`,
              header: `Repo, ${rc.label.toLowerCase()} lending`,
              align: "right" as const,
              num: { bare: true },
            })),
            { key: "standby", header: "Standby facility", num: { bare: true } },
          ]}
          rows={lendRows}
          note="USD millions at the opening close, before facility limits. Tighter lending raises the repo haircut, so the same free holding secures less."
        />
      </Disclosure>
    </Section>
  );
}

/* ---------- Already pledged, against what is required ---------- */

function PledgedSection({
  cfg,
  profile,
}: {
  cfg: CollateralConfig;
  profile: InstitutionData["configurations"][number];
}) {
  const enc = cfg.encumbrance;
  const repo: CoverageGroup = {
    key: "repo",
    name: "Repo lender",
    pledged: [{ key: "pool", label: "Pool", figure: enc.repo_pool }],
    counted: enc.repo_coverage_provided,
    countedLabel: "Counted after the haircut",
    required: enc.repo_coverage_required,
    requiredLabel: "Required: principal plus accrued interest",
  };
  const dealers: CoverageGroup[] = enc.independent_amounts.map((d) => ({
    key: d.dealer.key,
    name: `${d.dealer.label}, independent amount`,
    pledged: [
      { key: "sec", label: "Securities", figure: d.posted_securities },
      { key: "cash", label: "Cash", figure: d.posted_cash },
    ],
    counted: d.valued,
    countedLabel: "Counted after the dealer valuation",
    required: d.required,
    requiredLabel: "Required",
  }));

  const locations = profile.inventory[0]?.locations ?? [];
  const rows = profile.inventory.map((inv) => {
    const row: Record<string, unknown> = {
      key: inv.asset.key,
      asset: inv.asset.label,
      holding: inv.holding,
    };
    for (const l of inv.locations) row[`loc-${l.key}`] = l.value;
    return row;
  });

  return (
    <Section
      id="collateral-pledged"
      layout="split"
      className="collateral-pledged"
      title="Already pledged, against what is required"
      reading="Collateral posted at the opening close, the value each counterparty counts after a haircut or valuation, and the cover required."
    >
      <Coverage group={repo} />
      {dealers.map((d) => (
        <Coverage key={d.key} group={d} />
      ))}
      <div className="collateral-pledged__more">
        <Disclosure summary="Holdings by location">
          <DataTable
            caption="Market value by location at the opening close"
            hideCaption
            rowKey="key"
            columns={[
              { key: "asset", header: "Asset" },
              { key: "holding", header: "Held", num: { bare: true } },
              ...locations.map((l) => ({
                key: `loc-${l.key}`,
                header: l.label,
                align: "right" as const,
                num: { bare: true },
              })),
            ]}
            rows={rows}
            note="USD millions."
          />
        </Disclosure>
      </div>
    </Section>
  );
}

/* ---------- Policy comparison for the chosen conditions ---------- */

type Measure = "failure" | "net" | "cost";

/* Two spaces each side keep the two direct labels apart when gross and net almost coincide. The
   chart keeps them (white-space: pre in collateral.css); the readout and the exact figures
   collapse them, so no line there starts indented. */
const A_LABEL = "  Gross  ";
const B_LABEL = "  Net of last-day financing  ";

function Results({
  c,
  inst,
  lk,
  meta,
}: {
  c: CollateralData;
  inst: InstitutionData;
  lk: Lookup;
  meta?: MetaData;
}) {
  const { selection, setSelection } = useSelection();
  const availability: Availability = (s) => hasCell(c, inst, lk, s);
  const profile = institutionConfig(c, inst, selection.fund);
  const row = resilienceRow(lk, profile, selection);
  const rows = policyRows(lk, row);
  const computed = Boolean(row?.computed);
  const reason =
    reasonText(row?.reason?.note) ??
    "These conditions were not modelled. Nothing is estimated or filled in.";
  const label = (choice: { key: string; label: string }) => {
    const slug = lk.policy.fromKey(choice);
    return slug ? policyLabel(slug) : choice.label;
  };
  const choose = (p: string) => setSelection({ policy: p as PolicyKey });

  const ruleRows = rows.filter((p) => p.slug !== "optimising");
  const selected = rows.find((p) => p.slug === selection.policy) ?? ruleRows[0];
  const optimising = rows.find((p) => p.slug === "optimising");

  const terminal = byPolicy(inCell(c.terminal, c, lk, selection), (t) =>
    lk.policy.fromKey(t.policy),
  );
  const diffs = byPolicy(inCell(c.differences, c, lk, selection), (d) =>
    lk.policy.fromKey(d.base_policy),
  );
  const opt = byPolicy(inCell(c.optimising, c, lk, selection), (d) =>
    lk.policy.fromKey(d.base_policy),
  );

  const [measure, setMeasure] = useState<Measure>("failure");
  const changeRows: ChangeRow[] = diffs.map((d) => ({
    key: `${d.base_policy.key}-${d.other_policy.key}`,
    label: `${label(d.other_policy)} against ${label(d.base_policy)}`,
    policy: lk.policy.fromKey(d.other_policy),
    change:
      measure === "failure"
        ? d.failure
        : measure === "net"
          ? d.terminal_free_cash_net
          : d.total_cost,
  }));
  const measureText: Record<
    Measure,
    { axis: string; worse: "positive" | "negative"; reading: string }
  > = {
    failure: {
      axis: "Change in missed payments, percentage points of trials",
      worse: "positive",
      reading:
        "Left of zero, the first policy misses fewer payments than the second on identical trials.",
    },
    net: {
      axis: "Change in mean net free cash on day 30, USD millions",
      worse: "negative",
      reading:
        "Right of zero, the first policy ends the 30 business days with more free cash, net of last-day financing.",
    },
    cost: {
      axis: "Change in mean funding, fee and sale cost, USD millions",
      worse: "positive",
      reading:
        "Right of zero, the first policy pays more to fund, borrow and sell over the 30 business days.",
    },
  };

  const cashRows: DumbbellRow[] = terminal.map((t) => ({
    key: lk.policy.fromKey(t.policy) ?? t.policy.key,
    label: label(t.policy),
    policy: lk.policy.fromKey(t.policy),
    a: t.terminal_free_cash,
    b: t.terminal_free_cash_net,
  }));

  const notComputedBlock = <Unavailable height={220}>{reason}</Unavailable>;

  return (
    <>
      <Section
        id="collateral-incidence"
        layout="wide"
        className="collateral-incidence"
        title="How often each policy misses a payment"
        reading="Share of modelled 30-day outcomes with a missed contractual payment or delivery, under the conditions chosen here."
      >
        <SelectionBar
          dims={["fund", "funding", "market"]}
          availability={availability}
          label="Results shown for"
        />
        {!computed || !selected ? (
          <>
            {notComputedBlock}
            <Note lead="Further results">
              Paired changes, day 30 cash and the optimising comparison follow
              once a computed combination is chosen.
            </Note>
          </>
        ) : (
          <>
            <TrialFieldGroup
              title="One square per modelled 30-day outcome"
              reading="Ember squares missed a payment or delivery; faint ember runs to the upper end of the 95% interval. The optimising policy, estimated from a sample, follows below."
              items={ruleRows.map((p) => ({
                key: p.slug ?? p.policy.key,
                label: label(p.policy),
                policy: p.slug,
                figure: p.incidence,
              }))}
              selectedKey={selection.policy}
              onSelect={choose}
            />
            <div className="collateral-incidence__pair">
              <Metric
                size="lead"
                label={`${label(selected.policy)}: payment missed within the horizon`}
                figure={selected.incidence}
                note={
                  selected.slug === "optimising"
                    ? c.optimising_disclosure
                    : undefined
                }
                compare={
                  <Comparison
                    title="Other policies, same conditions"
                    items={rows
                      .filter((p) => p !== selected)
                      .map((p) => ({
                        id: p.policy.key,
                        label: label(p.policy),
                        figure: p.incidence,
                      }))}
                  />
                }
              />
              <IntervalCompare
                title="Estimates with 95% intervals"
                reading="Each point is a policy's share of outcomes with a missed payment; the bar spans the 95% interval."
                rows={rows.map((p) => ({
                  key: p.slug ?? p.policy.key,
                  label: label(p.policy),
                  policy: p.slug,
                  figure: p.incidence,
                }))}
                scale="sqrt"
                scaleControl
                selectedKey={selection.policy}
                onSelect={choose}
                axisTitle="Share of trials with a missed payment, %"
              />
            </div>
            <div className="collateral-incidence__notes">
              <Note lead="A missed payment, not insolvency">
                {inst.failure_definition}
              </Note>
              <Note lead="Negligible failures">{inst.numerical_scale}</Note>
              <Note lead="Conditional">
                {meta?.statements.synthetic ?? c.conditioning}
              </Note>
            </div>
          </>
        )}
      </Section>

      {computed && (
        <>
          <Section
            id="collateral-paired"
            className="collateral-paired"
            title="Two policies on the same trials"
            reading="Each row runs two policies on identical modelled outcomes. The bar is the change, first policy less second, with the 95% interval."
          >
            {!computed ? (
              notComputedBlock
            ) : changeRows.length === 0 ? (
              <Empty>
                No paired comparison is published for these conditions.
              </Empty>
            ) : (
              <>
                <Switch
                  legend="Measure"
                  value={measure}
                  onChange={(v) => setMeasure(v as Measure)}
                  options={[
                    { value: "failure", label: "Missed payments" },
                    { value: "net", label: "Net cash" },
                    { value: "cost", label: "Cost" },
                  ]}
                />
                <ChangeBars
                  title={
                    measure === "failure"
                      ? "Change in missed payments"
                      : measure === "net"
                        ? "Change in net free cash on day 30"
                        : "Change in cost over the horizon"
                  }
                  reading={measureText[measure].reading}
                  rows={changeRows}
                  worse={measureText[measure].worse}
                  axisTitle={measureText[measure].axis}
                />
                <Note lead="Intervals">
                  Each interval holds for that comparison alone, not jointly
                  across the rows shown together.
                </Note>
              </>
            )}
          </Section>

          <Section
            id="collateral-cash"
            className="collateral-trail"
            title="Cash left on day 30, gross and net"
            reading="For outcomes that reach the last day without a missed payment: mean free cash before and after deducting financing newly taken that day."
          >
            {!computed ? (
              notComputedBlock
            ) : cashRows.length === 0 ? (
              <Empty>
                No day 30 cash figures are published for these conditions.
              </Empty>
            ) : (
              <div className="collateral-trail__grid">
                <Dumbbell
                  title="Mean free cash at the day 30 close"
                  reading="The ring is gross free cash, the filled mark the same cash net of last-day financing."
                  rows={cashRows}
                  aLabel={A_LABEL}
                  bLabel={B_LABEL}
                  worse="lower"
                  axisTitle="Mean free cash at the day 30 close, USD millions"
                  selectedKey={selection.policy}
                  onSelect={choose}
                />
                <div className="collateral-trail__side">
                  <Note lead="Gross flatters last-day borrowing">
                    A policy that borrows on the last day shows more gross cash
                    than the fund holds unaided. The net figure deducts
                    uncommitted borrowing and standby draws newly accepted that
                    day.
                  </Note>
                  <Comparison
                    title="Mean funding, fee and sale cost over the horizon"
                    digits={3}
                    items={terminal.map((t) => ({
                      id: t.policy.key,
                      label: label(t.policy),
                      figure: t.total_cost,
                      current: lk.policy.fromKey(t.policy) === selection.policy,
                    }))}
                  />
                  <Disclosure summary="Day 30 cash, cost and outcomes by policy">
                    <DataTable
                      caption="Day 30 free cash and cost by policy"
                      hideCaption
                      rowKey="key"
                      current={selection.policy}
                      columns={[
                        { key: "label", header: "Policy" },
                        {
                          key: "gross",
                          header: "Gross",
                          num: { bare: true, interval: true },
                        },
                        {
                          key: "net",
                          header: "Net of last-day financing",
                          num: { bare: true, interval: true },
                        },
                        { key: "trials", header: "Outcomes reaching day 30" },
                        {
                          key: "cost",
                          header: "Mean cost",
                          num: { bare: true, digits: 3 },
                        },
                      ]}
                      rows={terminal.map((t) => ({
                        key: lk.policy.fromKey(t.policy) ?? t.policy.key,
                        label: label(t.policy),
                        gross: t.terminal_free_cash,
                        net: t.terminal_free_cash_net,
                        trials: t.terminal_free_cash_net_trials,
                        cost: t.total_cost,
                      }))}
                      note="USD millions, with 95% intervals."
                    />
                  </Disclosure>
                </div>
              </div>
            )}
          </Section>

          <Section
            id="collateral-optimising"
            className="collateral-opt"
            title="Optimising, on a targeted sample"
            reading="The optimising policy against each rule policy, on paired outcomes drawn with sampling weights."
          >
            {!computed ? (
              notComputedBlock
            ) : opt.length === 0 ? (
              <Unavailable height={200}>
                {reasonText(optimising?.incidence.note) ??
                  "The optimising policy was not assessed for these conditions."}
              </Unavailable>
            ) : (
              <div className="collateral-opt__grid">
                <div className="collateral-opt__lead">
                  {optimising && (
                    <Metric
                      label="Optimising: payment missed within the horizon"
                      figure={optimising.incidence}
                    />
                  )}
                  <Note lead="Different planning inputs">
                    {c.optimising_disclosure}
                  </Note>
                </div>
                <div className="collateral-opt__body">
                  <DataTable
                    caption="Optimising against each rule policy"
                    rowKey="key"
                    current={selection.policy}
                    columns={[
                      { key: "label", header: "Compared with" },
                      {
                        key: "base",
                        header: OPT_HEAD.base,
                        align: "right",
                        render: (r) => (
                          <>
                            <span className="collateral-opt__key">{OPT_HEAD.base}</span>
                            <Num figure={r.base as Figure} count />
                          </>
                        ),
                      },
                      {
                        key: "change",
                        header: OPT_HEAD.change,
                        align: "right",
                        render: (r) => (
                          <>
                            <span className="collateral-opt__key">{OPT_HEAD.change}</span>
                            <ChartNum figure={r.change as Figure} />
                            <OptInterval figure={r.change as Figure} />
                          </>
                        ),
                      },
                      {
                        key: "cost",
                        header: OPT_HEAD.cost,
                        align: "right",
                        render: (r) => (
                          <>
                            <span className="collateral-opt__key">{OPT_HEAD.cost}</span>
                            <Num figure={r.cost as Figure} bare digits={3} />
                            <OptInterval figure={r.cost as Figure} cost />
                          </>
                        ),
                      },
                    ]}
                    rows={opt.map((o) => ({
                      key:
                        lk.policy.fromKey(o.base_policy) ?? o.base_policy.key,
                      label: label(o.base_policy),
                      base: o.failure.base,
                      change: o.failure.difference,
                      cost: o.total_cost.difference,
                    }))}
                    note="Each change is estimated on a targeted sample of paired outcomes with sampling weights, so holds for that comparison alone."
                  />
                  <Dumbbell
                    level={3}
                    title="Day 30 free cash on the paired outcomes"
                    reading="Where both policies reach the last day: gross free cash (ring) against cash net of last-day financing (filled). Gross figures flatter the optimising policy."
                    rows={opt.flatMap((o) => [
                      {
                        key: `${o.base_policy.key}-base`,
                        label: `${label(o.base_policy)}, paired outcomes`,
                        policy: lk.policy.fromKey(o.base_policy),
                        a: o.terminal_free_cash.base,
                        b: o.terminal_free_cash_net.base,
                      },
                      {
                        key: `${o.base_policy.key}-opt`,
                        label: `Optimising, paired with ${label(o.base_policy)}`,
                        policy: "optimising",
                        a: o.terminal_free_cash.other,
                        b: o.terminal_free_cash_net.other,
                      },
                    ])}
                    aLabel={A_LABEL}
                    bLabel={B_LABEL}
                    axisTitle="Mean free cash at the day 30 close, USD millions"
                  />
                </div>
              </div>
            )}
          </Section>
        </>
      )}
    </>
  );
}

/* ---------- Failures with market prices held flat ---------- */

function FlatSection({ c, lk }: { c: CollateralData; lk: Lookup }) {
  const { selection, setSelection } = useSelection();
  const cfg = collateralConfig(c, selection.fund);
  const rows: PointRow[] = byPolicy(
    c.flat_outcomes
      .filter((f) => f.configuration.key === cfg?.key)
      .map((f) => {
        const slug = lk.policy.fromKey(f.policy);
        return {
          key: f.policy.key,
          label: slug ? policyLabel(slug) : f.policy.label,
          policy: slug,
          points: f.points,
          failing: f.failing,
          numerical: f.failing_numerical,
        };
      }),
    (r) => r.policy,
  );
  const disclosure = c.flat_outcomes.find(
    (f) => f.configuration.key === cfg?.key && f.disclosure,
  )?.disclosure;

  return (
    <Section
      id="collateral-flat"
      className="collateral-flat"
      title="Failures with market prices held flat"
      reading={`Each square is one funding point, a combination of the funding terms. With prices flat, a missed payment comes from funding and the policy alone. ${fundLabel(selection.fund)}, any market.`}
    >
      {rows.length > 0 ? (
        <>
          <PointFields
            rows={rows}
            selected={selection.policy}
            onSelect={(p) => setSelection({ policy: p })}
          />
          {disclosure && <Note lead="Optimising policy">{disclosure}</Note>}
          <Disclosure>
            <DataTable
              caption="Funding points with a missed payment on a flat market"
              hideCaption
              rowKey="key"
              current={selection.policy}
              columns={[
                { key: "label", header: "Policy" },
                {
                  key: "failing",
                  header: "Funding points with a missed payment",
                },
                { key: "numerical", header: "Of which negligible failures" },
                { key: "points", header: "Funding points" },
              ]}
              rows={rows.map((r) => ({ ...r, key: r.policy ?? r.key }))}
              note="Exact counts over every funding point, 30 business days."
            />
          </Disclosure>
        </>
      ) : (
        <Unavailable height={200}>
          No flat-market results are published for this fund.
        </Unavailable>
      )}
    </Section>
  );
}
