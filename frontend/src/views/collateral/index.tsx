/*
  Collateral view: what the fund holds, what is already pledged, what lenders advance against
  the rest after haircuts, and what each decision policy does with it, from published results.
*/
import { useMemo } from "react";
import "./collateral.css";
import { SelectionBar, useSelection, type Availability } from "../../app/selection";
import { IntervalDotPlot } from "../../charts";
import type { CollateralData } from "../../data/collateral";
import { useDataset } from "../../data/core";
import type { Figure } from "../../data/core";
import type { FundingData } from "../../data/funding";
import type { InstitutionData } from "../../data/institution";
import type { MetaData } from "../../data/meta";
import {
  Band,
  DataTable,
  DatasetGate,
  Empty,
  HeadroomLine,
  Notice,
  Num,
  Placeholder,
  Statement,
  Unavailable,
  FUNDING,
  formatValue,
  fundLabel,
  fundingLabel,
  marketLabel,
  policyLabel,
  type PolicyKey,
} from "../../ui";
import { CapacityChart, type CapacityAsset } from "./CapacityChart";
import { CashDumbbell, type CashRow } from "./CashDumbbell";
import { ChangePlot, type ChangeRow } from "./ChangePlot";
import { FlatBars, type FlatRow } from "./FlatBars";
import { PpNum } from "./PpNum";
import { collateralConfig, hasCell, inCell, institutionConfig, makeLookup, policyOrder, resilienceRow, type Lookup } from "./data";

type Loaded<T> = { data: T | undefined; error: string | undefined; loading: boolean };

/** A dataset reason without its leading "Not computed:", which the outlined block already states. */
function reasonText(note?: string): string | undefined {
  if (!note) return undefined;
  const rest = note.replace(/^Not computed[:.]\s*/i, "");
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}

function both<A, B>(a: Loaded<A>, b: Loaded<B>): Loaded<[A, B]> {
  return {
    loading: a.loading || b.loading,
    error: a.error ?? b.error,
    data: a.data !== undefined && b.data !== undefined ? [a.data, b.data] : undefined,
  };
}

export default function CollateralView() {
  const collateral = useDataset<CollateralData>("collateral");
  const institution = useDataset<InstitutionData>("institution");
  const funding = useDataset<FundingData>("funding");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="mb-page collateral">
      <DatasetGate state={both(collateral, institution)} shape="statement">
        {([c, i]) => <CollateralBody c={c} inst={i} funding={funding} meta={meta.data} />}
      </DatasetGate>
    </div>
  );
}

type BodyProps = { c: CollateralData; inst: InstitutionData; funding: Loaded<FundingData>; meta?: MetaData };

function CollateralBody({ c, inst, funding, meta }: BodyProps) {
  const { selection } = useSelection();
  const lk = useMemo(() => makeLookup(c), [c]);
  const cfg = collateralConfig(c, selection.fund);
  const profile = institutionConfig(c, inst, selection.fund);
  const regimeIndex = FUNDING.findIndex((f) => f.value === selection.funding);
  const regimeChoice = c.funding_regimes[regimeIndex];
  const regime = funding.data?.regimes.find((r) => r.key === regimeChoice?.key);
  const fundingName = fundingLabel(selection.funding);
  const days = c.horizon.days.value ?? 0;
  const daysText = formatValue(days, "count");

  const assets: CapacityAsset[] = useMemo(() => {
    if (!cfg || !profile) return [];
    return cfg.capacity.flatMap((cap) => {
      const inv = profile.inventory.find((r) => r.asset.key === cap.asset.key);
      const elig = c.eligibility.find((e) => e.asset.key === cap.asset.key);
      if (!inv || !elig) return [];
      const sameSource = (f: Figure) => f.source.file === cap.free.source.file && f.source.field === cap.free.source.field;
      const repoEntry = cap.repo_lending_value.find((r) => lk.funding.fromKey(r) === selection.funding);
      return [
        {
          key: cap.asset.key,
          label: cap.asset.label,
          holding: inv.holding,
          free: cap.free,
          pledges: inv.locations.filter((l) => !sameSource(l.value)).map((l) => ({ key: l.key, label: l.label, figure: l.value })),
          repo: elig.repo && repoEntry?.value ? repoEntry.value : null,
          repoHaircut: regime?.repo_haircut,
          standby: cap.standby_lending_value,
          standbyHaircut: elig.standby_haircut,
        },
      ];
    });
  }, [c, cfg, profile, lk, selection.funding, regime]);

  if (!cfg || !profile) {
    return (
      <Statement question="What collateral can the fund still pledge?">
        <Unavailable>No published inventory for this fund.</Unavailable>
      </Statement>
    );
  }

  return (
    <>
      <Statement
        question="What collateral can the fund still pledge?"
        controls={<SelectionBar dims={["fund", "funding"]} label="Fund and funding regime for the inventory" />}
        answer={
          <div className="mb-stack">
            <div className="collateral__answer">
              <Num figure={cfg.encumbrance.unencumbered_treasuries} size="poster" />
              <p className="mb-statement__caption">
                of Treasury notes free to pledge at the opening close, {fundLabel(selection.fund)}, market value before haircuts.
              </p>
            </div>
            <CapacityChart
              level={2}
              title="Holdings, pledges and lending value by asset"
              reading={`${fundLabel(selection.fund)}: each asset's market value at the opening close, split into free and pledged, above what lenders advance against the free part after the ${fundingName.toLowerCase()} funding haircut and the standby haircut.`}
              assets={assets}
              fundingName={fundingName}
            />
          </div>
        }
        caption="USD millions at the opening close. Lending value is the free market value less the haircut, before facility limits."
      >
        <Notice title="Facility limits">
          Lending value is not all borrowable. The standby facility lends at most <Num figure={cfg.standby_limit} />, with equities securing at most{" "}
          <Num figure={cfg.equity_max_share} /> of a draw; uncommitted borrowing is capped at <Num figure={cfg.uncommitted_line} /> above the opening repo.
        </Notice>
        {regime ? (
          <Notice title={`${fundingName} funding`}>{regime.description}</Notice>
        ) : funding.loading ? (
          <Placeholder shape="lines" />
        ) : null}
        <p className="mb-small collateral__synthetic">{meta?.statements.synthetic ?? c.conditioning}</p>
      </Statement>

      <Eligibility c={c} cfg={cfg} lk={lk} funding={funding} />
      <Pledges profile={profile} cfg={cfg} />
      <Policies c={c} />
      <Comparison c={c} inst={inst} lk={lk} daysText={daysText} />
      <FlatOutcomes c={c} lk={lk} />
    </>
  );
}

/* Eligibility, haircuts and lending value under each funding regime */
function Eligibility({
  c,
  cfg,
  lk,
  funding,
}: {
  c: CollateralData;
  cfg: CollateralData["configurations"][number];
  lk: Lookup;
  funding: Loaded<FundingData>;
}) {
  const eligRows = c.eligibility.map((e) => ({
    key: e.asset.key,
    asset: e.asset.label,
    repo: e.repo && e.uncommitted ? "Accepted" : e.repo ? "Repo only" : e.uncommitted ? "Uncommitted only" : "Not accepted",
    standby: e.standby_haircut,
    dealer: e.independent_amount_valuation ?? "Not accepted",
    vm: e.variation_margin ? "Accepted" : "Cash only",
  }));

  const regimeCols = c.funding_regimes.map((r) => ({ key: r.key, slug: lk.funding.fromKey(r), label: r.label }));
  const lendRows = cfg.capacity.map((cap) => {
    const row: Record<string, unknown> = { key: cap.asset.key, asset: cap.asset.label, free: cap.free, standby: cap.standby_lending_value };
    for (const rc of regimeCols) {
      const entry = cap.repo_lending_value.find((r) => r.key === rc.key);
      row[`repo-${rc.key}`] = entry?.value ?? "Not accepted";
    }
    return row;
  });

  return (
    <section className="mb-section collateral__section" aria-labelledby="collateral-elig">
      <h2 id="collateral-elig" className="mb-h2">
        Who accepts which asset, at what haircut
      </h2>
      <p className="collateral__lede">
        Treasury notes secure repo, uncommitted borrowing, the standby facility and independent amounts. Equities secure only standby draws. Variation margin
        is paid in cash.
      </p>
      <div className="collateral__pair">
        <div className="collateral__haircuts">
          <h3 className="mb-h3">Repo haircut once funding stress starts</h3>
          {funding.data ? (
            <dl className="collateral__strip">
              {funding.data.regimes.map((r) => {
                const slug = lk.funding.fromKey(r);
                return (
                  <div key={r.key}>
                    <dt>{slug ? fundingLabel(slug) : r.label}</dt>
                    <dd>
                      <Num figure={r.repo_haircut} size="large" />
                    </dd>
                  </div>
                );
              })}
            </dl>
          ) : funding.loading ? (
            <Placeholder shape="lines" />
          ) : (
            <Empty>Repo haircuts could not be loaded.</Empty>
          )}
        </div>
        <DataTable
          caption="Eligibility and haircut by asset"
          rowKey="key"
          columns={[
            { key: "asset", header: "Asset" },
            { key: "repo", header: "Repo and uncommitted borrowing" },
            { key: "standby", header: "Standby haircut", align: "right" },
            { key: "dealer", header: "Dealer valuation, independent amount", align: "right" },
            { key: "vm", header: "Variation margin" },
          ]}
          rows={eligRows}
          note="Dealer valuation is the share of market value a dealer counts toward the independent amount."
        />
      </div>
      <DataTable
        caption="Lending value of free holdings by funding regime"
        rowKey="key"
        columns={[
          { key: "asset", header: "Asset" },
          { key: "free", header: "Free, market value", align: "right", num: { bare: true } },
          ...regimeCols.map((rc) => ({
            key: `repo-${rc.key}`,
            header: `Repo, ${rc.slug ? fundingLabel(rc.slug) : rc.label}`,
            align: "right" as const,
            num: { bare: true },
          })),
          { key: "standby", header: "Standby", align: "right", num: { bare: true } },
        ]}
        rows={lendRows}
        note="USD millions, before facility limits. A tighter funding regime raises the repo haircut and lowers what the same free holding secures."
      />
    </section>
  );
}

/* Pledges at the opening close and the coverage they provide */
function Pledges({
  profile,
  cfg,
}: {
  profile: InstitutionData["configurations"][number];
  cfg: CollateralData["configurations"][number];
}) {
  const locations = profile.inventory[0]?.locations ?? [];
  const rows = profile.inventory.map((inv) => {
    const row: Record<string, unknown> = { key: inv.asset.key, asset: inv.asset.label, holding: inv.holding };
    for (const l of inv.locations) row[`loc-${l.key}`] = l.value;
    return row;
  });
  const enc = cfg.encumbrance;
  const short = (f: Figure, g: Figure) => (f.value ?? 0) < (g.value ?? 0);
  const crossed = short(enc.repo_coverage_provided, enc.repo_coverage_required) || enc.independent_amounts.some((d) => short(d.valued, d.required));

  return (
    <>
      <section className="mb-section collateral__section" aria-labelledby="collateral-pledges">
        <h2 id="collateral-pledges" className="mb-h2">
          What is already pledged at the opening
        </h2>
        <DataTable
          caption="Market value by location at the opening close"
          rowKey="key"
          columns={[
            { key: "asset", header: "Asset" },
            { key: "holding", header: "Held", align: "right", num: { bare: true } },
            ...locations.map((l) => ({ key: `loc-${l.key}`, header: l.label, align: "right" as const, num: { bare: true } })),
          ]}
          rows={rows}
          note="USD millions."
        />
      </section>
      <div className="collateral__coverage" aria-labelledby="collateral-coverage" role="group">
        <h3 id="collateral-coverage" className="mb-h3 collateral__coverage-title">
          Pledged value against what each counterparty requires
        </h3>
        <HeadroomLine
          label={crossed ? "Coverage short" : "Coverage line"}
          crossed={crossed}
          aboveLabel="Pledged value after haircut or valuation"
          belowLabel="Coverage required"
          above={
            <div className="collateral__cov">
              <div>
                <p className="collateral__covhead">Repo lender, pool after haircut</p>
                <Num figure={enc.repo_coverage_provided} size="large" />
                <p className="mb-small">
                  Pool market value <Num figure={enc.repo_pool} />
                </p>
              </div>
              {enc.independent_amounts.map((d) => (
                <div key={d.dealer.key}>
                  <p className="collateral__covhead">{d.dealer.label}, posted and valued</p>
                  <Num figure={d.valued} size="large" />
                  <p className="mb-small">
                    Securities <Num figure={d.posted_securities} />, cash <Num figure={d.posted_cash} />
                  </p>
                </div>
              ))}
            </div>
          }
          below={
            <div className="collateral__cov">
              <div>
                <p className="collateral__covhead">Principal plus accrued interest</p>
                <Num figure={enc.repo_coverage_required} size="large" />
              </div>
              {enc.independent_amounts.map((d) => (
                <div key={d.dealer.key}>
                  <p className="collateral__covhead">{d.dealer.label}, independent amount required</p>
                  <Num figure={d.required} size="large" />
                </div>
              ))}
            </div>
          }
        />
      </div>
    </>
  );
}

/* The five decision policies in plain words */
function Policies({ c }: { c: CollateralData }) {
  return (
    <Band tone="field" labelledBy="collateral-policies">
      <h2 id="collateral-policies" className="mb-h2">
        What each policy does with collateral
      </h2>
      <dl className="collateral__policies">
        {c.policies.map((p) => (
          <div key={p.key} className="collateral__policy">
            <dt>{p.label}</dt>
            <dd>
              <p>{p.description}</p>
              <p className="collateral__policy-coll">{p.collateral}</p>
            </dd>
          </div>
        ))}
      </dl>
      <Notice tone="field">
        {c.common_rules}
      </Notice>
    </Band>
  );
}

/* Published results for the selected fund, funding and market */
function Comparison({ c, inst, lk, daysText }: { c: CollateralData; inst: InstitutionData; lk: Lookup; daysText: string }) {
  const { selection } = useSelection();
  const availability: Availability = (s) => hasCell(c, inst, lk, s);
  const profile = institutionConfig(c, inst, selection.fund);
  const row = resilienceRow(lk, profile, selection);
  const cellName = `${fundLabel(selection.fund)}; ${fundingLabel(selection.funding)} funding; ${marketLabel(selection.market)} market`;

  const sortByPolicy = <T,>(xs: T[], key: (x: T) => PolicyKey | undefined) => [...xs].sort((a, b) => policyOrder(key(a)) - policyOrder(key(b)));

  return (
    <section className="mb-section collateral__section" aria-labelledby="collateral-compare">
      <h2 id="collateral-compare" className="mb-h2">
        Which policy keeps the fund paying here?
      </h2>
      <div className="collateral__controls">
        <SelectionBar dims={["fund", "funding", "market"]} availability={availability} label="Fund, funding and market for the policy comparison" />
      </div>
      <p className="mb-small collateral__cell">{cellName}.</p>
      {!row?.computed ? (
        <Unavailable>{reasonText(row?.reason?.note) ?? "This combination of fund, funding and market conditions was not modelled. Nothing is estimated or filled in."}</Unavailable>
      ) : (
        <ComparisonResults
          c={c}
          inst={inst}
          lk={lk}
          daysText={daysText}
          rows={sortByPolicy(row.policies, (p) => lk.policy.fromKey(p.policy))}
          sortByPolicy={sortByPolicy}
        />
      )}
    </section>
  );
}

function ComparisonResults({
  c,
  inst,
  lk,
  daysText,
  rows,
  sortByPolicy,
}: {
  c: CollateralData;
  inst: InstitutionData;
  lk: Lookup;
  daysText: string;
  rows: InstitutionData["configurations"][number]["resilience"][number]["policies"];
  sortByPolicy: <T>(xs: T[], key: (x: T) => PolicyKey | undefined) => T[];
}) {
  const { selection } = useSelection();
  const optimising = rows.find((p) => lk.policy.fromKey(p.policy) === "optimising");

  const terminal = sortByPolicy(inCell(c.terminal, c, lk, selection), (t) => lk.policy.fromKey(t.policy));
  const diffs = sortByPolicy(inCell(c.differences, c, lk, selection), (d) => lk.policy.fromKey(d.base_policy));
  const opt = sortByPolicy(inCell(c.optimising, c, lk, selection), (d) => lk.policy.fromKey(d.base_policy));

  const label = (choice: { key: string; label: string }) => {
    const slug = lk.policy.fromKey(choice);
    return slug ? policyLabel(slug) : choice.label;
  };

  const changeRows: ChangeRow[] = diffs.map((d) => ({
    key: `${d.base_policy.key}-${d.other_policy.key}`,
    label: `${label(d.other_policy)} against ${label(d.base_policy)}`,
    policy: lk.policy.fromKey(d.other_policy),
    figure: d.failure,
    extra: { net: d.terminal_free_cash_net, cost: d.total_cost },
  }));

  const cashRows: (CashRow & { grossTrials: Figure })[] = terminal.map((t) => ({
    key: t.policy.key,
    label: label(t.policy),
    policy: lk.policy.fromKey(t.policy),
    gross: t.terminal_free_cash,
    net: t.terminal_free_cash_net,
    cost: t.total_cost,
    trials: t.terminal_free_cash_net_trials,
    grossTrials: t.terminal_free_cash_trials,
  }));

  const optCash: CashRow[] = opt.flatMap((o) => [
    {
      key: `${o.base_policy.key}-base`,
      label: `${label(o.base_policy)}, paired trials`,
      policy: lk.policy.fromKey(o.base_policy),
      gross: o.terminal_free_cash.base,
      net: o.terminal_free_cash_net.base,
      trials: o.terminal_free_cash_net.trials,
    },
    {
      key: `${o.base_policy.key}-opt`,
      label: `Optimising, paired with ${label(o.base_policy)}`,
      policy: "optimising" as PolicyKey,
      gross: o.terminal_free_cash.other,
      net: o.terminal_free_cash_net.other,
      trials: o.terminal_free_cash_net.trials,
    },
  ]);

  return (
    <div className="mb-stack collateral__results">
      <Notice title="Conditional result">{c.conditioning}</Notice>

      <IntervalDotPlot
        title={`Missed payments within ${daysText} business days`}
        reading="Each mark is a policy's failure incidence with the 95% interval; a ring at zero marks no failure observed, with a dashed line to the upper bound."
        rows={rows.map((p) => {
          const slug = lk.policy.fromKey(p.policy);
          return { key: p.policy.key, label: label(p.policy), policy: slug, figure: p.incidence };
        })}
        xLabel="Failure incidence, % of trials"
        scale="sqrt"
      />
      <div className="collateral__notes">
        <Notice tone="fail" title="Missed payment, not insolvency">
          {inst.failure_definition}
        </Notice>
        <Notice title="Negligible failure">{inst.numerical_scale} The axis is stretched near zero so small incidences stay visible.</Notice>
      </div>

      {changeRows.length > 0 ? (
        <>
          <ChangePlot
            title="Change in failure incidence on the same trials"
            reading="Each row runs two policies on identical trials; the change is the first policy's incidence less the second's, with the 95% interval."
            rows={changeRows}
            extraColumns={[
              { key: "net", header: `Change in net free cash at the day ${daysText} close, USD millions`, num: { bare: true } },
              { key: "cost", header: "Change in mean cost, USD millions", num: { bare: true, digits: 3 } },
            ]}
          />
          <Notice title="Intervals">Each interval holds for that comparison only, not jointly across the rows shown together.</Notice>
        </>
      ) : (
        <Empty>No paired comparison is published for this combination.</Empty>
      )}

      {cashRows.length > 0 && (
        <>
          <CashDumbbell
            title={`Day ${daysText} free cash, gross and net`}
            reading={`For trials that reach day ${daysText} without a missed payment, mean free cash before and after deducting borrowing newly accepted on the last day, with 95% intervals.`}
            rows={cashRows}
            axisLabel={`Mean free cash at the day ${daysText} close, USD millions`}
          />
          <Notice title="Gross flatters last-day borrowing">
            A policy that borrows on the last day shows more gross cash than the fund holds unaided. The net figure deducts uncommitted borrowing and standby
            draws newly accepted on day {daysText}.
          </Notice>
          <DataTable
            caption={`Mean cost over ${daysText} business days`}
            rowKey="key"
            columns={[
              { key: "label", header: "Policy" },
              { key: "cost", header: "Mean cost", align: "right", num: { bare: true, digits: 3 } },
              {
                key: "survive",
                header: `Trials reaching day ${daysText}`,
                align: "right",
                render: (r) => <Num figure={r.grossTrials as Figure} />,
              },
            ]}
            rows={cashRows}
            note="Funding, fee and sale cost, USD millions."
          />
        </>
      )}

      <div className="collateral__opt">
        <h3 className="mb-h3 collateral__h3">Optimising policy, on a targeted sample</h3>
        {opt.length > 0 ? (
          <div className="mb-stack">
            <Notice title="Different planning inputs">{c.optimising_disclosure}</Notice>
            {optimising && (
              <p className="collateral__optinc">
                Failure incidence of the optimising policy, {fundLabel(selection.fund)}, {fundingLabel(selection.funding).toLowerCase()} funding,{" "}
                {marketLabel(selection.market).toLowerCase()} market: <Num figure={optimising.incidence} interval />
              </p>
            )}
            <DataTable
              caption="Optimising policy against each rule policy"
              rowKey="key"
              columns={[
                { key: "label", header: "Compared with" },
                { key: "base", header: "Failure incidence, rule policy", align: "right", num: { count: true } },
                { key: "change", header: "Change, optimising less rule policy, on the paired trials", align: "right", render: (r) => <PpNum figure={r.change as Figure} interval /> },
                { key: "cost", header: "Change in mean cost, USD millions", align: "right", num: { bare: true, digits: 3, interval: true } },
              ]}
              rows={opt.map((o) => ({
                key: o.base_policy.key,
                label: label(o.base_policy),
                base: o.failure.base,
                change: o.failure.difference,
                cost: o.total_cost.difference,
              }))}
              note="Each change is estimated on a targeted sample of paired trials with sampling weights, so holds for that comparison only."
            />
            <CashDumbbell
              title={`Optimising: day ${daysText} free cash`}
              reading="On sampled pairs where both policies reach the last day, mean free cash before and after deducting financing newly accepted on that day."
              rows={optCash}
              axisLabel={`Mean free cash at the day ${daysText} close, USD millions`}
              level={4}
            />
          </div>
        ) : (
          <Unavailable>{reasonText(optimising?.incidence.note) ?? "The optimising policy was not assessed for this combination."}</Unavailable>
        )}
      </div>
    </div>
  );
}

/* Flat-market outcomes over the funding points, by policy */
function FlatOutcomes({ c, lk }: { c: CollateralData; lk: Lookup }) {
  const { selection } = useSelection();
  const cfg = collateralConfig(c, selection.fund);
  const rows: FlatRow[] = c.flat_outcomes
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
    })
    .sort((a, b) => policyOrder(a.policy) - policyOrder(b.policy));
  const disclosure = c.flat_outcomes.find((f) => f.configuration.key === cfg?.key && f.disclosure)?.disclosure;

  return (
    <section className="mb-section collateral__section" aria-labelledby="collateral-flat">
      <h2 id="collateral-flat" className="mb-h2">
        Which funding terms fail with no market move?
      </h2>
      <p className="collateral__lede">
        Each funding point is one combination of the funding terms. With prices held flat, a missed payment comes from funding and the policy alone. Results
        for {fundLabel(selection.fund)}, whatever the market selected.
      </p>
      {rows.length > 0 ? (
        <FlatBars
          title="Funding points with a missed payment, flat market"
          reading="Each bar counts the funding points at which the policy misses a payment while prices stay flat; the outline runs to all funding points."
          rows={rows}
        />
      ) : (
        <Unavailable>No flat-market results are published for this fund.</Unavailable>
      )}
      {disclosure && <Notice title="Optimising policy">{disclosure}</Notice>}
    </section>
  );
}
