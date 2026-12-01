/*
  Reverse stress: how large a shock breaks the fund. The map of 192 funding points of the
  reference fund leads, with the selected point read across the headroom line beside it and the
  limits of the search stated next to the map. Then the two policies compared, the named
  funding regimes for other funds and policies, failure paths followed day by day, and the
  account of what the search covers.
*/
import { useMemo, useState } from "react";
import { Link } from "react-router";
import "./reverse.css";
import { SelectionBar, useSelection } from "../../app/selection";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import type { ReverseData } from "../../data/reverse";
import { Band, DatasetGate, Num, Statement, Unavailable, policyLabel } from "../../ui";
import { FailurePaths } from "./FailurePaths";
import { FrontierMap } from "./FrontierMap";
import { MapLimits, SearchAccount } from "./Limits";
import { NamedPoints } from "./NamedPoints";
import { PointDetail } from "./PointDetail";
import { PolicyCompare } from "./PolicyCompare";
import { FRONTIER_RAMP, FUND_KEY, POLICY_KEY, buildLayout, coverageFor, frontierAvailability, hasFrontier, namedPoint } from "./model";
import { OutOf, makeRamp } from "./parts";

const PATHS_ID = "reverse-paths";

function Answer({ data }: { data: ReverseData }) {
  const { selection } = useSelection();
  const s = data.frontier.summary[POLICY_KEY[selection.policy]];
  if (!s) return null;
  if (s.median.status === "computed" && s.median.value !== null) {
    return <Num figure={s.median} size="poster" />;
  }
  return <span className="reverse-answer__words">No failure found</span>;
}

function Caption({ data }: { data: ReverseData }) {
  const { selection } = useSelection();
  const s = data.frontier.summary[POLICY_KEY[selection.policy]];
  if (!s) return null;
  if (s.median.status === "computed" && s.median.value !== null) {
    return (
      <>
        Median severity of the least severe failing shock found, across <OutOf figure={s.converged} /> funding points where the search settled,{" "}
        {policyLabel(selection.policy)} policy. Smallest <Num figure={s.smallest} />, largest <Num figure={s.largest} />.
      </>
    );
  }
  return (
    <>
      Under the {policyLabel(selection.policy)} policy no market shock within the searched range caused a failure at <OutOf figure={s.noFailureFound} /> funding
      points. At <OutOf figure={s.flatPathFailure} /> the fund fails with no market shock at all.
    </>
  );
}

function ReverseBody({ data, meta }: { data: ReverseData; meta: MetaData }) {
  const { selection, search } = useSelection();
  const layout = useMemo(() => buildLayout(data), [data]);
  const wf = data.frontier.summary.waterfall;
  const ramp = useMemo(() => makeRamp(wf?.smallest.value ?? 0, wf?.largest.value ?? 8), [wf]);
  const availability = useMemo(() => frontierAvailability(data), [data]);
  const available = hasFrontier(data, selection.policy);

  const [picked, setPicked] = useState<string | undefined>(undefined);
  const fallback = namedPoint(data, selection.funding)?.key ?? data.frontier.points[0]?.key;
  const pointKey = picked ?? fallback;
  const point = data.frontier.points.find((p) => p.key === pointKey);

  const [replayKey, setReplayKey] = useState<string>(data.replays[0]?.key ?? "");
  const follow = (key: string) => {
    setReplayKey(key);
    requestAnimationFrame(() => {
      const h = document.getElementById(`${PATHS_ID}-h`);
      h?.scrollIntoView({ block: "start" });
      h?.focus({ preventScroll: true });
    });
  };

  const missing = coverageFor(data, FUND_KEY.reference, POLICY_KEY[selection.policy], FRONTIER_RAMP);

  return (
    <>
      <Statement
        question="How large a shock breaks the fund?"
        controls={<SelectionBar availability={availability} dims={["policy"]} label="Policy for the map of funding points" />}
        answer={available ? <Answer data={data} /> : <Unavailable>{missing?.reason}</Unavailable>}
        caption={available ? <Caption data={data} /> : undefined}
      >
        <p>
          {data.statements.severity} {data.statements.conditioning}
        </p>
      </Statement>

      <section className="reverse-mapsec" aria-label="Map of funding points">
        {available ? (
          <div className="reverse-mapsec__grid">
            <div className="reverse-mapsec__main">
              <FrontierMap data={data} layout={layout} policy={selection.policy} ramp={ramp} selected={pointKey} onSelect={setPicked} />
              <MapLimits data={data} />
            </div>
            <aside className="reverse-mapsec__side" aria-label="Selected funding point">
              {point && <PointDetail data={data} meta={meta} point={point} policy={selection.policy} ramp={ramp} onFollow={follow} />}
            </aside>
          </div>
        ) : (
          <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-4)" }}>
            <h2 className="mb-h2">Map of funding points</h2>
            <Unavailable>
              The map of every funding point is published for the {data.frontier.policies.map((p) => p.label).join(" and ")} policies only. Select {data.frontier.policies.map((p) => p.label).join(" or ")},
              or see the named funding regimes below.
            </Unavailable>
            <MapLimits data={data} />
          </div>
        )}
      </section>

      <section className="mb-section reverse-sec" aria-labelledby="reverse-compare-h">
        <h2 id="reverse-compare-h">How the waterfall and buffer policies differ</h2>
        <p className="mb-lede reverse-sec__lede">The same funding points of the reference fund, searched under two selling policies.</p>
        <dl className="reverse-policies">
          {data.frontier.policies.map((p) => (
            <div key={p.key}>
              <dt>{p.label}</dt>
              <dd>{meta.labels.policies.find((x) => x.key === p.key)?.long}</dd>
            </div>
          ))}
        </dl>
        <PolicyCompare data={data} ramp={ramp} />
      </section>

      <Band tone="deep" labelledBy="reverse-named-h">
        <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-5)" }}>
          <h2 id="reverse-named-h" className="mb-h2">
            Named funding regimes, other funds and policies
          </h2>
          <p className="mb-lede">
            Other funds and policies were searched at four named funding regimes only, with and without the standby facility. Combinations not searched are marked.
          </p>
          <NamedPoints data={data} ramp={ramp} onFollow={follow} />
        </div>
      </Band>

      <section className="mb-section reverse-sec" aria-labelledby={`${PATHS_ID}-h`} id={PATHS_ID}>
        <h2 id={`${PATHS_ID}-h`} tabIndex={-1}>
          Failing shocks followed day by day
        </h2>
        <p className="mb-lede reverse-sec__lede">A reported failing shock applied to the fund, followed from the opening to the missed payment.</p>
        <FailurePaths data={data} horizon={meta.horizon} selected={replayKey} onSelect={setReplayKey} headingId={PATHS_ID} />
      </section>

      <Band tone="field" labelledBy="reverse-account-h">
        <div className="mb-stack" style={{ ["--stack-gap" as string]: "var(--space-6)" }}>
          <h2 id="reverse-account-h" className="mb-h2">
            What the search covers and misses
          </h2>
          <SearchAccount data={data} meta={meta} />
          <p className="mb-small">
            <Link to={{ pathname: "/methodology", search }}>Assumptions and definitions</Link>
          </p>
        </div>
      </Band>
    </>
  );
}

export default function ReverseStressView() {
  const reverse = useDataset<ReverseData>("reverse");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="mb-page reverse">
      <DatasetGate state={reverse} shape="statement">
        {(data) => <DatasetGate state={meta} shape="statement">{(m) => <ReverseBody data={data} meta={m} />}</DatasetGate>}
      </DatasetGate>
    </div>
  );
}
