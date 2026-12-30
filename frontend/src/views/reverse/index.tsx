/*
  Reverse stress: how large a shock breaks the fund.

  Opening   the question, and the answer as the map of 192 funding points of the reference
            fund (policy switch), the selected point beside it, and the limits of the map
            directly under it.
  Sections  where the two policies part ways (every point on the severity scale), a failure
            followed day by day, the named funding regimes for every fund and policy, and what
            the search covers and misses.
*/
import { useCallback, useMemo, useState } from "react";
import "./reverse.css";
import { useSelection } from "../../app/selection";
import { BreakingMap } from "../../charts";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import type { ReverseData } from "../../data/reverse";
import {
  Button,
  Comparison,
  DatasetGate,
  Loading,
  Metric,
  Note,
  Opening,
  POLICIES,
  Pick,
  Section,
  Switch,
  Unavailable,
  sourceAttrs,
  formatCount,
  type PolicyKey,
} from "../../ui";
import { FailureReplay } from "./FailureReplay";
import { MapLimits } from "./MapLimits";
import { NamedRegimes } from "./NamedRegimes";
import { PointPanel } from "./PointPanel";
import { AssumptionCheck, SearchRange } from "./SearchAccount";
import { SeverityRuler } from "./SeverityRuler";
import { BINS, POLICY_KEY, hasFrontier, replayPoint, slugOfPolicy } from "./model";
import { OutOf } from "./parts";

const PATHS_ID = "reverse-paths";

function ReverseBody({ data, meta }: { data: ReverseData; meta: MetaData }) {
  const { selection, setSelection } = useSelection();
  const available = hasFrontier(data, selection.policy);
  const policyKey = available ? POLICY_KEY[selection.policy] : data.frontier.policies[0]?.key ?? "waterfall";
  const summary = data.frontier.summary[policyKey];
  const points = data.frontier.points;
  const total = summary?.points;

  const [picked, setPicked] = useState<string | undefined>(undefined);
  const fallback = replayPoint(data, policyKey)?.key ?? points[0]?.key;
  const pointKey = picked ?? fallback;
  const point = points.find((p) => p.key === pointKey);

  const [replayKey, setReplayKey] = useState<string>(data.replays[0]?.key ?? "");
  const follow = useCallback((key: string) => {
    setReplayKey(key);
    requestAnimationFrame(() => {
      const h = document.getElementById(`${PATHS_ID}-title`);
      h?.scrollIntoView({ block: "start" });
      if (h) {
        h.setAttribute("tabindex", "-1");
        h.focus({ preventScroll: true });
      }
    });
  }, []);

  const policyOptions = useMemo(
    () =>
      POLICIES.map((p) => ({
        value: p.value,
        label: p.label,
        disabled: !hasFrontier(data, p.value),
        note: "Not computed",
      })),
    [data],
  );

  const mapReading =
    summary && summary.economic.value === 0
      ? "No market shock within the searched range breaks the fund here; ember squares fail with no shock at all."
      : "Each square is one combination of funding terms; brighter ember means a smaller shock was enough.";

  const lede = (
    <>
      The least severe market shock found to cause a missed payment, at each of{" "}
      {total ? (
        <span className="mb-figure reverse-inline" {...sourceAttrs(total)}>
          {formatCount(total.value ?? 0)}
        </span>
      ) : null}{" "}
      combinations of funding terms.
    </>
  );

  const answer = available ? (
    <div className="reverse-answer">
      <div className="reverse-answer__map">
        <BreakingMap
          title="Least severe failing shock found, by funding terms"
          reading={mapReading}
          level={2}
          coordinates={data.fundingCoordinates}
          points={points}
          policy={policyKey}
          bins={BINS}
          selectedKey={pointKey ?? null}
          onSelect={setPicked}
          note={`${data.frontier.fund.label}, shock phased in ${data.frontier.ramp.label.toLowerCase()}. ${data.statements.conditioning}`}
        />
      </div>
      <div className="reverse-answer__point">{point && <PointPanel data={data} meta={meta} point={point} policyKey={policyKey} onFollow={follow} />}</div>
      <div className="reverse-answer__limits">
        <MapLimits data={data} />
      </div>
    </div>
  ) : (
    <div className="reverse-answer reverse-answer--none">
      <Unavailable height={320}>
        The map of every funding point is published for the {data.frontier.policies.map((p) => p.label).join(" and ")} policies only. The named funding
        regimes below cover the other policies.
      </Unavailable>
      <Button variant="primary" onClick={() => setSelection({ policy: slugOfPolicy(data.frontier.policies[0].key) ?? "waterfall" })}>
        Show the {data.frontier.policies[0]?.label.toLowerCase()} map
      </Button>
      <MapLimits data={data} />
    </div>
  );

  const both = data.frontier.policies.map((p) => ({ key: p.key, label: p.label, s: data.frontier.summary[p.key] })).filter((x) => x.s);

  return (
    <>
      <Opening
        layout="stack"
        className="reverse-opening"
        title="How large a shock breaks the fund?"
        lede={lede}
        actions={
          <>
            {/* The segmented choice where five segments fit; a native select on a phone. */}
            <div className="reverse-policy reverse-policy--wide">
              <Switch
                legend="Policy"
                value={selection.policy}
                options={policyOptions}
                stack="never"
                onChange={(v) => setSelection({ policy: v as PolicyKey })}
              />
            </div>
            <div className="reverse-policy reverse-policy--narrow">
              <Pick label="Policy" value={selection.policy} options={policyOptions} width="full" onChange={(v) => setSelection({ policy: v as PolicyKey })} />
            </div>
          </>
        }
        answer={answer}
      />

      <Section
        id="reverse-policies"
        layout="aside"
        title="Where the two policies part ways"
        reading="The same funding points of the reference fund, searched under two ways of raising cash."
        side={
          <>
            <Metric
              size="lead"
              label="Funding points where a significant failing shock was found"
              figure={summary?.economic ?? both[0].s.economic}
              tone={summary && (summary.economic.value ?? 0) > 0 ? "stress" : "plain"}
              gloss={false}
              detail={false}
              note={
                summary ? (
                  <>
                    <OutOf figure={summary.economic} /> funding points, {data.frontier.policies.find((p) => p.key === policyKey)?.label.toLowerCase()} policy.
                  </>
                ) : undefined
              }
              compare={
                <Comparison items={both.map((b) => ({ id: b.key, label: b.label, figure: b.s.economic, current: b.key === policyKey }))} />
              }
            />
            <Metric
              label="Fail with no market shock at all"
              figure={summary?.flatPathFailure ?? both[0].s.flatPathFailure}
              tone="stress"
              gloss={false}
              detail={false}
              compare={
                <Comparison items={both.map((b) => ({ id: b.key, label: b.label, figure: b.s.flatPathFailure, current: b.key === policyKey }))} />
              }
            />
            <Note lead="Severity">{data.statements.severity}</Note>
          </>
        }
      >
        <SeverityRuler data={data} policyKey={policyKey} selectedPoint={pointKey} onSelectPoint={(k) => setPicked(k)} />
        <dl className="reverse-policies">
          {data.frontier.policies.map((p) => (
            <div key={p.key} className={p.key === policyKey ? "is-current" : undefined}>
              <dt>{p.label}</dt>
              <dd>{meta.labels.policies.find((x) => x.key === p.key)?.long}</dd>
            </div>
          ))}
        </dl>
      </Section>

      <Section
        id={PATHS_ID}
        layout="wide"
        title="Day by day to the missed payment"
        reading="A reported failing shock applied to the fund and followed from the opening to the payment missed."
      >
        <FailureReplay data={data} horizon={meta.horizon} selected={replayKey} onSelect={setReplayKey} />
      </Section>

      <Section
        id="reverse-regimes"
        title="Named regimes, other funds and policies"
        reading="Other funds and policies were searched at four named funding regimes, with and without the standby facility."
      >
        <NamedRegimes data={data} onFollow={follow} />
      </Section>

      <Section id="reverse-account" layout="split" title="What the search covers and misses" rule>
        <SearchRange data={data} />
        <AssumptionCheck data={data} meta={meta} />
      </Section>
    </>
  );
}

export default function ReverseStressView() {
  const reverse = useDataset<ReverseData>("reverse");
  const meta = useDataset<MetaData>("meta");
  if (reverse.loading || meta.loading) {
    return (
      <div className="reverse">
        <Loading shape="opening" />
      </div>
    );
  }
  return (
    <div className="reverse">
      <DatasetGate state={reverse} shape="opening">
        {(data) => <DatasetGate state={meta} shape="opening">{(m) => <ReverseBody data={data} meta={m} />}</DatasetGate>}
      </DatasetGate>
    </div>
  );
}
