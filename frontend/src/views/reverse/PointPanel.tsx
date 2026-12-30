/*
  The selected funding point beside the map: its funding terms in plain words, the result of
  the search, where the severity sits on the searched range, the make-up of the shock, the
  payment missed and a way to follow that failure day by day where the path is published.
*/
import { ArrowDownIcon } from "@phosphor-icons/react";
import { ShockCompass } from "../../charts";
import type { MetaData } from "../../data/meta";
import type { FrontierPoint, ReverseData, SearchResult } from "../../data/reverse";
import { Button, NEGLIGIBLE_TEXT, Num, formatDay, formatSeverity, isNegligibleUnmet, sourceAttrs } from "../../ui";
import { kindOf, termsOf, usdDigits } from "./model";
import { OutcomeSwatch, SeverityStrip } from "./parts";

type Props = {
  data: ReverseData;
  meta: MetaData;
  point: FrontierPoint;
  policyKey: string;
  onFollow: (replayKey: string) => void;
};

function outcomeLong(meta: MetaData, key: string): string | undefined {
  return meta.labels.reverseOutcomes.find((o) => o.key === key)?.long;
}

function Severity({ data, result, policyKey }: { data: ReverseData; result: SearchResult; policyKey: string }) {
  const kind = kindOf(result);
  const median = data.frontier.summary[policyKey]?.median;
  const fig = kind === "numerical_only" ? result.negligibleSeverity : result.severity;
  if (!fig || fig.value === null) return null;
  const words =
    kind === "failure_found"
      ? "Least severe failing shock found, severity"
      : kind === "unconverged"
        ? "Last failure before the search stopped, severity"
        : "Severity of a negligible failure only";
  return (
    <div className="reverse-point__sev">
      <p className="reverse-point__sevlabel">{words}</p>
      <p className={`reverse-point__figure mb-figure${kind === "failure_found" ? " is-ember" : ""}`} {...sourceAttrs(fig)}>
        {formatSeverity(fig.value, 2)}
      </p>
      <SeverityStrip
        value={fig}
        median={kind === "failure_found" ? median : undefined}
        radius={data.domain.radius}
        label={`Severity ${formatSeverity(fig.value, 2)} on a searched range up to ${formatSeverity(data.domain.radius.value ?? 0, 0)}`}
      />
      {kind === "unconverged" && fig.note && <p className="reverse-point__small">{fig.note}.</p>}
      {kind === "numerical_only" && <p className="reverse-point__small">{data.statements.negligible}</p>}
    </div>
  );
}

function Missed({ result }: { result: SearchResult }) {
  const b = result.binding;
  if (!b) return null;
  const unmet = b.unmet;
  return (
    <dl className="reverse-point__missed">
      <div>
        <dt>Payment missed</dt>
        <dd>
          {b.obligation.label} to {b.counterparty.label}
        </dd>
      </div>
      <div>
        <dt>When</dt>
        <dd className="mb-figure" {...sourceAttrs(b.day)}>
          {formatDay(b.day.value ?? 0)}
        </dd>
      </div>
      {unmet && unmet.value !== null && (
        <div>
          <dt>Short at the deadline</dt>
          <dd className="is-ember">
            {isNegligibleUnmet(unmet.value) ? (
              <span {...sourceAttrs(unmet)}>{NEGLIGIBLE_TEXT}</span>
            ) : (
              <Num figure={unmet} digits={usdDigits(unmet.value)} />
            )}
          </dd>
        </div>
      )}
    </dl>
  );
}

export function PointPanel({ data, meta, point, policyKey, onFollow }: Props) {
  const result = point.results[policyKey];
  const kind = kindOf(result);
  const policyLabel = data.frontier.policies.find((p) => p.key === policyKey)?.label ?? "";
  const others = data.frontier.policies.filter((p) => p.key !== policyKey);
  return (
    <section className="reverse-point" aria-labelledby="reverse-point-h" aria-live="polite">
      <h2 id="reverse-point-h" className="reverse-point__title">
        {point.named ? point.named.label : "Selected funding point"}
      </h2>
      <dl className="reverse-point__terms">
        {termsOf(data, point).map((t) => (
          <div key={t.key}>
            <dt>{t.term}</dt>
            <dd {...(t.figure ? sourceAttrs(t.figure) : {})}>{t.level}</dd>
          </div>
        ))}
      </dl>

      <p className={`reverse-point__outcome${kind === "flat_path_failure" || kind === "failure_found" ? " is-ember" : ""}`}>
        <OutcomeSwatch kind={kind} severity={result?.severity} size={16} />
        <span>
          {result ? result.outcome.label : "Not computed"}
          <span className="reverse-point__policy">, {policyLabel} policy</span>
        </span>
      </p>

      {!result && <p className="reverse-point__small">{outcomeLong(meta, "not_computed")}.</p>}
      {result && (kind === "failure_found" || kind === "unconverged" || kind === "numerical_only") && (
        <Severity data={data} result={result} policyKey={policyKey} />
      )}
      {kind === "flat_path_failure" && <p className="reverse-point__small">{outcomeLong(meta, "flat_path_failure")}.</p>}
      {kind === "no_failure_found" && (
        <p className="reverse-point__small">
          No failing shock found up to a severity of <Num figure={data.domain.radius} digits={0} />. {data.statements.noFailure}
        </p>
      )}

      {result?.shock && (kind === "failure_found" || kind === "unconverged") && (
        <ShockCompass shock={result.shock} caption={kind === "failure_found" ? "Make-up of that shock, total move" : "Make-up of the last failing shock"} />
      )}

      {result && <Missed result={result} />}

      {result?.method && (
        <p className="reverse-point__small">{meta.labels.searchMethods.find((m) => m.key === result.method?.key)?.long ?? result.method.label}.</p>
      )}
      {result?.earlier && (
        <p className="reverse-point__small">
          An earlier directional search at this point found: {result.earlier.outcome.label.toLowerCase()}
          {result.earlier.economicSeverity && (
            <>
              , severity <Num figure={result.earlier.economicSeverity} />
            </>
          )}
          .
        </p>
      )}

      {result?.replay ? (
        <Button variant="primary" className="reverse-point__follow" onClick={() => onFollow(result.replay!.key)}>
          Follow this failure day by day
          <ArrowDownIcon size={16} weight="bold" aria-hidden />
        </Button>
      ) : (
        result && kind !== "no_failure_found" && <p className="reverse-point__small">No day-by-day record is published for this point.</p>
      )}

      {others.map((o) => {
        const r = point.results[o.key];
        const k = kindOf(r);
        return (
          <p key={o.key} className="reverse-point__other">
            <span className="reverse-point__otherlabel">Same point, {o.label} policy</span>
            <span className="reverse-point__otherval">
              <OutcomeSwatch kind={k} severity={r?.severity} size={12} />
              {r ? r.outcome.label : "Not computed"}
              {k === "failure_found" && r?.severity && (
                <>
                  , severity <Num figure={r.severity} />
                </>
              )}
            </span>
          </p>
        );
      })}
    </section>
  );
}
