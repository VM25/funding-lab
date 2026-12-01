/*
  The selected funding point, read across the headroom line: its funding terms and the failing
  shock above the line, the missed payment below it.
*/
import type { FrontierPoint, ReverseData, SearchResult } from "../../data/reverse";
import type { MetaData } from "../../data/meta";
import { Num, POLICIES, policyLabel, sourceAttrs, type PolicyKey } from "../../ui";
import { POLICY_KEY, kindOf, resultAt, termsOf } from "./model";
import { KIND_LABEL, Mark, type Ramp } from "./parts";

type Props = {
  data: ReverseData;
  meta: MetaData;
  point: FrontierPoint;
  policy: PolicyKey;
  ramp: Ramp;
  onFollow: (replayKey: string) => void;
};

/** USD millions with enough decimals to show a small shortfall. */
const usdDigits = (v: number | null) => (v !== null && Math.abs(v) < 0.1 ? 4 : 2);

function outcomeLong(meta: MetaData, key: string): string | undefined {
  return meta.labels.reverseOutcomes.find((o) => o.key === key)?.long;
}

function Shock({ result }: { result: SearchResult }) {
  if (!result.shock) return null;
  const s = result.shock;
  return (
    <dl className="reverse-detail__moves">
      <div>
        <dt>Direction</dt>
        <dd>{s.direction}</dd>
      </div>
      <div>
        <dt>Equity move, log return</dt>
        <dd>
          <Num figure={s.equity} />
        </dd>
      </div>
      <div>
        <dt>3-month rate move</dt>
        <dd>
          <Num figure={s.rate3m} />
        </dd>
      </div>
      <div>
        <dt>10-year rate move</dt>
        <dd>
          <Num figure={s.rate10y} />
        </dd>
      </div>
    </dl>
  );
}

function Above({ data, meta, result, ramp }: { data: ReverseData; meta: MetaData; result: SearchResult; ramp: Ramp }) {
  const kind = kindOf(result.outcome.key);
  return (
    <div className="reverse-detail__above">
      <p className="reverse-detail__outcome">
        <Mark kind={kind} ramp={ramp} figure={kind === "severity" ? result.severity : undefined} size={18} />
        <span>{result.outcome.label}</span>
      </p>
      {kind === "severity" && result.severity && (
        <p className="reverse-detail__sev">
          <Num figure={result.severity} size="large" />
          <span className="reverse-detail__sevlabel">severity of the least severe failing shock found</span>
        </p>
      )}
      {kind === "unconverged" && result.severity && (
        <p className="reverse-detail__sev">
          <Num figure={result.severity} size="large" />
          {result.severity.note && <span className="reverse-detail__sevlabel">{result.severity.note}</span>}
        </p>
      )}
      {kind === "negligible" && result.negligibleSeverity && (
        <p className="reverse-detail__sev">
          <Num figure={result.negligibleSeverity} size="large" />
          <span className="reverse-detail__sevlabel">severity of a negligible failure, below one US dollar; no economically significant failure is stated</span>
        </p>
      )}
      {(kind === "severity" || kind === "unconverged") && <Shock result={result} />}
      {kind === "flat" && <p className="mb-small">{outcomeLong(meta, "flat_path_failure")}.</p>}
      {kind === "none-found" && (
        <p className="mb-small">
          No failing shock found up to a severity of <Num figure={data.domain.radius} />. {data.statements.noFailure}
        </p>
      )}
      {kind === "negligible" && <p className="mb-small">{data.statements.negligible}</p>}
      {result.method && (
        <p className="mb-small">{meta.labels.searchMethods.find((m) => m.key === result.method?.key)?.long ?? result.method.label}.</p>
      )}
      {result.earlier && (
        <p className="mb-small reverse-detail__earlier">
          An earlier directional search at this point found: {result.earlier.outcome.label}
          {result.earlier.economicSeverity && (
            <>
              , severity <Num figure={result.earlier.economicSeverity} />
            </>
          )}
          .
        </p>
      )}
    </div>
  );
}

function Below({ result }: { result: SearchResult }) {
  const b = result.binding;
  if (!b) return null;
  return (
    <div className="reverse-detail__below">
      <p className="reverse-detail__missed">
        {b.obligation.label} to {b.counterparty.label}
      </p>
      <dl className="reverse-detail__moves">
        <div>
          <dt>Business day missed</dt>
          <dd>
            <Num figure={b.day} bare />
          </dd>
        </div>
        {b.unmet && (
          <div>
            <dt>Unmet at the deadline</dt>
            <dd>
              <Num figure={b.unmet} digits={usdDigits(b.unmet.value)} />
            </dd>
          </div>
        )}
      </dl>
    </div>
  );
}

export function PointDetail({ data, meta, point, policy, ramp, onFollow }: Props) {
  const result = resultAt(point, policy);
  const kind = kindOf(result?.outcome.key);
  const crossed = kind === "severity" || kind === "flat" || kind === "negligible" || kind === "unconverged";
  const other = data.frontier.policies.filter((p) => p.key !== POLICY_KEY[policy]);
  const otherSlug = (key: string) => POLICIES.find((p) => POLICY_KEY[p.value] === key)?.value;
  return (
    <section className="reverse-detail" aria-labelledby="reverse-detail-h">
      <h3 id="reverse-detail-h" className="reverse-detail__h">
        {point.named ? `Selected point: ${point.named.label}` : "Selected funding point"}
      </h3>
      <dl className="reverse-detail__terms">
        {termsOf(data, point).map((t) => (
          <div key={t.key}>
            <dt>{t.term}</dt>
            <dd {...(t.figure ? sourceAttrs(t.figure) : {})}>{t.level}</dd>
          </div>
        ))}
      </dl>
      {!result ? (
        <p className="reverse-detail__above">{KIND_LABEL["not-computed"]}</p>
      ) : (
        <>
          <Above data={data} meta={meta} result={result} ramp={ramp} />
          <div className={`reverse-detail__line${crossed ? " is-crossed" : ""}`}>
            <span>{crossed ? "Payment line crossed" : "Payment line not crossed within the searched range"}</span>
          </div>
          {result.binding ? (
            <Below result={result} />
          ) : (
            <div className={`reverse-detail__below${crossed ? "" : " reverse-detail__below--clear"}`}>
              <p className="mb-small">
                {crossed
                  ? "Negligible failure: a missed contractual payment below one US dollar."
                  : `No missed payment found at this point under the ${policyLabel(policy)} policy.`}
              </p>
            </div>
          )}
          {result.replay && (
            <button type="button" className="mb-button mb-press reverse-detail__follow" onClick={() => onFollow(result.replay!.key)}>
              Follow this failure day by day
            </button>
          )}
        </>
      )}
      {other.map((o) => {
        const r = point.results[o.key];
        const slug = otherSlug(o.key);
        if (!r || !slug) return null;
        const kind = kindOf(r.outcome.key);
        return (
          <p key={o.key} className="reverse-detail__other">
            <span className="reverse-detail__otherlabel">Same point, {o.label} policy</span>
            <span className="reverse-detail__otherval">
              <Mark kind={kind} ramp={ramp} figure={kind === "severity" ? r.severity : undefined} />
              {kind === "severity" && r.severity?.value != null ? (
                <>
                  {r.outcome.label}, severity <Num figure={r.severity} />
                </>
              ) : (
                r.outcome.label
              )}
            </span>
          </p>
        );
      })}
    </section>
  );
}

