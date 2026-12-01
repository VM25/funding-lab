/*
  The liquidity effect on the fund of a forced default of one dealer: failure incidence and
  mean minimum headroom with and without the default, close-out timing, collateral trapped at
  the defaulted dealer and cash payable at close-out, each with the trials it covers.
  Uses the shared selection (fund, funding, market, policy) plus a local dependence setting.
*/
import { useId, useState } from "react";
import { SelectionBar, isAvailable, useSelection, type Selection } from "../../app/selection";
import type { CloseOutFigure, CounterpartyData, DefaultEffect } from "../../data/counterparty";
import { DataTable, Disclosure, HeadroomLine, Notice, Num, Segmented, Statement, Unavailable } from "../../ui";
import { ChangeNum, SignedUsd, useSwapClass } from "./figures";

const FUND_SLUG: Record<string, string> = { "lev14-cash10": "reference" };
const MARKET_SLUG: Record<string, string> = { full: "full-sample", rate_stressed: "rate-stressed", equity_stressed: "equity-stressed" };
const slug = (key: string) => key.replace(/_/g, "-");

const matches = (e: DefaultEffect, s: Selection) =>
  (FUND_SLUG[e.fund.key] ?? e.fund.key) === s.fund &&
  (MARKET_SLUG[e.market.key] ?? slug(e.market.key)) === s.market &&
  slug(e.funding.key) === s.funding &&
  slug(e.policy.key) === s.policy;

const unique = (xs: string[]) => Array.from(new Set(xs));

function Coverage({ figure }: { figure: CloseOutFigure }) {
  return (
    <span className="counterparty__coverage">
      Covers <Num figure={{ ...figure, value: figure.trials ?? null, unit: "count", lower: undefined, upper: undefined, source: { ...figure.source, field: `${figure.source.field} trials` } }} /> trials; not defined on{" "}
      <Num figure={figure.notDefined} />; excluded after a calculation error <Num figure={figure.computational} />.
    </span>
  );
}

function Arm({ label, figure }: { label: string; figure: DefaultEffect["failureWith"] }) {
  return (
    <div className="counterparty__arm">
      <p className="counterparty__ww-tag">{label}</p>
      <Num figure={figure} size="large" count />
    </div>
  );
}

export function DefaultEffectSection({ data }: { data: CounterpartyData }) {
  const uid = useId();
  const { selection } = useSelection();
  const effects = data.defaultEffects;
  const settings = Array.from(new Map(effects.map((e) => [e.setting.key, e.setting.label])).entries());
  const [settingKey, setSettingKey] = useState<string>(settings[0]?.[0] ?? "");
  const availability = (c: Selection) => effects.some((e) => matches(e, c));
  const available = isAvailable(selection, availability);
  const effect = effects.find((e) => matches(e, selection) && e.setting.key === settingKey);
  const dealer = effects[0]?.dealer.label ?? "";
  const swap = useSwapClass(effect?.key ?? "none");

  const scope = [
    unique(effects.map((e) => e.fund.label)).join(", "),
    unique(effects.map((e) => e.market.label)).join(" or "),
    unique(effects.map((e) => e.funding.label)).join(" or "),
    unique(effects.map((e) => e.policy.label)).join(" or "),
  ].join("; ");

  const weightNote = effect ? [effect.failureWithout, effect.failureWith].find((f) => f.status === "computed" && f.note)?.note : undefined;
  const bothNone = effect && effect.failureWith.status === "no_failure_observed" && effect.failureWithout.status === "no_failure_observed";

  return (
    <>
      <Statement
        level={2}
        question="Does a dealer default cause a missed payment?"
        controls={
          <div className="counterparty__controls counterparty__controls--tight">
            <SelectionBar availability={availability} dims={["fund", "funding", "market", "policy"]} label="Forced default selection" />
            <Segmented
              legend="Dependence setting"
              name={`${uid}-setting`}
              value={settingKey}
              options={settings.map(([value, label]) => ({ value, label }))}
              onChange={setSettingKey}
            />
          </div>
        }
        answer={
          available && effect ? (
            <div className={`counterparty__arms ${swap}`} key={effect.key} data-motion="move">
              <Arm label={`Without a default of ${dealer}`} figure={effect.failureWithout} />
              <Arm label={`With a default of ${dealer}`} figure={effect.failureWith} />
            </div>
          ) : (
            <Unavailable>Modelled only for: {scope}. Nothing is estimated or filled in for other combinations.</Unavailable>
          )
        }
        caption={
          available && effect ? (
            bothNone ? (
              <>Share of trials with a missed payment within the horizon. No failure observed in either case.</>
            ) : (
              <>
                Share of trials with a missed payment within the horizon. Change with the default: <ChangeNum figure={effect.failureChange} />.
              </>
            )
          ) : undefined
        }
      >
        <p className="mb-small">
          {data.notes.forcedDefault} {data.notes.solvency}
        </p>
      </Statement>

      {available && effect && (
        <>
          {weightNote && <Notice title="Weighted">{weightNote}</Notice>}
          <HeadroomLine
            label="Payment line"
            aboveLabel="Headroom with and without the default"
            belowLabel="Close-out of the defaulted dealer"
            above={
              <div className="counterparty__hl counterparty__hl--above" key={`${effect.key}-a`}>
                <h3 className="counterparty__minor">Mean minimum headroom over the horizon</h3>
                <dl className="counterparty__stats counterparty__stats--wide">
                  <div>
                    <dt>Without the default</dt>
                    <dd>
                      <Num figure={effect.headroomWithout} size="large" />
                    </dd>
                  </div>
                  <div>
                    <dt>With the default</dt>
                    <dd>
                      <Num figure={effect.headroomWith} size="large" />
                    </dd>
                  </div>
                  <div>
                    <dt>Change with the default</dt>
                    <dd>
                      <SignedUsd figure={effect.headroomChange} />
                    </dd>
                  </div>
                </dl>
              </div>
            }
            below={
              <div className="counterparty__hl" key={`${effect.key}-b`}>
                <h3 className="counterparty__minor">Close-out of {dealer}</h3>
                <dl className="counterparty__closeout">
                  <div>
                    <dt>Close-out settles within the horizon</dt>
                    <dd>
                      <Num figure={effect.closeOutInHorizon} size="large" count interval />
                      <Coverage figure={effect.closeOutInHorizon} />
                    </dd>
                  </div>
                  <div>
                    <dt>Fund collateral held by the defaulted dealer, mean</dt>
                    <dd>
                      <Num figure={effect.trappedCollateral} size="large" interval />
                      <Coverage figure={effect.trappedCollateral} />
                    </dd>
                  </div>
                  <div>
                    <dt>Cash the fund pays at close-out, mean</dt>
                    <dd>
                      <Num figure={effect.cashPayable} size="large" interval />
                      <Coverage figure={effect.cashPayable} />
                    </dd>
                  </div>
                </dl>
                <p className="mb-small counterparty__closeout-note">
                  {data.defaultModel.closeOut} {data.notes.closeOut}
                </p>
              </div>
            }
          />
        </>
      )}

      <div className="counterparty__section counterparty__section--flush">
        <Disclosure summary="Every forced-default comparison">
          <DataTable
            caption={`Forced default of ${dealer}: failure incidence and headroom, ${effects[0]?.fund.label ?? ""}`}
            rowKey="key"
            columns={[
              { key: "label", header: "Market, funding, policy, setting" },
              { key: "failureWithout", header: "Without default", align: "right", num: { count: true } },
              { key: "failureWith", header: "With default", align: "right", num: { count: true } },
              { key: "failureChange", header: "Change", align: "right", render: (r) => <ChangeNum figure={r.failureChange} /> },
              { key: "headroomChange", header: "Headroom change", align: "right", render: (r) => <SignedUsd figure={r.headroomChange} /> },
              {
                key: "trials",
                header: "Trials",
                align: "right",
              },
            ]}
            rows={effects}
            note="Share of trials with a missed payment within the horizon; change in percentage points with its 95% interval. Headroom in USD millions."
          />
        </Disclosure>
      </div>
    </>
  );
}
