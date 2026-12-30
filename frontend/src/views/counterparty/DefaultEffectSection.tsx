/*
  The effect on the fund's cash of a forced default of Dealer A: the share of trials with a
  missed payment and the mean lowest headroom, without and with the default, for the shared
  conditions and a dependence setting; the same pair across every computed market and lender
  behaviour; then the close-out of the defaulted dealer: timing, collateral trapped there and
  cash payable, each with the trials it covers.
*/
import { useState } from "react";
import { SelectionBar, isAvailable, useSelection, type Selection } from "../../app/selection";
import type { CloseOutFigure, CounterpartyData, DefaultEffect } from "../../data/counterparty";
import type { Figure } from "../../data/core";
import { ChartNum, Dumbbell, crossesZero, rangeText } from "../../charts";
import { DataTable, Disclosure, Metric, Note, Num, Section, Switch, Unavailable, sourceAttrs } from "../../ui";
import { shareDigits } from "../../ui/format";
import { effectMatches, fundingSlug, marketSlug, settingShort, trueMinus, unique } from "./figures";
import { joinHyphens, keepHyphens } from "./keep";

/* Two spaces each side keep the two direct labels apart when both values almost coincide. The
   chart keeps them (white-space: pre in counterparty.css); the readout and the exact figures
   collapse them, so no line there starts indented. */
const WITHOUT = "  Without  ";
const WITH = "  With  ";

/* The published close-out note names its third group in engine terms; the page uses the words of
   the coverage line under each close-out figure ("could not be valued"). */
const closeOutNote = (note: string) => note.replace(/\bexcluded after a calculation error\b/, "that could not be valued");

function Coverage({ figure }: { figure: CloseOutFigure }) {
  return (
    <>
      Covers <Num figure={figure.trialCount} /> trials; not defined on <Num figure={figure.notDefined} />; could not be valued{" "}
      <span className="counterparty-keep">
        on <Num figure={figure.computational} />.
      </span>
    </>
  );
}

function Change({ figure, label, worse }: { figure: Figure; label: string; worse: "positive" | "negative" }) {
  const v = figure.status === "computed" ? figure.value : null;
  const flat = crossesZero(figure);
  const bad = v !== null && !flat && (worse === "positive" ? v > 0 : v < 0);
  return (
    <p className={["counterparty-change", bad ? "is-worse" : ""].filter(Boolean).join(" ")}>
      <span className="counterparty-change__label">{label}</span>
      <ChartNum figure={figure} className="counterparty-change__value" />
      {figure.lower !== undefined && figure.upper !== undefined && (
        <span className="counterparty-change__ci" {...sourceAttrs(figure, "interval")}>
          95% interval <span className="mb-figure">{rangeText(figure)}</span>
          {flat ? ", not distinguishable from no change" : ""}
        </span>
      )}
    </p>
  );
}

export function DefaultEffectSection({ data }: { data: CounterpartyData }) {
  const { selection, setSelection } = useSelection();
  const effects = data.defaultEffects;
  const settings = Array.from(new Map(effects.map((e) => [e.setting.key, e.setting.label])).entries());
  const [settingKey, setSettingKey] = useState(settings[0]?.[0] ?? "");
  const availability = (c: Selection) => effects.some((e) => effectMatches(e, c));
  const available = isAvailable(selection, availability);
  const effect = effects.find((e) => effectMatches(e, selection) && e.setting.key === settingKey);
  const dealer = effects[0]?.dealer.label ?? "";

  // The same comparison across every computed market and lender behaviour, for this fund, policy and setting.
  const peers = effects.filter(
    (e) => e.setting.key === settingKey && e.policy.key === effect?.policy.key && e.fund.key === effect?.fund.key,
  );
  const peerLabel = (e: DefaultEffect) => `${e.market.label}, ${e.funding.label.toLowerCase()}`;
  const choosePeer = (key: string) => {
    const e = peers.find((p) => p.key === key);
    if (e) setSelection({ market: marketSlug(e) as Selection["market"], funding: fundingSlug(e) as Selection["funding"] });
  };

  const scope = [
    unique(effects.map((e) => e.fund.label)).join(", "),
    unique(effects.map((e) => e.market.label)).join(" or "),
    unique(effects.map((e) => e.funding.label)).join(" or "),
    unique(effects.map((e) => e.policy.label)).join(" or "),
  ].join("; ");
  // The two headline shares read at one precision: the finer of the two source precisions.
  const leadDigits = effect
    ? Math.max(...[effect.failureWithout, effect.failureWith].map((f) => (f.unit === "share" && f.value !== null ? shareDigits(f.value) : 0)))
    : undefined;
  const weightNote = effect ? [effect.failureWithout, effect.failureWith].find((f) => f.status === "computed" && f.note)?.note : undefined;

  return (
    <Section id="default-effect" layout="stack" title="Does a dealer default cause a missed payment?" reading={data.notes.forcedDefault}>
      <div className="counterparty-effect">
        <div className="counterparty-effect__controls">
          <SelectionBar availability={availability} dims={["fund", "funding", "market", "policy"]} label="Conditions" />
          <Switch
            legend="Dependence setting"
            value={settingKey}
            options={settings.map(([value, label]) => ({ value, label: settingShort(label) }))}
            onChange={setSettingKey}
          />
        </div>

        {available && effect ? (
          <>
            <div className="counterparty-effect__lead">
              <Metric label={`Missed payment, ${dealer} performs`} figure={effect.failureWithout} tally={1000} digits={leadDigits} />
              <Metric label={`Missed payment, ${dealer} defaults`} figure={effect.failureWith} tally={1000} digits={leadDigits} />
              <div className="counterparty-effect__changes">
                <Change figure={effect.failureChange} label="Change in missed payments with the default" worse="positive" />
                <Change figure={effect.headroomChange} label="Change in mean lowest headroom" worse="negative" />
                {weightNote && <Note lead="Weighted">{weightNote}</Note>}
              </div>
            </div>

            <div className="counterparty-pair">
              <Dumbbell
                title="Missed payments without and with the default"
                reading="Each computed market and lender behaviour; a press on a row moves the conditions there."
                rows={peers.map((e) => ({ key: e.key, label: peerLabel(e), a: e.failureWithout, b: e.failureWith, change: e.failureChange }))}
                aLabel={WITHOUT}
                bLabel={WITH}
                worse="higher"
                digits={leadDigits}
                axisTitle="Trials with a missed payment, %"
                selectedKey={effect.key}
                onSelect={choosePeer}
              />
              <Dumbbell
                title="Mean lowest headroom without and with the default"
                reading="Headroom is free cash less overdue payments; the lowest value over the 30 days, averaged across trials."
                rows={peers.map((e) => ({ key: e.key, label: peerLabel(e), a: e.headroomWithout, b: e.headroomWith, change: e.headroomChange }))}
                aLabel={WITHOUT}
                bLabel={WITH}
                worse="lower"
                axisTitle="Mean lowest headroom, USD millions"
                selectedKey={effect.key}
                onSelect={choosePeer}
              />
            </div>

            <div className="counterparty-closeout">
              <h3 className="counterparty-closeout__title">Close-out of {dealer}</h3>
              <p className="counterparty-closeout__how">{data.defaultModel.closeOut}</p>
              <div className="counterparty-closeout__figures">
                <Metric
                  label="Close-out settles within the 30 days"
                  figure={effect.closeOutInHorizon}
                  tone="plain"
                  note={<Coverage figure={effect.closeOutInHorizon} />}
                />
                <Metric
                  label={`Fund collateral held by ${dealer}, mean`}
                  figure={effect.trappedCollateral}
                  tone="plain"
                  gloss="Trapped at the defaulted dealer until close-out"
                  note={<Coverage figure={effect.trappedCollateral} />}
                />
                <Metric
                  label={keepHyphens("Cash the fund pays at close-out, mean")}
                  figure={effect.cashPayable}
                  tone="plain"
                  gloss="Paid in full the next business day"
                  note={<Coverage figure={effect.cashPayable} />}
                />
              </div>
              <Note lead="Liquidity, not solvency">{data.notes.solvency}</Note>
            </div>
          </>
        ) : (
          <Unavailable height={260}>Modelled only for: {scope}. Nothing is estimated or filled in for other conditions.</Unavailable>
        )}

        <Disclosure summary="Every forced-default comparison">
          <DataTable
            caption={`Forced default of ${dealer}: missed payments and headroom`}
            hideCaption
            rowKey="key"
            current={effect?.key}
            columns={[
              { key: "label", header: "Market, lender behaviour, policy, setting" },
              { key: "failureWithout", header: "Without default", align: "right", num: { count: true } },
              { key: "failureWith", header: "With default", align: "right", num: { count: true } },
              { key: "failureChange", header: "Change", align: "right", render: (r) => <ChartNum figure={r.failureChange} interval /> },
              { key: "headroomWithout", header: "Headroom without", align: "right" },
              { key: "headroomWith", header: "Headroom with", align: "right" },
              { key: "headroomChange", header: "Headroom change", align: "right", num: { interval: true, signed: true } },
              { key: "trials", header: "Trials", align: "right" },
            ]}
            rows={effects.map((e) => ({ ...e, label: trueMinus(e.label) }))}
            note={joinHyphens(
              `${effects[0]?.fund.label ?? ""}. Share of trials with a missed payment within 30 business days; change in percentage points. Headroom in USD millions. ${closeOutNote(data.notes.closeOut)}`,
            )}
          />
        </Disclosure>
      </div>
    </Section>
  );
}
