/*
  How likely a dealer default is and what it would cost, for one default intensity at a time.
  Narrow column: the intensity control and the target probability of a default within the 30
  days as a countable field. Wide column: the share of trials in which each dealer defaulted at
  each dependence setting, with exact 95% intervals, then the expected credit loss per dealer
  after and before collateral, with the range across ten calibrations.
*/
import { useState } from "react";
import type { CounterpartyData } from "../../data/counterparty";
import { IntervalCompare } from "../../charts";
import { Metric, Note, Num, Section, Switch, formatValue } from "../../ui";
import { SettingChart, type SettingSeries } from "./SettingChart";
import { settingShort, trueMinus, usdDigits } from "./figures";

export function DefaultSection({ data }: { data: CounterpartyData }) {
  const presets = data.defaultModel.presets;
  const [presetKey, setPresetKey] = useState(presets.find((p) => p.key === "medium")?.key ?? presets[0]?.key ?? "");
  const [settingKey, setSettingKey] = useState("0");
  const preset = presets.find((p) => p.key === presetKey) ?? presets[0];
  if (!preset) return null;

  const sampled = data.defaultsSampled.filter((r) => r.preset.key === preset.key);
  const losses = data.creditLosses.filter((r) => r.preset.key === preset.key);
  const settings = losses.map((r) => ({ key: r.setting.key, label: trueMinus(r.setting.label) }));
  const lossMax = Math.max(0, ...losses.flatMap((r) => r.byDealer.flatMap((b) => [b.before.upper ?? b.before.value ?? 0, b.after.upper ?? b.after.value ?? 0])));
  const digits = usdDigits(lossMax / 10);
  const shortName = preset.label.replace(/ default intensity$/, "");

  return (
    <Section
      id="default"
      layout="aside"
      title="How likely a dealer default is"
      reading={data.defaultModel.description}
      side={
        <div className="counterparty-side">
          <Switch
            legend="Default intensity"
            value={preset.key}
            onChange={setPresetKey}
            options={presets.map((p) => ({ value: p.key, label: p.label.replace(/ default intensity$/, "") }))}
          />
          <Metric
            label="Target chance that a dealer defaults within 30 business days"
            figure={preset.horizonDefaultProbability}
            tone="plain"
            tally={1000}
            note={
              <>
                {preset.comparison} Yearly intensity <Num figure={preset.annualIntensity} />.
              </>
            }
          />
          <Note lead="Set, not observed">
            Intensities are synthetic and match no dealer. Losses cover the fund&apos;s book only, at a recovery of{" "}
            <Num figure={data.defaultModel.recoveryRate} />.
          </Note>
        </div>
      }
    >
      <div className="counterparty-default">
        <IntervalCompare
          title={`Defaults sampled, ${shortName.toLowerCase()} intensity`}
          reading="Share of trials in which each dealer defaulted within the 30 days, by dependence setting, against the target."
          rows={sampled.flatMap((r) =>
            data.dealers.map((d, i) => ({
              key: `${r.key}-${d.key}`,
              label: `${d.label}, setting ${settingShort(r.setting.label)}`,
              figure: r.byDealer[i] ?? { value: null, unit: "share" as const, status: "not_computed" as const, source: { file: "", field: "" } },
            })),
          )}
          reference={{ value: preset.horizonDefaultProbability.value ?? 0, label: "Target" }}
          axisTitle="Trials with a dealer default, %"
          note={data.defaultModel.dependence}
        />

        <div className="counterparty-pair">
          {data.dealers.map((d, i) => {
            const series: SettingSeries[] = [
              {
                key: "after",
                label: "After collateral",
                short: "After",
                dash: "none",
                marker: "square",
                points: Object.fromEntries(losses.map((r) => [r.setting.key, r.byDealer[i]?.after])),
              },
              {
                key: "before",
                label: "Before collateral",
                short: "Before",
                dash: "6 4",
                marker: "ring",
                points: Object.fromEntries(losses.map((r) => [r.setting.key, r.byDealer[i]?.before])),
              },
            ];
            return (
              <SettingChart
                key={d.key}
                title={`${d.label}: expected credit loss`}
                reading="Expected loss over 30 days at each dependence setting; whiskers span ten alternative calibrations."
                settings={settings}
                series={series}
                yTitle="USD millions"
                tick={(v) => formatValue(v, "usd_m", { bare: true, digits: v === 0 ? 0 : digits })}
                digits={Math.max(digits, usdDigits(lossMax / 100))}
                intervalLabel="range across ten calibrations"
                readoutInterval={false}
                selectedKey={settingKey}
                onSelect={setSettingKey}
                exact={{
                  caption: `${d.label}, expected credit loss by dependence setting, ${preset.label.toLowerCase()}`,
                  columns: [
                    { key: "setting", header: "Dependence setting" },
                    { key: "after", header: "After collateral", align: "right", num: { digits: usdDigits(lossMax / 100), interval: true } },
                    { key: "before", header: "Before collateral", align: "right", num: { digits: usdDigits(lossMax / 100), interval: true } },
                  ],
                  rows: losses.map((r) => ({ setting: trueMinus(r.setting.label), after: r.byDealer[i]?.after, before: r.byDealer[i]?.before })),
                }}
              />
            );
          })}
        </div>
        <p className="counterparty-basis">{data.notes.creditLoss}</p>
      </div>
    </Section>
  );
}
