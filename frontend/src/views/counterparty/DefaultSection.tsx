/*
  How likely a dealer default is, and the expected credit loss it would bring, for one default
  intensity setting at a time. Default probabilities sampled per dealer carry exact 95%
  intervals and counts; expected credit losses carry the range across calibration sets.
*/
import { useId, useState } from "react";
import type { CounterpartyData } from "../../data/counterparty";
import { IntervalDotPlot, SmallMultiples } from "../../charts";
import { DataTable, Notice, Num, Segmented, formatValue } from "../../ui";
import { SettingChart, type SettingSeries } from "./SettingChart";
import { settingValue, shortSetting, usdDigits, useSwapClass } from "./figures";

const xLabelOf = (label: string) => label.replace(/^Dependence setting\s*/, "");

export function DefaultSection({ data }: { data: CounterpartyData }) {
  const uid = useId();
  const presets = data.defaultModel.presets;
  const [presetKey, setPresetKey] = useState<string>(presets.find((p) => p.key === "medium")?.key ?? presets[0]?.key ?? "");
  const preset = presets.find((p) => p.key === presetKey) ?? presets[0];
  const dealers = data.dealers;
  const swap = useSwapClass(presetKey);

  if (!preset) return null;

  const sampled = data.defaultsSampled.filter((r) => r.preset.key === preset.key);
  const losses = data.creditLosses.filter((r) => r.preset.key === preset.key);
  const sampledMax = Math.max(0, ...sampled.flatMap((r) => r.byDealer.map((f) => f.upper ?? f.value ?? 0)));
  const lossMax = Math.max(0, ...losses.flatMap((r) => r.byDealer.flatMap((b) => [b.before.upper ?? b.before.value ?? 0, b.after.upper ?? b.after.value ?? 0])));
  const lossDigits = usdDigits(lossMax / 10);

  return (
    <div className="counterparty__band-body">
      <h2 id={`${uid}-h`} className="mb-h2">
        How likely is a dealer default?
      </h2>
      <p className="mb-lede counterparty__lede">{data.defaultModel.description}</p>

      <div className="counterparty__controls">
        <Segmented
          legend="Default intensity"
          name={`${uid}-preset`}
          value={preset.key}
          options={presets.map((p) => ({ value: p.key, label: p.label }))}
          onChange={setPresetKey}
        />
      </div>

      <div className={`counterparty__pd ${swap}`} key={preset.key} data-motion="move">
        <div className="counterparty__pd-main">
          <p className="counterparty__label">Probability that a dealer defaults within the horizon</p>
          <Num figure={preset.horizonDefaultProbability} size="large" />
          <p className="mb-small">
            {preset.comparison} Yearly intensity <Num figure={preset.annualIntensity} />.
          </p>
        </div>
        <p className="mb-small counterparty__pd-note">{data.defaultModel.dependence}</p>
      </div>

      <SmallMultiples
        label="Defaults sampled by dealer"
        minWidth={520}
        items={dealers.map((d, i) => ({
          key: d.key,
          content: (
            <IntervalDotPlot
              title={`${d.label}: share of trials with a default`}
              reading="Each row is a dependence setting; the marker is the share of trials in which the dealer defaulted within the horizon, with its exact 95% interval."
              xLabel="Share of trials with a default, %"
              xMax={sampledMax}
              rows={sampled.map((r) => ({
                key: `${r.key}-${d.key}`,
                label: shortSetting(r.setting.label),
                figure: r.byDealer[i] ?? { value: null, unit: "share", status: "not_computed", source: { file: "", field: "" } },
              }))}
            />
          ),
        }))}
      />

      <h3 className="mb-h3 counterparty__sub">Expected credit loss over the horizon</h3>
      <p className="mb-small counterparty__basis">{data.notes.creditLoss}</p>
      <SmallMultiples
        label="Expected credit loss by dealer"
        minWidth={480}
        items={dealers.map((d, i) => {
          const series: SettingSeries[] = [
            {
              key: "after",
              label: "After collateral",
              dash: "none",
              marker: "square",
              points: losses.flatMap((r) => {
                const f = r.byDealer[i]?.after;
                return f ? [{ x: settingValue(r.setting.key), xLabel: xLabelOf(r.setting.label), figure: f }] : [];
              }),
            },
            {
              key: "before",
              label: "Before collateral",
              dash: "6 4",
              marker: "ring",
              points: losses.flatMap((r) => {
                const f = r.byDealer[i]?.before;
                return f ? [{ x: settingValue(r.setting.key), xLabel: xLabelOf(r.setting.label), figure: f }] : [];
              }),
            },
          ];
          const rows = losses.map((r) => ({
            key: r.key,
            setting: r.setting.label,
            after: r.byDealer[i]?.after,
            before: r.byDealer[i]?.before,
          }));
          return {
            key: d.key,
            content: (
              <SettingChart
                title={`${d.label}: expected credit loss`}
                reading="Expected credit loss over the horizon at each dependence setting, after and before collateral; whiskers show the range across calibration sets."
                series={series}
                yLabel="USD millions"
                yMax={lossMax}
                yFormat={(v) => formatValue(v, "usd_m", { bare: true, digits: v === 0 ? 0 : lossDigits })}
                intervalLabel="range across calibration sets"
                table={
                  <DataTable
                    caption={`${d.label}, expected credit loss by dependence setting`}
                    hideCaption
                    rowKey="key"
                    columns={[
                      { key: "setting", header: "Dependence setting" },
                      {
                        key: "after",
                        header: "After collateral",
                        align: "right",
                        render: (row) =>
                          row.after ? <Num figure={row.after} digits={usdDigits(row.after.value)} interval intervalLabel="range across calibration sets" /> : null,
                      },
                      {
                        key: "before",
                        header: "Before collateral",
                        align: "right",
                        render: (row) =>
                          row.before ? <Num figure={row.before} digits={usdDigits(row.before.value)} interval intervalLabel="range across calibration sets" /> : null,
                      },
                    ]}
                    rows={rows}
                  />
                }
              />
            ),
          };
        })}
      />
      <Notice title="Limit">
        Default intensities are set, not observed for any dealer. Credit losses cover the fund's book only, with no further market move at the default.
      </Notice>
    </div>
  );
}
