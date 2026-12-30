/*
  Wrong-way risk: is exposure higher on the days a dealer defaults? The dependence measure by
  dependence setting and close-out period, on the fund's own book against the mirror book that
  serves as control, after and before collateral. A full-width pair of charts under one set of
  controls; the selected setting is read out in plain words. Stated as measured.
*/
import { useState } from "react";
import type { CounterpartyData } from "../../data/counterparty";
import type { Figure } from "../../data/core";
import { Comparison, Metric, Note, Section, Switch, formatValue } from "../../ui";
import { SettingChart, type SettingSeries } from "./SettingChart";
import { settingShort, settingValue, trueMinus, unique } from "./figures";
import { joinHyphens } from "./keep";

function reading(f: Figure | undefined): string | undefined {
  if (!f || f.status !== "computed" || f.value === null) return undefined;
  if (f.lower !== undefined && f.upper !== undefined) {
    if (f.lower <= 1 && f.upper >= 1) return "Not distinguishable from no wrong-way effect";
    if (f.upper < 1) return "Exposure tends to be lower when the dealer defaults";
    return "Exposure tends to be higher when the dealer defaults";
  }
  return f.value > 1 ? "Exposure tends to be higher when the dealer defaults" : "Exposure tends to be lower when the dealer defaults";
}

export function WrongWaySection({ data }: { data: CounterpartyData }) {
  const dep = data.dependence;
  const periods = dep.closeOutPeriods;
  const dealerOptions = Array.from(new Map(dep.rows.filter((r) => r.dealer.key !== "aggregate").map((r) => [r.dealer.key, r.dealer.label])).entries()).map(
    ([value, label]) => ({ value, label }),
  );
  const settingKeys = unique(dep.rows.map((r) => r.setting.key)).sort((a, b) => settingValue(a) - settingValue(b));
  const settings = settingKeys.map((k) => ({ key: k, label: trueMinus(dep.rows.find((r) => r.setting.key === k)?.setting.label ?? k) }));

  const [dealerKey, setDealerKey] = useState(dealerOptions[0]?.value ?? "");
  const [periodKey, setPeriodKey] = useState(periods[periods.length - 1]?.key ?? "");
  const [settingKey, setSettingKey] = useState(settingKeys[settingKeys.length - 1] ?? "");
  const pi = Math.max(0, periods.findIndex((p) => p.key === periodKey));
  const period = periods[pi];

  const fig = (book: string, basis: string, setting: string) =>
    dep.rows.find((r) => r.book.key === book && r.dealer.key === dealerKey && r.basis.key === basis && r.setting.key === setting)?.byCloseOut[pi];
  const fundBook = dep.books[0];
  const mirror = dep.books[1];
  const setting = settings.find((s) => s.key === settingKey);
  const fundAfter = fundBook ? fig(fundBook.key, "collateralised", settingKey) : undefined;
  const fundBefore = fundBook ? fig(fundBook.key, "uncollateralised", settingKey) : undefined;
  const mirrorAfter = mirror ? fig(mirror.key, "collateralised", settingKey) : undefined;
  const mirrorBefore = mirror ? fig(mirror.key, "uncollateralised", settingKey) : undefined;
  const bases = Array.from(new Map(dep.rows.map((r) => [r.basis.key, r.basis.label])).entries());
  const where = `${setting ? setting.label.toLowerCase() : ""}, ${period?.label.toLowerCase() ?? ""}`;

  return (
    <Section
      id="wrong-way"
      layout="wide"
      title="Is exposure higher when a dealer defaults?"
      reading={data.notes.dependence}
    >
      <div className="counterparty-ww">
        <div className="counterparty-ww__controls">
          <Switch legend="Dealer" value={dealerKey} options={dealerOptions} onChange={setDealerKey} />
          <Switch
            legend="Close-out period"
            value={periodKey}
            options={periods.map((p) => ({ value: p.key, label: p.label.replace(/ close-out period$/, "") }))}
            onChange={setPeriodKey}
          />
          <Switch
            legend="Dependence setting"
            value={settingKey}
            options={settings.map((s) => ({ value: s.key, label: settingShort(s.label) }))}
            onChange={setSettingKey}
            stack="never"
            className="counterparty-settings"
          />
        </div>

        <p className="counterparty-ww__where">
          At {where}
        </p>
        <div className="counterparty-ww__read" aria-live="polite">
          {fundAfter && (
            <Metric
              label="Fund's book, after collateral"
              figure={fundAfter}
              digits={2}
              tone="plain"
              gloss={reading(fundAfter)}
              compare={
                mirrorAfter && <Comparison title="Mirror book, for comparison" items={[{ label: "After collateral", figure: mirrorAfter, id: "m-after" }]} digits={2} />
              }
            />
          )}
          {fundBefore && (
            <Metric
              label="Fund's book, before collateral"
              figure={fundBefore}
              digits={2}
              tone="plain"
              gloss={reading(fundBefore)}
              compare={
                mirrorBefore && <Comparison title="Mirror book, for comparison" items={[{ label: "Before collateral", figure: mirrorBefore, id: "m-before" }]} digits={2} />
              }
            />
          )}
          <Note lead="Weak on the margined book">{data.notes.weak}</Note>
        </div>

        <div className="counterparty-pair">
          {dep.books.map((book) => {
            const series: SettingSeries[] = bases.map(([key, label], bi) => ({
              key,
              label,
              short: label.replace(/ collateral$/, ""),
              dash: bi === 0 ? "none" : "6 4",
              marker: bi === 0 ? "square" : "ring",
              points: Object.fromEntries(settingKeys.map((s) => [s, fig(book.key, key, s)])),
            }));
            return (
              <SettingChart
                key={book.key}
                title={book.label}
                reading={joinHyphens("Dependence measure at each setting with 95% intervals; the dotted rule at 1 marks no wrong-way effect.")}
                settings={settings}
                series={series}
                yTitle="Dependence measure, ratio"
                tick={(v) => formatValue(v, "ratio", { digits: 1 })}
                digits={2}
                reference={{ value: 1, label: "No wrong-way effect" }}
                selectedKey={settingKey}
                onSelect={setSettingKey}
                exact={{
                  caption: joinHyphens(`${book.label}, dependence measure, ${period?.label.toLowerCase() ?? ""}`),
                  columns: [
                    { key: "setting", header: "Dependence setting" },
                    { key: "after", header: "After collateral", align: "right", num: { interval: true, count: true, digits: 3 } },
                    { key: "before", header: "Before collateral", align: "right", num: { interval: true, digits: 3 } },
                  ],
                  rows: settings.map((s) => ({ setting: s.label, after: fig(book.key, "collateralised", s.key), before: fig(book.key, "uncollateralised", s.key) })),
                }}
              />
            );
          })}
        </div>
        <p className="counterparty-basis">
          Measured at the {dep.preset.label.toLowerCase()} with {dep.law.label.toLowerCase()}. The exact figures give the dealer defaults sampled behind each value.
        </p>
      </div>
    </Section>
  );
}
