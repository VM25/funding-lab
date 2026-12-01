/*
  Wrong-way risk: the dependence measure by dependence setting, on the fund's own book and on
  the mirror book that serves as control, after and before collateral, for one dealer and one
  close-out period at a time. Stated as measured.
*/
import { useId, useState } from "react";
import type { CounterpartyData } from "../../data/counterparty";
import type { Figure } from "../../data/core";
import { SmallMultiples } from "../../charts";
import { DataTable, Num, Segmented, formatValue } from "../../ui";
import { SettingChart, type SettingSeries } from "./SettingChart";
import { settingValue, useSwapClass } from "./figures";

const xLabelOf = (label: string) => label.replace(/^Dependence setting\s*/, "");

export function WrongWaySection({ data }: { data: CounterpartyData }) {
  const uid = useId();
  const dep = data.dependence;
  const periods = dep.closeOutPeriods;
  const dealerOptions = Array.from(new Map(dep.rows.filter((r) => r.dealer.key !== "aggregate").map((r) => [r.dealer.key, r.dealer.label])).entries()).map(([value, label]) => ({ value, label }));
  const [periodKey, setPeriodKey] = useState<string>(periods[periods.length - 1]?.key ?? "");
  const [dealerKey, setDealerKey] = useState<string>(dealerOptions[0]?.value ?? "");
  const pi = Math.max(0, periods.findIndex((p) => p.key === periodKey));
  const period = periods[pi];
  const swap = useSwapClass(`${dealerKey}-${periodKey}`);

  const rowsFor = (book: string, basis: string) => dep.rows.filter((r) => r.book.key === book && r.dealer.key === dealerKey && r.basis.key === basis);
  const bases = Array.from(new Map(dep.rows.map((r) => [r.basis.key, r.basis.label])).entries());
  const yMax = Math.max(1.2, ...dep.rows.filter((r) => r.dealer.key === dealerKey).flatMap((r) => r.byCloseOut.map((f) => f.upper ?? f.value ?? 0)));

  // The reading at the most positive setting on the fund's book, built from the figures.
  const fundBook = dep.books[0];
  const settings = Array.from(new Set(dep.rows.map((r) => r.setting.key))).sort((a, b) => settingValue(a) - settingValue(b));
  const top = settings[settings.length - 1];
  const pick = (book: string | undefined, basis: string): Figure | undefined =>
    dep.rows.find((r) => r.book.key === book && r.dealer.key === dealerKey && r.basis.key === basis && r.setting.key === top)?.byCloseOut[pi];
  const afterTop = pick(fundBook?.key, "collateralised");
  const beforeTop = pick(fundBook?.key, "uncollateralised");
  const topLabel = dep.rows.find((r) => r.setting.key === top)?.setting.label ?? "";

  return (
    <section className="counterparty__section" aria-labelledby={`${uid}-h`}>
      <h2 id={`${uid}-h`} className="mb-h2">
        Is exposure higher when a dealer defaults?
      </h2>
      <p className="mb-lede counterparty__lede">{data.notes.dependence}</p>

      <div className="counterparty__controls">
        <Segmented legend="Dealer" name={`${uid}-dealer`} value={dealerKey} options={dealerOptions} onChange={setDealerKey} />
        <Segmented
          legend="Close-out period"
          name={`${uid}-period`}
          value={periodKey}
          options={periods.map((p) => ({ value: p.key, label: p.label }))}
          onChange={setPeriodKey}
        />
      </div>

      <div className={swap} key={`${dealerKey}-${periodKey}`} data-motion="move">
        {afterTop && beforeTop && fundBook && (
          <div className="counterparty__ww-answer">
            <p className="counterparty__label">
              {fundBook.label}, {topLabel.toLowerCase()}, {period?.label.toLowerCase()}
            </p>
            <div className="counterparty__ww-figs">
              <p>
                <span className="counterparty__ww-tag">After collateral</span>
                <Num figure={afterTop} size="large" digits={2} interval />
              </p>
              <p>
                <span className="counterparty__ww-tag">Before collateral</span>
                <Num figure={beforeTop} size="large" digits={2} interval />
              </p>
            </div>
            <p className="mb-small counterparty__weak">{data.notes.weak}</p>
          </div>
        )}

        <SmallMultiples
          label="Dependence measure by book"
          minWidth={480}
          items={dep.books.map((book) => {
            const series: SettingSeries[] = bases.map(([key, label], bi) => ({
              key,
              label,
              dash: bi === 0 ? "none" : "6 4",
              marker: bi === 0 ? "square" : "ring",
              points: rowsFor(book.key, key).flatMap((r) => {
                const f = r.byCloseOut[pi];
                return f ? [{ x: settingValue(r.setting.key), xLabel: xLabelOf(r.setting.label), figure: f }] : [];
              }),
            }));
            const tableRows = settings.map((s) => {
              const after = rowsFor(book.key, "collateralised").find((r) => r.setting.key === s);
              const before = rowsFor(book.key, "uncollateralised").find((r) => r.setting.key === s);
              return {
                key: s,
                setting: after?.setting.label ?? before?.setting.label ?? "",
                after: after?.byCloseOut[pi],
                before: before?.byCloseOut[pi],
              };
            });
            return {
              key: book.key,
              content: (
                <SettingChart
                  title={book.label}
                  reading="The dependence measure at each dependence setting, after and before collateral, with 95% intervals; the dotted line marks no wrong-way effect."
                  series={series}
                  yLabel="Dependence measure, ratio"
                  yMax={yMax}
                  yFormat={(v) => formatValue(v, "ratio", { digits: 1 })}
                  reference={{ y: 1, label: "No wrong-way effect" }}
                  table={
                    <DataTable
                      caption={`${book.label}, dependence measure, ${period?.label.toLowerCase() ?? ""}`}
                      hideCaption
                      rowKey="key"
                      columns={[
                        { key: "setting", header: "Dependence setting" },
                        { key: "after", header: "After collateral", align: "right", num: { interval: true, count: true, digits: 3 } },
                        { key: "before", header: "Before collateral", align: "right", num: { interval: true, digits: 3 } },
                      ]}
                      rows={tableRows}
                      note={`Measured at the ${dep.preset.label.toLowerCase()}, ${dep.law.label.toLowerCase()}.`}
                    />
                  }
                />
              ),
            };
          })}
        />
      </div>
    </section>
  );
}
