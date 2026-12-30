/*
  The answer of the view: what the fund would lose if each dealer defaulted, day by day over the
  30 business days, Dealer A above the zero line and Dealer B below it on one scale, never netted.
  The measure (now or at close-out, after or before collateral, the close-out period) and the day
  are chosen here and shared with the dealer section below.
*/
import type { CounterpartyExposureData, ExposureProfile } from "../../data/counterparty-exposure";
import type { Labelled } from "../../data/stress";
import { ExposureFan } from "../../charts";
import { Scrubber, Switch, Unavailable } from "../../ui";
import { measureKey, type Basis, type Timing } from "./figures";

export type ExposureChoice = { timing: Timing; basis: Basis; period: string };

export function findProfile(data: CounterpartyExposureData, dealer: string, measure: string, period: string | null): ExposureProfile | undefined {
  return data.profiles.find(
    (p) => p.dealer.key === dealer && p.measure.key === measure && (period === null ? p.closeOutDays === null : String(p.closeOutDays?.value) === period),
  );
}

export function dealersOf(data: CounterpartyExposureData): Labelled[] {
  return data.dealers.filter((d) => d.key !== "aggregate");
}

type Props = {
  data: CounterpartyExposureData;
  periods: Labelled[];
  choice: ExposureChoice;
  onChoice: (next: ExposureChoice) => void;
  day: number;
  onDay: (day: number) => void;
};

export function ExposureAnswer({ data, periods, choice, onChoice, day, onDay }: Props) {
  const horizon = data.horizonDays.value ?? 30;
  const measure = measureKey(choice.timing, choice.basis);
  const period = choice.timing === "close_out" ? choice.period : null;
  const dealers = dealersOf(data);
  const profiles = dealers.map((d) => ({ dealer: d, profile: findProfile(data, d.key, measure, period) }));
  const complete = profiles.every((p) => p.profile);
  const measureLabel = data.measures.find((m) => m.key === measure)?.label ?? "";
  const periodLabel = periods.find((p) => p.key === choice.period)?.label.toLowerCase() ?? "";

  return (
    <div className="counterparty-answer">
      <div className="counterparty-answer__controls">
        <Switch
          legend="Measured"
          value={choice.timing}
          onChange={(v) => onChoice({ ...choice, timing: v as Timing })}
          options={[
            { value: "current", label: "Each day" },
            { value: "close_out", label: "At close-out" },
          ]}
        />
        <Switch
          legend="Collateral"
          value={choice.basis}
          onChange={(v) => onChoice({ ...choice, basis: v as Basis })}
          options={[
            { value: "after", label: "After" },
            { value: "before", label: "Before" },
          ]}
        />
        {choice.timing === "close_out" && (
          <Switch
            legend="Close-out period"
            value={choice.period}
            onChange={(v) => onChoice({ ...choice, period: v })}
            options={periods.map((p) => ({ value: p.key, label: p.label.replace(/ close-out period$/, ""), short: p.key }))}
          />
        )}
      </div>

      <Scrubber value={day} min={0} max={horizon} onChange={onDay} label="Business day of the exposure readout" />
      {complete ? (
        <ExposureFan
          level={2}
          title={`${measureLabel}${period ? `, ${periodLabel}` : ""}`}
          reading="Dealer A above the line, Dealer B below; the fans reach the levels exceeded in 1 in 20 and 1 in 100 trials."
          profiles={profiles.map(({ dealer, profile }) => ({
            key: dealer.key,
            label: dealer.label,
            expected: (profile as ExposureProfile).expected,
            p95: (profile as ExposureProfile).pfe.q95,
            p99: (profile as ExposureProfile).pfe.q99,
          }))}
          note={data.notes.exposure}
          mirrored
          axisTitle="Exposure, USD millions"
          day={day}
          onDayChange={(d) => {
            if (d !== null) onDay(d);
          }}
        />
      ) : (
        <Unavailable height={360}>No published exposure profile for this measure.</Unavailable>
      )}
    </div>
  );
}
