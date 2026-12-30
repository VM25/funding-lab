/*
  Counterparty view: what is at stake with each dealer.

  Opening   the question, and the answer as a mirrored exposure chart: Dealer A above the zero
            line, Dealer B below, never netted, with a day scrubber; beside it, the independent
            amount the fund has posted to each dealer and where it is held.
  Sections  each dealer kept apart (split), default likelihood and credit loss (aside),
            wrong-way dependence (wide), the effect of a dealer default on the fund's cash (stack).
*/
import { useState } from "react";
import type { CounterpartyData } from "../../data/counterparty";
import type { CounterpartyExposureData } from "../../data/counterparty-exposure";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import { DatasetGate, Loading, LoadError, Opening } from "../../ui";
import { DealerStakes } from "./DealerStakes";
import { DealersSection } from "./DealersSection";
import { DefaultEffectSection } from "./DefaultEffectSection";
import { DefaultSection } from "./DefaultSection";
import { ExposureAnswer, type ExposureChoice } from "./ExposureAnswer";
import { WrongWaySection } from "./WrongWaySection";
import "./counterparty.css";

export default function Counterparty() {
  const cp = useDataset<CounterpartyData>("counterparty");
  const exposure = useDataset<CounterpartyExposureData>("counterparty-exposure");
  const meta = useDataset<MetaData>("meta");
  const [choice, setChoice] = useState<ExposureChoice>({ timing: "current", basis: "after", period: "10" });
  const [day, setDay] = useState(30);

  return (
    <div className="counterparty">
      <DatasetGate state={cp} shape="opening">
        {(data) => {
          const periods = data.dependence.closeOutPeriods;
          return (
            <>
              <Opening
                className="counterparty-opening"
                title="What is at stake with each dealer?"
                lede="What the fund would lose if a dealer defaulted, day by day over 30 business days, for each dealer apart."
                aside={
                  <>
                    <DealerStakes dealers={data.dealers} />
                    <p className="counterparty-standing">
                      {meta.data ? `${meta.data.statements.synthetic} ${meta.data.statements.currency}` : "Modelled for a synthetic institution. Amounts in USD millions."}
                    </p>
                  </>
                }
                answer={
                  exposure.loading ? (
                    <Loading shape="chart" />
                  ) : exposure.data ? (
                    <ExposureAnswer data={exposure.data} periods={periods} choice={choice} onChoice={setChoice} day={day} onDay={setDay} />
                  ) : (
                    <LoadError />
                  )
                }
              />

              {exposure.data && <DealersSection exposure={exposure.data} dealers={data.dealers} periods={periods} choice={choice} day={day} />}
              <DefaultSection data={data} />
              <WrongWaySection data={data} />
              <DefaultEffectSection data={data} />
            </>
          );
        }}
      </DatasetGate>
    </div>
  );
}
