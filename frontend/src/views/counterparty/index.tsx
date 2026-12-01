/*
  Counterparty view: what is at stake with each dealer. The two dealer relationships lead,
  side by side and never netted; then exposure profiles, default likelihood and credit loss,
  wrong-way dependence, and the liquidity effect of a forced dealer default on the fund.
*/
import "./counterparty.css";
import type { CounterpartyData } from "../../data/counterparty";
import type { CounterpartyExposureData } from "../../data/counterparty-exposure";
import { useDataset } from "../../data/core";
import type { MetaData } from "../../data/meta";
import { Band, DatasetGate, Statement } from "../../ui";
import { DealerPair } from "./DealerPair";
import { DefaultEffectSection } from "./DefaultEffectSection";
import { DefaultSection } from "./DefaultSection";
import { ExposureSection } from "./ExposureSection";
import { WrongWaySection } from "./WrongWaySection";

const QUESTION = "What is at stake with each dealer?";

export default function CounterpartyView() {
  const cp = useDataset<CounterpartyData>("counterparty");
  const exposure = useDataset<CounterpartyExposureData>("counterparty-exposure");
  const meta = useDataset<MetaData>("meta");

  return (
    <div className="mb-page counterparty">
      <DatasetGate state={cp} shape="statement">
        {(data) => (
          <>
            <Statement
              question={QUESTION}
              answer={<DealerPair dealers={data.dealers} />}
            >
              <p className="mb-small counterparty__standing">
                {meta.data
                  ? `${meta.data.statements.synthetic} ${meta.data.statements.horizon} ${meta.data.statements.currency}`
                  : "The fund is synthetic. Every result is modelled under stated assumptions and describes no actual fund."}{" "}
                Each dealer is a separate netting set; nothing is netted across the two.
              </p>
            </Statement>

            <div className="counterparty__gate">
              <DatasetGate state={exposure} shape="chart">
                {(ex) => <ExposureSection data={ex} periods={data.dependence.closeOutPeriods} />}
              </DatasetGate>
            </div>

            <Band tone="deep" label="Default likelihood and credit loss">
              <DefaultSection data={data} />
            </Band>

            <WrongWaySection data={data} />

            <DefaultEffectSection data={data} />
          </>
        )}
      </DatasetGate>
    </div>
  );
}
