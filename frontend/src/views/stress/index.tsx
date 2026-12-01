import { useMemo } from "react";
import type { StressData } from "../../data/stress";
import type { MetaData } from "../../data/meta";
import { useDataset } from "../../data/core";
import { Band, DatasetGate } from "../../ui";
import { Answer } from "./Answer";
import { AvailabilityGrid } from "./AvailabilityGrid";
import { Catalogue } from "./Catalogue";
import { LawSensitivity } from "./LawSensitivity";
import { Outcomes } from "./Outcomes";
import { PathExplorer } from "./PathExplorer";
import { Survival } from "./Survival";
import { buildIndex } from "./model";
import "./stress.css";

function StressBody({ data, meta }: { data: StressData; meta: MetaData | undefined }) {
  const index = useMemo(() => buildIndex(data), [data]);
  return (
    <>
      <Answer index={index} meta={meta} />
      <Band tone="deep" labelledBy="stress-grid-h">
        <AvailabilityGrid index={index} />
      </Band>
      <Survival index={index} />
      <Outcomes index={index} />
      <LawSensitivity />
      <Band tone="deep" as="div">
        <Catalogue />
      </Band>
      <PathExplorer horizon={data.horizonDays} />
    </>
  );
}

export default function StressView() {
  const state = useDataset<StressData>("stress");
  const meta = useDataset<MetaData>("meta");
  return (
    <div className="mb-page stress">
      <DatasetGate state={state} shape="statement">
        {(data) => <StressBody data={data} meta={meta.data} />}
      </DatasetGate>
    </div>
  );
}
