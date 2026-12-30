/*
  The limits of the map, stated beside it in short plain notes: what a result is, the searched
  range, the assumption and its exceptions, what repeated searches found, what "no failure
  found" rests on, and the points with only a negligible failure.
*/
import type { ReverseData } from "../../data/reverse";
import { Note, Num } from "../../ui";
import { OutOf, Para } from "./parts";

export function MapLimits({ data }: { data: ReverseData }) {
  const a = data.audit;
  const lessSevere = a.repeated.anyFailure[0];
  return (
    <section className="reverse-limits" aria-labelledby="reverse-limits-h">
      <h2 id="reverse-limits-h" className="reverse-limits__title">
        Read the map with these limits
      </h2>
      <div className="reverse-limits__list">
        <Note tone="stress" lead="Found, not guaranteed">
          {data.statements.wording}
        </Note>
        {data.domain.text[0] && (
          <Note lead="Searched range">
            <Para paragraph={data.domain.text[0]} inline />
          </Note>
        )}
        <Note lead="An assumption with exceptions">
          The search assumes a failing shock keeps failing when made larger in the same direction. The check found{" "}
          <Num figure={a.pooled.violations} /> exceptions in <Num figure={a.pooled.directions} /> directions, all in one group: {a.family.fund.label},{" "}
          {a.family.policy.label}, {a.family.ramp.label.toLowerCase()}.
        </Note>
        {lessSevere && (
          <Note lead="Repeated searches">
            Repeated with a full scan, <OutOf figure={lessSevere.count} /> searches found a less severe failure than the first search did.
          </Note>
        )}
        <Note lead="No failure found">
          <OutOf figure={a.noFailureOnAssumption} /> such results rest on that assumption. {data.statements.noFailure}
        </Note>
        <Note lead="Negligible failure only">
          At <Num figure={a.limit24.count} /> waterfall funding points only a failure below one US dollar was found, and no economically significant
          statement is made.
        </Note>
      </div>
    </section>
  );
}
