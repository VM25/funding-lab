import type { StressOutcomesData } from "../../data/stress-outcomes";
import { useDataset } from "../../data/core";
import { useSelection } from "../../app/selection";
import { DatasetGate, Empty, HeadroomLine, Num } from "../../ui";
import { cellKey, hasFailures, type StressIndex } from "./model";
import { NotComputedMark } from "./parts";

export function Outcomes({ index }: { index: StressIndex }) {
  const state = useDataset<StressOutcomesData>("stress-outcomes");
  const { selection } = useSelection();
  const cell = index.cell(selection);

  return (
    <DatasetGate state={state} shape="lines">
      {(data) => {
        const out = data.cells.find((c) => c.key === cellKey(selection));
        if (!cell || !out) {
          return (
            <section className="mb-stack stress__section" aria-labelledby="stress-out-h">
              <h2 id="stress-out-h" className="mb-h2">
                Is the fund solvent when a payment is missed?
              </h2>
              <NotComputedMark>{index.reason(selection)}</NotComputedMark>
            </section>
          );
        }
        const failed = hasFailures(cell.failure.contractual);
        return (
          <>
            <section className="stress__section stress__section--flush" aria-labelledby="stress-out-h">
              <h2 id="stress-out-h" className="mb-h2">
                Is the fund solvent when a payment is missed?
              </h2>
              <p className="stress__lede">{data.notes.solvency}</p>
              {out.status !== "computed" ? (
                <NotComputedMark>{out.reason}</NotComputedMark>
              ) : (
                <HeadroomLine
                  crossed={failed}
                  label={failed ? "Missed payment" : "Payment line"}
                  aboveLabel="Net asset value at failure"
                  belowLabel="What is missed"
                  above={
                    <div className="stress__hl stress__hl--above">
                      <div className="stress__hl-main">
                        <p className="stress__label">Failing trials with positive net asset value at the missed deadline</p>
                        {out.solvencyAtFailure ? (
                          <Num figure={out.solvencyAtFailure.positiveNavShare} size="large" count />
                        ) : (
                          <Empty>No failure observed, so no net asset value at failure.</Empty>
                        )}
                      </div>
                      <dl className="stress__facts">
                        {out.solvencyAtFailure && (
                          <div>
                            <dt>Median net asset value at failure, multiple of opening value</dt>
                            <dd>
                              <Num figure={out.solvencyAtFailure.navRatioMedian} interval digits={3} />
                            </dd>
                          </div>
                        )}
                        {out.nav && (
                          <div>
                            <dt>Insolvency at any close: net asset value at or below zero</dt>
                            <dd>
                              <Num figure={out.nav.insolvency} count interval />
                            </dd>
                          </div>
                        )}
                      </dl>
                    </div>
                  }
                  below={
                    <div className="stress__hl">
                      <div className="stress__hl-main">
                        <p className="stress__label">Most frequent missed obligation</p>
                        {out.shortfall?.leadingCause ? (
                          <>
                            <p className="stress__cause">
                              {out.shortfall.leadingCause.obligation.label} to {out.shortfall.leadingCause.party.label}
                            </p>
                            <p>
                              <Num figure={out.shortfall.leadingCause.share} count /> of failing trials
                            </p>
                          </>
                        ) : (
                          <Empty>No failure observed, so no missed obligation.</Empty>
                        )}
                      </div>
                      {out.shortfall && (
                        <dl className="stress__facts">
                          <div>
                            <dt>Mean unmet amount, share of opening net asset value</dt>
                            <dd>
                              <Num figure={out.shortfall.meanShare} interval />
                            </dd>
                          </div>
                          <div>
                            <dt>Median unmet amount, share of opening net asset value</dt>
                            <dd>
                              <Num figure={out.shortfall.medianShare} interval />
                            </dd>
                          </div>
                        </dl>
                      )}
                      <p className="stress__fine">{data.notes.shortfall} Distribution of unmet amounts beyond the mean and median: Not computed.</p>
                    </div>
                  }
                />
              )}
            </section>
            {out.status === "computed" && (
              <section className="mb-stack stress__section" aria-labelledby="stress-end-h">
                <h2 id="stress-end-h" className="mb-h2">
                  What remains at the horizon?
                </h2>
                <p className="stress__lede">Trials without a missed payment, measured at the close of the last business day.</p>
                <dl className="stress__facts stress__facts--wide">
                  {out.terminalLiquidity && (
                    <>
                      <div>
                        <dt>Mean free cash, gross, USD millions</dt>
                        <dd>
                          <Num figure={out.terminalLiquidity.gross} size="large" bare interval />
                        </dd>
                      </div>
                      <div>
                        <dt>Mean free cash, net of new financing, USD millions</dt>
                        <dd>
                          <Num figure={out.terminalLiquidity.net} size="large" bare interval />
                        </dd>
                      </div>
                      <div>
                        <dt>Took new financing on the last day</dt>
                        <dd>
                          <Num figure={out.terminalLiquidity.withNewFinancing} count />
                        </dd>
                      </div>
                    </>
                  )}
                  {out.nav && (
                    <>
                      <div>
                        <dt>Mean net asset value at the horizon</dt>
                        <dd>
                          <Num figure={out.nav.horizonNavSurvivors} interval />
                        </dd>
                      </div>
                      <div>
                        <dt>Median largest fall from peak net asset value</dt>
                        <dd>
                          <Num figure={out.nav.drawdownMedian} interval />
                        </dd>
                      </div>
                      <div>
                        <dt>Largest fall from peak, worst 1% of trials</dt>
                        <dd>
                          <Num figure={out.nav.drawdown99} interval />
                        </dd>
                      </div>
                    </>
                  )}
                </dl>
                <p className="mb-small">{data.notes.terminal} Falls from peak are shares of opening net asset value.</p>
              </section>
            )}
          </>
        );
      }}
    </DatasetGate>
  );
}
