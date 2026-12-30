/*
  The opening: the question, and its answer for the current conditions as a field of modelled
  30-day outcomes, one square each, the missed payments in ember. The lead figure beside it
  carries the plain reading, the exact count, the 95% interval and the split between
  economically significant and negligible failures.
*/
import type { StressCell } from "../../data/stress";
import { SelectionBar, useSelection } from "../../app/selection";
import { TrialField } from "../../charts";
import { Metric, Num, Opening, Unavailable, formatCount, formatOutOf, sourceAttrs } from "../../ui";
import type { Figure } from "../../data/core";
import { hasFailures, isSampled, policyText, type StressIndex } from "./model";

function CountOf({ figure }: { figure: Figure }) {
  if (figure.events === undefined || figure.trials === undefined) return <Num figure={figure} />;
  return (
    <span className="mb-figure" {...sourceAttrs(figure, "count")}>
      {formatOutOf(figure.events, figure.trials)}
    </span>
  );
}

/** Economically significant against negligible failures: two parts of one count. */
function Split({ cell }: { cell: StressCell }) {
  const { economic, numerical } = cell.failure;
  return (
    <dl className="stress-split">
      <div>
        <dt>At least USD 1 unpaid</dt>
        <dd>
          <CountOf figure={economic} />
        </dd>
      </div>
      <div>
        <dt>Negligible failure, under USD 1 unpaid</dt>
        <dd>
          <CountOf figure={numerical} />
        </dd>
      </div>
    </dl>
  );
}

function FieldCaption({ cell }: { cell: StressCell }) {
  const f = cell.failure.contractual;
  const sampled = isSampled(cell);
  const population = cell.failure.population;
  if (f.status === "no_failure_observed") {
    return (
      <p className="stress-hero__key">
        One square per modelled 30-day outcome
        {sampled && population?.value ? (
          <>
            {" "}
            of the{" "}
            <span className="mb-figure" {...sourceAttrs(population)}>
              {formatCount(population.value)}
            </span>{" "}
            a targeted sample stands for
          </>
        ) : null}
        . No missed payment among{" "}
        <span className="mb-figure" {...sourceAttrs(f, "count")}>
          {formatCount(f.trials ?? 0)}
        </span>{" "}
        {sampled ? "sampled trials" : "trials"}; outlined squares mark the one-sided 95% upper bound.
      </p>
    );
  }
  return (
    <p className="stress-hero__key">
      {sampled && population?.value ? (
        <>
          One square per modelled 30-day outcome, weighted to{" "}
          <span className="mb-figure" {...sourceAttrs(population)}>
            {formatCount(population.value)}
          </span>{" "}
          trials from a targeted sample.
        </>
      ) : (
        "One square per modelled 30-day outcome."
      )}{" "}
      <span className="stress-key-item">
        <span className="stress-key stress-key--fail" aria-hidden="true" />
        Payment or delivery missed.
      </span>{" "}
      {hasFailures(cell.failure.numerical) && (
        <>
          <span className="stress-key-item">
            <span className="stress-key stress-key--ring" aria-hidden="true" />
            Under USD&nbsp;1 unpaid.
          </span>{" "}
        </>
      )}
      <span className="stress-key-item">
        <span className="stress-key stress-key--faint" aria-hidden="true" />
        Up to the upper end of the 95% interval.
      </span>
    </p>
  );
}

export function Hero({ index }: { index: StressIndex }) {
  const { selection } = useSelection();
  const cell = index.cell(selection);
  const horizon = index.data.horizonDays;
  const policy = policyText(selection.policy);

  const label = (
    <>
      Missed a payment or delivery within{" "}
      <span {...sourceAttrs(horizon)}>{formatCount(horizon.value ?? 0)}</span> business days, {policy.toLowerCase()} policy
    </>
  );

  const aside = cell ? (
    <Metric
      size="lead"
      label={label}
      figure={cell.failure.contractual}
      note={isSampled(cell) ? `${cell.estimation.label}; the count shows sampled trials.` : undefined}
      compare={<Split cell={cell} />}
    />
  ) : null;

  const answer = cell ? (
    <figure className="stress-hero">
      <TrialField
        figure={cell.failure.contractual}
        negligible={cell.failure.numerical.status === "computed" ? cell.failure.numerical : undefined}
        population={cell.failure.population}
        showShare={false}
        label={undefined}
      />
      <figcaption>
        <FieldCaption cell={cell} />
        <p className="stress-hero__cond">{index.data.notes.conditioning}</p>
      </figcaption>
    </figure>
  ) : (
    <Unavailable height={300}>{index.reason(selection) ?? "This combination was not modelled; no figure is filled in."}</Unavailable>
  );

  return (
    <Opening
      className="stress-opening"
      title="How often does the fund fail under stress?"
      lede={
        <>
          Share of modelled <span {...sourceAttrs(horizon)}>{formatCount(horizon.value ?? 0)}</span>-business-day outcomes in which a synthetic fund
          misses a contractual payment or delivery.
        </>
      }
      conditions={<SelectionBar availability={index.available} />}
      answer={answer}
      aside={aside}
    />
  );
}
