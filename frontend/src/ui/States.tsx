/*
  Loading, empty, unavailable and error states. No spinners: placeholders take the shape of
  the content they stand in for.

  <Placeholder shape="statement" | "chart" | "table" | "lines" />   aria-busy region, label "Loading results"
  <Unavailable>optional reason</Unavailable>                        outlined "Not computed" block
  <Empty>No failures to show for this selection.</Empty>            quiet empty state
  <LoadError />                                                     "These results could not be loaded."
  <DatasetGate state={useDataset("funding")} shape="chart">{(data) => ...}</DatasetGate>
*/
import type { ReactNode } from "react";

type Shape = "statement" | "chart" | "table" | "lines";

export function Placeholder({ shape = "lines", label = "Loading results" }: { shape?: Shape; label?: string }) {
  return (
    <div className={`mb-ph mb-ph--${shape}`} role="status" aria-busy="true" aria-live="polite">
      <span className="mb-visually-hidden">{label}</span>
      {shape === "statement" && (
        <>
          <span className="mb-ph__bar mb-ph__bar--q" />
          <span className="mb-ph__bar mb-ph__bar--fig" />
          <span className="mb-ph__bar mb-ph__bar--line" />
        </>
      )}
      {shape === "chart" && (
        <>
          <span className="mb-ph__bar mb-ph__bar--title" />
          <span className="mb-ph__plot" />
        </>
      )}
      {shape === "table" && (
        <>
          {Array.from({ length: 5 }, (_, i) => (
            <span key={i} className="mb-ph__bar mb-ph__bar--row" />
          ))}
        </>
      )}
      {shape === "lines" && (
        <>
          <span className="mb-ph__bar mb-ph__bar--line" />
          <span className="mb-ph__bar mb-ph__bar--line" />
          <span className="mb-ph__bar mb-ph__bar--short" />
        </>
      )}
    </div>
  );
}

export function Unavailable({ children }: { children?: ReactNode }) {
  return (
    <div className="mb-unavailable">
      <strong className="mb-unavailable__word">Not computed</strong>
      {children && <p className="mb-unavailable__why">{children}</p>}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="mb-empty">{children}</p>;
}

export function LoadError({ children }: { children?: ReactNode }) {
  return (
    <div className="mb-loaderror" role="alert">
      <p>
        <strong>These results could not be loaded.</strong> {children ?? "Reload the page to try again."}
      </p>
    </div>
  );
}

type Loaded<T> = { data: T | undefined; error: string | undefined; loading: boolean };

export function DatasetGate<T>({
  state,
  shape = "lines",
  children,
}: {
  state: Loaded<T>;
  shape?: Shape;
  children: (data: T) => ReactNode;
}) {
  if (state.loading) return <Placeholder shape={shape} />;
  if (state.error || state.data === undefined) return <LoadError />;
  return <>{children(state.data)}</>;
}
