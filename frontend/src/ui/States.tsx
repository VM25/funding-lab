/*
  Loading, empty, unavailable and error states. No spinners and nothing that loops: placeholders
  take the shape of the content they stand in for and hold still.

  <Loading shape="opening" | "chart" | "metric" | "table" | "lines" />   aria-busy, "Loading results"
  <Unavailable>optional reason</Unavailable>        outlined, unfilled "Not computed" with the reason
  <Unavailable height={280}>...</Unavailable>        keeps the height of the chart it replaces
  <Empty>No failure to show for these conditions.</Empty>
  <LoadError />                                      "These results could not be loaded." with Reload
  <DatasetGate state={useDataset("funding")} shape="chart">{(data) => ...}</DatasetGate>

  Placeholder is kept as another name for Loading.
*/
import type { ReactNode } from "react";

export type LoadingShape = "opening" | "chart" | "metric" | "table" | "lines" | "statement";

export function Loading({ shape = "lines", label = "Loading results" }: { shape?: LoadingShape; label?: string }) {
  const s = shape === "statement" ? "opening" : shape;
  return (
    <div className={`mb-loading mb-loading--${s}`} role="status" aria-busy="true">
      <span className="mb-visually-hidden">{label}</span>
      {s === "opening" && (
        <>
          <span className="mb-loading__copy">
            <span className="mb-loading__bar mb-loading__bar--title" />
            <span className="mb-loading__bar mb-loading__bar--title mb-loading__bar--short" />
            <span className="mb-loading__bar mb-loading__bar--line" />
            <span className="mb-loading__bar mb-loading__bar--line mb-loading__bar--short" />
          </span>
          <span className="mb-loading__plot" />
        </>
      )}
      {s === "chart" && (
        <>
          <span className="mb-loading__bar mb-loading__bar--label" />
          <span className="mb-loading__plot" />
        </>
      )}
      {s === "metric" && (
        <>
          <span className="mb-loading__bar mb-loading__bar--label" />
          <span className="mb-loading__bar mb-loading__bar--figure" />
          <span className="mb-loading__bar mb-loading__bar--line mb-loading__bar--short" />
        </>
      )}
      {s === "table" &&
        Array.from({ length: 6 }, (_, i) => <span key={i} className="mb-loading__bar mb-loading__bar--row" />)}
      {s === "lines" && (
        <>
          <span className="mb-loading__bar mb-loading__bar--line" />
          <span className="mb-loading__bar mb-loading__bar--line" />
          <span className="mb-loading__bar mb-loading__bar--line mb-loading__bar--short" />
        </>
      )}
    </div>
  );
}

export const Placeholder = Loading;

export function Unavailable({ children, height }: { children?: ReactNode; height?: number | string }) {
  return (
    <div className="mb-unavailable" style={height !== undefined ? { minHeight: height } : undefined}>
      <p className="mb-unavailable__word">Not computed</p>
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
      <p className="mb-loaderror__lead">These results could not be loaded.</p>
      <p className="mb-loaderror__why">{children ?? "The published figures are unchanged. A reload of the page usually restores the display."}</p>
      <button type="button" className="mb-button mb-button--quiet" onClick={() => window.location.reload()}>
        Reload the page
      </button>
    </div>
  );
}

type Loaded<T> = { data: T | undefined; error: string | undefined; loading: boolean };

export function DatasetGate<T>({ state, shape = "lines", children }: { state: Loaded<T>; shape?: LoadingShape; children: (data: T) => ReactNode }) {
  if (state.loading) return <Loading shape={shape} />;
  if (state.error || state.data === undefined) return <LoadError />;
  return <>{children(state.data)}</>;
}
