/*
  Disclosure: native details and summary, styled flat. For definitions, method notes and
  long breakdowns that most readers skip.

  <Disclosure summary="How failure is counted">...</Disclosure>

  Props
    summary   the always-visible line (a plain phrase, not a question to the reader)
    open      initially open (default false)
*/
import type { ReactNode } from "react";

type DisclosureProps = {
  summary: ReactNode;
  open?: boolean;
  children: ReactNode;
};

export function Disclosure({ summary, open = false, children }: DisclosureProps) {
  return (
    <details className="mb-disclosure" open={open}>
      <summary className="mb-disclosure__summary">
        <span className="mb-disclosure__mark" aria-hidden="true" />
        <span>{summary}</span>
      </summary>
      <div className="mb-disclosure__body">{children}</div>
    </details>
  );
}
