/*
  Disclosure: native details and summary, flat. For the exact figures behind a chart, definitions
  and long breakdowns that most readers skip. The caret turns in 200ms; the content is not animated
  (opening is keyboard-triggered and frequent).

  <Disclosure>...a DataTable...</Disclosure>                 summary defaults to "Exact figures"
  <Disclosure summary="How a failure is counted">...</Disclosure>

  Props
    summary   the always-visible line (a plain phrase, not a question to the reader)
    open      initially open (default false)
*/
import { CaretRightIcon } from "@phosphor-icons/react";
import type { ReactNode } from "react";

type DisclosureProps = {
  summary?: ReactNode;
  open?: boolean;
  className?: string;
  children: ReactNode;
};

export function Disclosure({ summary = "Exact figures", open = false, className, children }: DisclosureProps) {
  return (
    <details className={["mb-disclosure", className].filter(Boolean).join(" ")} open={open}>
      <summary className="mb-disclosure__summary">
        <CaretRightIcon className="mb-disclosure__caret" size={14} weight="bold" aria-hidden />
        <span>{summary}</span>
      </summary>
      <div className="mb-disclosure__body">{children}</div>
    </details>
  );
}
