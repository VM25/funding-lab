/*
  Notice: a limit, caveat or condition stated plainly beside the result it qualifies.
  Not an alert box: a left rule and text, no icon, no fill.

  <Notice title="Conditional result">Every figure is for the synthetic fund under the stated funding regime.</Notice>

  Props
    title   optional short lead (bold, same line)
    tone    "limit" (graphite rule, default) | "fail" (vermilion rule, for liquidity failure context)
            | "field" (for use on the deep teal band)
*/
import type { ReactNode } from "react";

type NoticeProps = {
  title?: string;
  tone?: "limit" | "fail" | "field";
  children: ReactNode;
};

export function Notice({ title, tone = "limit", children }: NoticeProps) {
  return (
    <div className={`mb-notice mb-notice--${tone}`}>
      <p>
        {title && <strong className="mb-notice__title">{title}. </strong>}
        {children}
      </p>
    </div>
  );
}
