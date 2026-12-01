/*
  HeadroomLine: the signature of the site. Resources sit above a strong vermilion line,
  obligations and shortfall below it. The fund fails where the line is crossed.

  <HeadroomLine
    label="Payment line"
    above={<>free cash and eligible collateral</>}
    below={<>margin, repo and fees due</>}
    crossed={false} />

  Props
    above      content of the resource region (on the ground)
    below      content of the obligation region (on the deep teal field)
    label      short text set on the line itself (optional)
    crossed    true when obligations exceed resources: the below region turns to the
               shortfall treatment and the line label reads as a failure
    aboveLabel / belowLabel  accessible names of the two regions
*/
import type { ReactNode } from "react";

type HeadroomLineProps = {
  above: ReactNode;
  below: ReactNode;
  label?: string;
  crossed?: boolean;
  aboveLabel?: string;
  belowLabel?: string;
};

export function HeadroomLine({
  above,
  below,
  label,
  crossed = false,
  aboveLabel = "Resources",
  belowLabel = "Obligations",
}: HeadroomLineProps) {
  return (
    <div className={`mb-headroom${crossed ? " mb-headroom--crossed" : ""}`}>
      <div className="mb-headroom__above" role="group" aria-label={aboveLabel}>
        {above}
      </div>
      <div className="mb-headroom__line" aria-hidden={label ? undefined : true}>
        {label && <span className="mb-headroom__label">{label}</span>}
      </div>
      <div className="mb-headroom__below" role="group" aria-label={belowLabel}>
        {below}
      </div>
    </div>
  );
}
