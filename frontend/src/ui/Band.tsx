/*
  Band: a full-bleed colour band that groups content without a card.

  <Band tone="field" label="Obligations">...</Band>

  Props
    tone      "field" (deep teal, light text) | "deep" (darker glacier) | "ground" | "ink"
    as        "section" | "div" (default "section")
    label     accessible name for a section band (or pass labelledBy)
    labelledBy id of a heading inside the band
    flush     remove the default vertical padding
*/
import type { ReactNode } from "react";

type BandProps = {
  tone?: "field" | "deep" | "ground" | "ink";
  as?: "section" | "div";
  label?: string;
  labelledBy?: string;
  flush?: boolean;
  children: ReactNode;
};

export function Band({ tone = "field", as = "section", label, labelledBy, flush = false, children }: BandProps) {
  const Tag = as;
  return (
    <Tag
      className={`mb-band mb-band--${tone}${flush ? " mb-band--flush" : ""}`}
      aria-label={label}
      aria-labelledby={labelledBy}
    >
      <div className="mb-band__inner">{children}</div>
    </Tag>
  );
}
