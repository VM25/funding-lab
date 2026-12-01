/*
  SmallMultiples: a responsive grid of same-scale panels, grouped by space, not boxes.
  Each panel gets a short title; pass charts or figures as content. Keep scales shared across
  panels (pass the same domain to each chart) so panels compare honestly.

  <SmallMultiples label="Failure incidence by fund" minWidth={280}
    items={[{ key: "ref", title: "Reference fund", content: <IntervalDotPlot ... /> }]} />

  Props
    items     { key, title?, content }[]  omit title when the content is a chart with its own title
    label     accessible name of the group
    minWidth  minimum panel width in px before wrapping (default 280)
*/
import type { ReactNode } from "react";

type Props = {
  items: { key: string; title?: string; content: ReactNode }[];
  label: string;
  minWidth?: number;
};

export function SmallMultiples({ items, label, minWidth = 280 }: Props) {
  return (
    <section className="mb-sm" aria-label={label} style={{ ["--sm-min" as string]: `${minWidth}px` }}>
      {items.map((it) => (
        <div key={it.key} className="mb-sm__panel">
          {it.title && <h4 className="mb-sm__title">{it.title}</h4>}
          {it.content}
        </div>
      ))}
    </section>
  );
}
