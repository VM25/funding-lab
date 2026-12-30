/*
  ExactFigures: the accessible equivalent of a chart, behind an "Exact figures" disclosure.
  A cell holding a Figure renders through Num, so every exact value keeps its source
  attributes. The table sits in its own keyboard-focusable horizontal scroll region. The caption
  is a paragraph above that region, not a <caption> inside it, so it wraps within the visible
  width on a narrow screen; the table and the region take their accessible name from it.

  <ExactFigures caption="Free cash by business day"
                columns={[{ key: "day", header: "Business day" }, { key: "cash", header: "Free cash", align: "right" }]}
                rows={[{ day: "Day 1", cash: figure }]} />

  Props (ExactTable)
    caption   names the table and the scroll region
    columns   { key, header, align?, num? }[]; the first column is the row header; `num` passes
              Num options (digits, interval, count, signed, bare)
    rows      records keyed by column key; a value may be a Figure, text, a number or a node
    summary   disclosure label (default "Exact figures")
    open      initially open (default false)
*/
import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { Figure } from "../data/core";
import type { FormatOptions } from "../ui/format";
import { ChartNum } from "./num";

export type ExactColumn = {
  key: string;
  header: string;
  align?: "left" | "right";
  num?: FormatOptions & { interval?: boolean; count?: boolean };
};

export type ExactCell = Figure | string | number | null | undefined | ReactNode;

export type ExactTable = {
  caption: string;
  columns: ExactColumn[];
  rows: Record<string, ExactCell>[];
  summary?: string;
  open?: boolean;
};

export function isFigure(v: unknown): v is Figure {
  return typeof v === "object" && v !== null && "status" in v && "source" in v && "unit" in v;
}

export function ExactFigures({ caption, columns, rows, summary = "Exact figures", open = false }: ExactTable) {
  const id = useId();
  const scroller = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const read = () => setWide(el.scrollWidth > el.clientWidth + 1);
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    if (el.firstElementChild) ro.observe(el.firstElementChild);
    return () => ro.disconnect();
  }, []);
  const cell = (row: Record<string, ExactCell>, col: ExactColumn): ReactNode => {
    const v = row[col.key];
    if (isFigure(v)) return <ChartNum figure={v} {...col.num} />;
    if (v === null || v === undefined || v === "") return <span className="mbc-exact__none">Not applicable</span>;
    return v as ReactNode;
  };
  return (
    <details className="mbc-exact" open={open}>
      <summary>{summary}</summary>
      <p id={`${id}-c`} className="mbc-exact__caption">
        {caption}
      </p>
      {wide && <p className="mbc-exact__hint">Scroll sideways to see every column.</p>}
      <div ref={scroller} className="mbc-exact__scroll" role="region" aria-labelledby={`${id}-c`} tabIndex={0}>
        <table aria-labelledby={`${id}-c`}>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c.key} scope="col" className={c.align === "right" ? "is-num" : undefined}>
                  {c.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, r) => (
              <tr key={r}>
                {columns.map((c, i) =>
                  i === 0 ? (
                    <th key={c.key} scope="row">
                      {cell(row, c)}
                    </th>
                  ) : (
                    <td key={c.key} className={c.align === "right" ? "is-num" : undefined}>
                      {cell(row, c)}
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
