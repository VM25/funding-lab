/*
  DataTable: a quiet, accessible table in its own keyboard-focusable horizontal scroll region.
  Numbers in Martian Mono, right-aligned; one rule under the header and one under the last row,
  no rule under every row; the first column stays put on narrow screens. A cell holding a Figure
  renders through Num, so it keeps its source attributes.

  <DataTable caption="Failure incidence by policy" columns={cols} rows={rows} rowKey="policy" />

  The caption is a paragraph above the scroll region, not a <caption> inside it, so it wraps
  within the visible width on a narrow screen; the table and the scroll region both take their
  accessible name from it (aria-labelledby).

  Props
    caption     visible caption (required: it names the table and the scroll region)
    hideCaption keep the caption for assistive technology only (inside a Disclosure, say)
    columns     { key, header, align?: "left" | "right", render?: (row) => ReactNode, num?: NumOptions }[]
                The first column is the row header (th scope="row"). A column holding Figures
                is right-aligned automatically.
    rows        records; a value that is a Figure renders with <Num />
    rowKey      field used as React key
    note        short line under the table (units, horizon)
    current     optional row key to emphasise (the selected policy, say)
*/
import { useId, type ReactNode } from "react";
import type { Figure } from "../data/core";
import { Num } from "./Num";
import type { FormatOptions } from "./format";

export type Column<Row> = {
  key: string;
  header: ReactNode;
  align?: "left" | "right";
  render?: (row: Row) => ReactNode;
  num?: FormatOptions & { interval?: boolean; count?: boolean };
};

type DataTableProps<Row extends Record<string, unknown>> = {
  caption: string;
  hideCaption?: boolean;
  columns: Column<Row>[];
  rows: Row[];
  rowKey: keyof Row & string;
  note?: ReactNode;
  current?: string;
};

export function isFigure(v: unknown): v is Figure {
  return typeof v === "object" && v !== null && "status" in v && "source" in v && "unit" in v;
}

export function DataTable<Row extends Record<string, unknown>>({ caption, hideCaption, columns, rows, rowKey, note, current }: DataTableProps<Row>) {
  const id = useId();
  const numeric = (col: Column<Row>) => col.align === "right" || (col.align === undefined && rows.some((r) => isFigure(r[col.key])));
  const cell = (row: Row, col: Column<Row>) => {
    if (col.render) return col.render(row);
    const v = row[col.key];
    if (isFigure(v)) return <Num figure={v} {...col.num} />;
    return v as ReactNode;
  };
  const capId = `${id}-cap`;
  return (
    <div className="mb-table">
      <p id={capId} className={hideCaption ? "mb-visually-hidden" : "mb-table__caption"}>
        {caption}
      </p>
      <div className="mb-table__scroll" role="region" aria-labelledby={capId} tabIndex={0}>
        <table aria-labelledby={capId}>
          <thead>
            <tr>
              {columns.map((c, i) => (
                <th key={c.key} scope="col" className={i > 0 && numeric(c) ? "is-num" : undefined}>
                  {c.header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const key = String(row[rowKey]);
              return (
                <tr key={key} className={current !== undefined && current === key ? "is-current" : undefined}>
                  {columns.map((c, i) =>
                    i === 0 ? (
                      <th key={c.key} scope="row">
                        {cell(row, c)}
                      </th>
                    ) : (
                      <td key={c.key} className={numeric(c) ? "is-num" : undefined}>
                        {cell(row, c)}
                      </td>
                    ),
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {note && <p className="mb-table__note">{note}</p>}
    </div>
  );
}
