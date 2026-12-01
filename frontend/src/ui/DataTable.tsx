/*
  DataTable: an accessible table in its own keyboard-focusable horizontal scroll region.
  Sparse rules (one under the header, one under the last row), first column sticky on narrow
  screens. A cell holding a Figure is rendered through Num, so it keeps its source attributes.

  <DataTable caption="Failure incidence by policy" columns={cols} rows={rows} rowKey="policy" />

  Props
    caption     visible caption (required: it names the scroll region)
    hideCaption keep the caption for assistive technology only
    columns     { key, header, align?: "left" | "right", render?: (row) => ReactNode, num?: NumOptions }[]
                The first column is the row header (th scope="row").
    rows        records; a value that is a Figure renders with <Num />
    rowKey      field used as React key
    note        short line under the table (units, horizon)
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
};

export function isFigure(v: unknown): v is Figure {
  return typeof v === "object" && v !== null && "status" in v && "source" in v && "unit" in v;
}

export function DataTable<Row extends Record<string, unknown>>({ caption, hideCaption, columns, rows, rowKey, note }: DataTableProps<Row>) {
  const id = useId();
  const cell = (row: Row, col: Column<Row>) => {
    if (col.render) return col.render(row);
    const v = row[col.key];
    if (isFigure(v)) return <Num figure={v} {...col.num} />;
    return v as ReactNode;
  };
  return (
    <div className="mb-table">
      <div className="mb-table__scroll" role="region" aria-labelledby={`${id}-cap`} tabIndex={0}>
        <table>
          <caption id={`${id}-cap`} className={hideCaption ? "mb-visually-hidden" : "mb-table__caption"}>
            {caption}
          </caption>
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
            {rows.map((row) => (
              <tr key={String(row[rowKey])}>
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
      {note && <p className="mb-table__note">{note}</p>}
    </div>
  );
}
