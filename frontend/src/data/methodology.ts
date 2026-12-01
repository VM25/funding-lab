import type { Figure } from "./core";

/**
 * Methodology view: plain financial text blocks. Numbers inside the text are never typed
 * into the sentence: each {name} placeholder in `text` is replaced by the formatted Figure
 * of the same name in `figures`.
 */

/** A sentence or short paragraph with its figures. */
export type MethodParagraph = { text: string; figures: Record<string, Figure> };

/** A small table of figures, such as the three funding regimes. */
export type MethodTable = {
  /** Column headings, after the row label. */
  columns: string[];
  /** One row per item; a cell is a Figure or a short text such as "Yes". */
  rows: { key: string; label: string; cells: (Figure | string)[] }[];
};

/** A public data source. `citation` and `notice` are copied character for character. */
export type DataSource = {
  key: string;
  /** Name of the data set as shown. */
  label: string;
  /** Publisher of the data. */
  provider: string;
  /** What the data are used for. */
  use: string;
  /** Address of the data file as recorded in the data manifest; opens a file download, not a page. */
  url: string;
  /** Plain label of what `url` opens, such as "Source data file (CSV)". */
  urlLabel: string;
  /** Always "data_file": `url` is a data file, never a provider page. */
  urlKind: "data_file";
  /** Provider's page address where the data manifest holds one; null otherwise. */
  pageUrl: string | null;
  /** Label of `pageUrl` ("Provider page"); null when there is no page address. */
  pageLabel: string | null;
  /** Citation as recorded; shown verbatim. */
  citation: string;
  /** Third-party notice; shown verbatim, never edited. */
  notice: string;
  /** Record the citation and notice come from. Kept out of visible copy. */
  source: { file: string; field: string };
};

/**
 * One section. Keys in order: synthetic_fund, failure, day, funding (with `table`), market,
 * policies, measurement, not_computed, limitations, corrections, checking, data_sources
 * (with `sources`).
 */
export type MethodBlock = {
  key: string;
  /** Section heading, at most eight words. */
  heading: string;
  paragraphs: MethodParagraph[];
  table?: MethodTable;
  sources?: DataSource[];
};

export type MethodologyData = { blocks: MethodBlock[] };
