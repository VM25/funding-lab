import { useEffect, useState } from "react";

/** The published record a figure comes from. Kept in the markup, not in visible copy. */
export type Source = { file: string; field: string };

export type Status = "computed" | "not_computed" | "no_failure_observed" | "not_applicable" | "unconverged";

export type Unit = "usd_m" | "share" | "count" | "days" | "ratio" | "severity" | "rate" | "pp";

/** One exported figure. A share or rate is a fraction, not a percentage. */
export type Figure = {
  value: number | null;
  unit: Unit;
  status: Status;
  source: Source;
  lower?: number;
  upper?: number;
  events?: number;
  trials?: number;
  note?: string;
};

export type DatasetName =
  | "institution"
  | "funding"
  | "collateral"
  | "stress"
  | "stress-outcomes"
  | "stress-differences"
  | "stress-scenarios"
  | "stress-catalogue"
  | "counterparty"
  | "counterparty-exposure"
  | "reverse"
  | "methodology"
  | "meta";

type Loaded<T> = { data: T | undefined; error: string | undefined; loading: boolean };

const cache = new Map<string, Promise<unknown>>();

function fetchDataset<T>(name: DatasetName): Promise<T> {
  let found = cache.get(name);
  if (!found) {
    found = fetch(`${import.meta.env.BASE_URL}data/${name}.json`).then((response) => {
      if (!response.ok) throw new Error(`${response.status}`);
      return response.json();
    });
    cache.set(name, found);
    found.catch(() => cache.delete(name));
  }
  return found as Promise<T>;
}

/** Loads one dataset once and shares it between every view that asks for it. */
export function useDataset<T>(name: DatasetName): Loaded<T> {
  const [state, setState] = useState<Loaded<T>>({ data: undefined, error: undefined, loading: true });
  useEffect(() => {
    let live = true;
    fetchDataset<T>(name).then(
      (data) => live && setState({ data, error: undefined, loading: false }),
      () => live && setState({ data: undefined, error: "unavailable", loading: false }),
    );
    return () => {
      live = false;
    };
  }, [name]);
  return state;
}
