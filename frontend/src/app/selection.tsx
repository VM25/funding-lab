/*
  One shared selection, kept in the address bar so it survives navigation between views,
  reloads and shared links: ?fund=&funding=&market=&policy=

  const { selection, setSelection, search } = useSelection();
    selection     { fund, funding, market, policy } (slugs from ui/labels.ts)
    setSelection  (patch) => void   replaces the history entry, keeps other query keys
    search        "?fund=...&..."   the selection as a query string, for links

  <SelectionBar availability={fn} dims={["funding", "policy"]} />
    availability  (candidate: Selection) => boolean. Called once per option with that option
                  swapped into the current selection. False means no published result: the option
                  is shown as "Not computed" and cannot be chosen. Omit when every option has results.
    dims          which dimensions to show, in order (default all four)
    label         accessible name of the group (default "Selection")

  isAvailable(selection, availability) and firstAvailable(selection, availability, dims)
  help a view decide what to render when the current combination has no result.
  nearestAvailable(selection, availability, dims) finds the computed combination that changes the
  fewest dimensions (several if needed); when the current combination is not computed the bar
  offers a button that moves to it, so a shared link never leaves the reader without a way out.
*/
import { useCallback, useId, useMemo } from "react";
import { useSearchParams } from "react-router";
import {
  FUNDING,
  FUNDS,
  MARKETS,
  POLICIES,
  type FundKey,
  type FundingKey,
  type MarketKey,
  type PolicyKey,
} from "../ui/labels";
import { Segmented, type SegmentedOption } from "../ui/Segmented";
import { Select } from "../ui/Select";

export type Selection = {
  fund: FundKey;
  funding: FundingKey;
  market: MarketKey;
  policy: PolicyKey;
};

export type Dimension = keyof Selection;
export type Availability = (candidate: Selection) => boolean;

export const DIMENSIONS: Dimension[] = ["fund", "funding", "market", "policy"];

/** The reference fund under tightened funding and the rate-stressed market, waterfall policy. */
export const DEFAULT_SELECTION: Selection = {
  fund: "reference",
  funding: "tightened",
  market: "rate-stressed",
  policy: "waterfall",
};

export const DIMENSION_OPTIONS = {
  fund: FUNDS,
  funding: FUNDING,
  market: MARKETS,
  policy: POLICIES,
} as const;

export const DIMENSION_LABEL: Record<Dimension, string> = {
  fund: "Fund",
  funding: "Funding",
  market: "Market",
  policy: "Policy",
};

function pick<T extends string>(raw: string | null, allowed: readonly { value: T }[], fallback: T): T {
  return allowed.some((o) => o.value === raw) ? (raw as T) : fallback;
}

export function parseSelection(params: URLSearchParams): Selection {
  return {
    fund: pick(params.get("fund"), FUNDS, DEFAULT_SELECTION.fund),
    funding: pick(params.get("funding"), FUNDING, DEFAULT_SELECTION.funding),
    market: pick(params.get("market"), MARKETS, DEFAULT_SELECTION.market),
    policy: pick(params.get("policy"), POLICIES, DEFAULT_SELECTION.policy),
  };
}

export function selectionSearch(selection: Selection): string {
  const params = new URLSearchParams();
  for (const d of DIMENSIONS) params.set(d, selection[d]);
  return `?${params.toString()}`;
}

export function useSelection() {
  const [params, setParams] = useSearchParams();
  const selection = useMemo(() => parseSelection(params), [params]);

  const setSelection = useCallback(
    (patch: Partial<Selection>) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          const merged = { ...parseSelection(prev), ...patch };
          for (const d of DIMENSIONS) next.set(d, merged[d]);
          return next;
        },
        { replace: true, preventScrollReset: true },
      );
    },
    [setParams],
  );

  return { selection, setSelection, search: selectionSearch(selection) };
}

export function isAvailable(selection: Selection, availability?: Availability): boolean {
  return availability ? availability(selection) : true;
}

/**
 * The nearest selection with a result: keeps the current choice in each dimension where
 * possible, changing the listed dimensions in order until a computed combination is found.
 */
export function firstAvailable(selection: Selection, availability: Availability, dims: Dimension[] = DIMENSIONS): Selection | undefined {
  if (availability(selection)) return selection;
  for (const d of [...dims].reverse()) {
    for (const option of DIMENSION_OPTIONS[d]) {
      const candidate = { ...selection, [d]: option.value } as Selection;
      if (availability(candidate)) return candidate;
    }
  }
  return undefined;
}

/**
 * The computed combination closest to the selection: fewest dimensions changed, preferring
 * changes in the later dimensions of `dims` (policy before market, funding and fund) and in the
 * dimensions shown. Undefined when nothing is computed.
 */
export function nearestAvailable(selection: Selection, availability: Availability, dims: Dimension[] = DIMENSIONS): Selection | undefined {
  if (availability(selection)) return selection;
  const order = [...dims, ...DIMENSIONS.filter((d) => !dims.includes(d))];
  let best: Selection | undefined;
  let bestCost = Infinity;
  const walk = (i: number, candidate: Selection, cost: number) => {
    if (cost >= bestCost) return;
    if (i === order.length) {
      if (availability(candidate)) {
        best = candidate;
        bestCost = cost;
      }
      return;
    }
    const d = order[i];
    const shown = i < dims.length;
    // Weight: each changed dimension counts most, then a hidden one, then how early it comes.
    const weight = 1000 + (shown ? 0 : 500) + 2 ** (order.length - 1 - i);
    for (const option of DIMENSION_OPTIONS[d]) {
      const same = option.value === selection[d];
      walk(i + 1, { ...candidate, [d]: option.value } as Selection, cost + (same ? 0 : weight));
    }
  };
  walk(0, selection, 0);
  return best;
}

function optionShort(d: Dimension, value: string): string {
  const o = (DIMENSION_OPTIONS[d] as readonly { value: string; label: string; short: string }[]).find((x) => x.value === value);
  return o ? o.short : value;
}

type SelectionBarProps = {
  availability?: Availability;
  dims?: Dimension[];
  label?: string;
};

export function SelectionBar({ availability, dims = DIMENSIONS, label = "Selection" }: SelectionBarProps) {
  const { selection, setSelection } = useSelection();
  const id = useId();
  const current = isAvailable(selection, availability);
  const nearest = !current && availability ? nearestAvailable(selection, availability, dims) : undefined;
  const changed = nearest ? DIMENSIONS.filter((d) => nearest[d] !== selection[d]) : [];

  const optionsFor = (d: Dimension): SegmentedOption[] =>
    DIMENSION_OPTIONS[d].map((o) => {
      const candidate = { ...selection, [d]: o.value } as Selection;
      const ok = isAvailable(candidate, availability);
      return { value: o.value, label: o.label, short: o.short, disabled: !ok, note: ok ? undefined : "Not computed" };
    });

  return (
    <div className="mb-selbar" role="group" aria-labelledby={`${id}-label`}>
      <span id={`${id}-label`} className="mb-visually-hidden">
        {label}
      </span>
      <div className="mb-selbar__dims">
        {dims.map((d) =>
          d === "fund" ? (
            <Select
              key={d}
              label={DIMENSION_LABEL[d]}
              value={selection[d]}
              options={optionsFor(d)}
              onChange={(v) => setSelection({ [d]: v } as Partial<Selection>)}
            />
          ) : (
            <Segmented
              key={d}
              legend={DIMENSION_LABEL[d]}
              name={`${id}-${d}`}
              value={selection[d]}
              options={optionsFor(d)}
              onChange={(v) => setSelection({ [d]: v } as Partial<Selection>)}
            />
          ),
        )}
      </div>
      <p className="mb-selbar__status" role="status">
        {current ? "" : nearest ? "Not computed for this combination." : "Not computed for this combination. Select an available option."}
      </p>
      {nearest && changed.length > 0 && (
        <p className="mb-selbar__way">
          <button type="button" className="mb-button mb-press" onClick={() => setSelection(nearest)}>
            {`Show the nearest computed combination: ${changed.map((d) => `${DIMENSION_LABEL[d]} ${optionShort(d, nearest[d])}`).join(", ")}`}
          </button>
        </p>
      )}
    </div>
  );
}
