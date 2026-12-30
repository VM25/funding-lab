/*
  One shared selection, kept in the address bar so it survives navigation between views,
  reloads and shared links: ?fund=&funding=&market=&policy=

  const { selection, setSelection, search } = useSelection();
    selection     { fund, funding, market, policy } (slugs from ui/labels.ts)
    setSelection  (patch) => void   replaces the history entry, keeps other query keys
    search        "?fund=...&..."   the selection as a query string, for links

  <SelectionBar availability={fn} dims={["funding", "policy"]} />
    The "conditions" control: each dimension a labelled native select, set in a calm row with no
    box; under 768px it folds to one plain-words line with a "Change" button.
    availability  (candidate: Selection) => boolean. Called once per option with that option
                  swapped into the current selection. False means no published result: the option
                  is shown as "Not computed" and cannot be chosen. Omit when every option has results.
    dims          which dimensions to show, in order (default all four)
    label         accessible name of the group (default "Conditions")

  conditionsText(selection, dims) gives the combination in plain words, for captions:
    "Reference fund (leverage 1.4x, cash buffer 10), tightened lending, rate-stressed market, waterfall policy"

  isAvailable(selection, availability) and firstAvailable(selection, availability, dims)
  help a view decide what to render when the current combination has no result.
  nearestAvailable(selection, availability, dims) finds the computed combination that changes the
  fewest dimensions (several if needed); when the current combination is not computed the bar
  offers a button that moves to it, so a shared link never leaves the reader without a way out.
*/
import { CaretDownIcon, SlidersHorizontalIcon } from "@phosphor-icons/react";
import { useCallback, useId, useMemo, useState } from "react";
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
  funding: "Lender behaviour",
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

function optionOf(d: Dimension, value: string) {
  return (DIMENSION_OPTIONS[d] as readonly { value: string; label: string; short: string }[]).find((x) => x.value === value);
}

function optionShort(d: Dimension, value: string): string {
  return optionOf(d, value)?.short ?? value;
}

const lower = (text: string) => (text ? text.charAt(0).toLowerCase() + text.slice(1) : text);

/** One dimension of a selection in plain words: "tightened lending", "waterfall policy". */
export function dimensionText(d: Dimension, value: string): string {
  const label = optionOf(d, value)?.label ?? value;
  switch (d) {
    case "fund":
      return label;
    case "funding":
      return `${lower(label)} lending`;
    case "market":
      return `${lower(label)} market`;
    case "policy":
      return `${lower(label)} policy`;
  }
}

/** The combination in plain words, in the order of `dims`. */
export function conditionsText(selection: Selection, dims: Dimension[] = DIMENSIONS): string {
  const text = dims.map((d) => dimensionText(d, selection[d])).join(", ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

type SelectionBarProps = {
  availability?: Availability;
  dims?: Dimension[];
  label?: string;
};

export function SelectionBar({ availability, dims = DIMENSIONS, label = "Conditions" }: SelectionBarProps) {
  const { selection, setSelection } = useSelection();
  const id = useId();
  const [open, setOpen] = useState(false);
  const current = isAvailable(selection, availability);
  const nearest = !current && availability ? nearestAvailable(selection, availability, dims) : undefined;
  const changed = nearest ? DIMENSIONS.filter((d) => nearest[d] !== selection[d]) : [];

  return (
    <div className="mb-conditions" role="group" aria-labelledby={`${id}-label`} data-open={open || !current || undefined}>
      <div className="mb-conditions__summary">
        <p className="mb-conditions__reading">
          <span id={`${id}-label`} className="mb-conditions__name">
            {label}
          </span>{" "}
          <span className="mb-conditions__text">{conditionsText(selection, dims)}</span>
        </p>
        <button
          type="button"
          className="mb-button mb-button--quiet mb-conditions__toggle"
          aria-expanded={open}
          aria-controls={`${id}-terms`}
          onClick={() => setOpen((v) => !v)}
        >
          <SlidersHorizontalIcon size={16} aria-hidden />
          {open ? "Done" : "Change"}
        </button>
      </div>
      <div className="mb-conditions__terms" id={`${id}-terms`}>
        {dims.map((d) => {
          const selectId = `${id}-${d}`;
          const ok = isAvailable(selection, availability);
          return (
            <div key={d} className="mb-term" data-unavailable={!ok || undefined}>
              <label className="mb-control-label" htmlFor={selectId}>
                {DIMENSION_LABEL[d]}
              </label>
              <span className="mb-term__box">
                <select
                  id={selectId}
                  value={selection[d]}
                  onChange={(e) => setSelection({ [d]: e.target.value } as Partial<Selection>)}
                >
                  {DIMENSION_OPTIONS[d].map((o) => {
                    const candidate = { ...selection, [d]: o.value } as Selection;
                    const available = isAvailable(candidate, availability);
                    const isCurrent = o.value === selection[d];
                    return (
                      <option key={o.value} value={o.value} disabled={!available && !isCurrent}>
                        {available || isCurrent ? o.label : `${o.label} (Not computed)`}
                      </option>
                    );
                  })}
                </select>
                <CaretDownIcon className="mb-term__caret" size={14} weight="bold" aria-hidden />
              </span>
            </div>
          );
        })}
      </div>
      <p className="mb-conditions__status" role="status">
        {current ? "" : "Not computed for these conditions."}
      </p>
      {!current && (
        <p className="mb-conditions__way">
          {nearest && changed.length > 0 ? (
            <button type="button" className="mb-button mb-button--quiet" onClick={() => setSelection(nearest)}>
              {`Show the nearest computed conditions: ${changed.map((d) => `${DIMENSION_LABEL[d].toLowerCase()} ${lower(optionShort(d, nearest[d]))}`).join(", ")}`}
            </button>
          ) : (
            <span className="mb-conditions__hint">Choose an option without the words Not computed.</span>
          )}
        </p>
      )}
    </div>
  );
}
