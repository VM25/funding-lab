# Shared parts: usage notes for view builders

Open `/_system` in the dev server to see every part below with sample values. That page is
not linked from navigation and carries `noindex`.

Each view lives in `src/views/<name>/index.tsx` and default-exports one component. Change only
your own folder. Add view-local styles as `src/views/<name>/<name>.css` imported by the view,
prefixed with the view name (`.funding__...`). Do not edit `src/ui`, `src/charts`, `src/app`
or `src/styles`; ask for a change instead.

## Page pattern

```tsx
import { SelectionBar, useSelection, type Availability } from "../../app/selection";
import { useDataset } from "../../data/core";
import { DatasetGate, Num, Statement, Band, Notice } from "../../ui";
import { IntervalDotPlot } from "../../charts";

export default function FundingView() {
  const state = useDataset<FundingData>("funding");
  const { selection } = useSelection();
  return (
    <div className="mb-page">
      <DatasetGate state={state} shape="statement">
        {(data) => (
          <>
            <Statement
              question="Which funding terms cause a missed payment?"
              controls={<SelectionBar availability={(s) => hasResult(data, s)} dims={["fund", "funding", "policy"]} />}
              answer={<Num figure={pick(data, selection)} size="poster" count />}
              caption="of trials end in a missed payment within the horizon"
            />
            <section className="mb-section">...</section>
            <Band tone="field" label="Obligations">...</Band>
          </>
        )}
      </DatasetGate>
    </div>
  );
}
```

Order on every view: the question as the heading, the selection bar, the answer as the largest
thing on the page, then supporting breakdowns. Left aligned. Group with space, `Band` and the
headroom line, never with boxes.

Layout classes (base.css): `.mb-page` (view padding; bands inside break out to full bleed),
`.mb-section`, `.mb-h2`, `.mb-h3`, `.mb-lede`, `.mb-small`, `.mb-stack` (vertical gap, set
`--stack-gap`), `.mb-split` (7:4 asymmetric two columns from 900px, one column below),
`.mb-visually-hidden`, `.mb-button` plus `.mb-press` (press feedback).

## Figures: never type a number

Every number comes from a dataset `Figure` and is rendered through `Num` (HTML) or, inside SVG,
formatted with `formatValue` and tagged with `sourceAttrs(figure)`. `Num` writes
`data-source-file`, `data-source-field`, `data-value` (unrounded) and `data-status`. A number
that is not in a dataset is not shown, including in headings, readings and captions: build
such sentences from figures with the formatters.

`import { Num } from "../../ui"`

| Prop | Type | Default | Notes |
|---|---|---|---|
| figure | `Figure` | required | from `src/data/core.ts` |
| size | `"body" \| "large" \| "poster"` | `"body"` | poster is the answer figure |
| interval | boolean | false | adds "95% interval a to b" when lower and upper exist |
| intervalLabel | string | "95% interval" | |
| count | boolean | false | adds "23 of 8,000" when events and trials exist |
| digits, suffix, signed, bare | | | passed to `formatValue` |

Status rendering: `computed` value; `no_failure_observed` "No failure observed" with "0 of N" and
"upper bound x%"; `not_computed` outlined "Not computed"; `not_applicable` "Not applicable";
`unconverged` "No settled result". `figureText(figure, opts)` gives the same as plain text for
aria labels and SVG.

Formatters (`src/ui/format.ts`, all exported from `../../ui`): `formatUsdM` ("USD 4.53m"),
`formatShare` (fraction to "0.2875%", precision follows the source, capped by size),
`formatPp` ("+0.80 pp", value already in points), `formatCount` ("8,000"), `formatOutOf`
("23 of 8,000"), `formatDays` ("12 days"), `formatDay` ("Day 12"), `formatRatio`
(`formatRatio(1.4, 1, "x")` "1.4x"), `formatSeverity` ("5.83"), `formatValue(value, unit, opts)`,
`formatRange(lower, upper, unit, opts)` ("0.62 to 1.02 pp"), `UNIT_LABEL[unit]` for axis titles.
Negative values use a typographic minus.

## Selection and availability

`import { SelectionBar, useSelection, isAvailable, firstAvailable, DEFAULT_SELECTION, type Selection, type Availability } from "../../app/selection"`

- `useSelection()` returns `{ selection, setSelection(patch), search }`. The selection lives in
  the query string (`?fund=&funding=&market=&policy=`) and is carried by the navigation links,
  so it stays the same across views.
- Slugs and labels are in `src/ui/labels.ts`: `FUNDS`, `FUNDING`, `MARKETS`, `POLICIES`, with
  `fundLabel`, `fundingLabel`, `marketLabel`, `policyLabel`. Map dataset keys to these slugs in
  the data module; never show a dataset key.
- Default selection: reference fund, tightened funding, rate-stressed market, waterfall.
- `<SelectionBar availability={fn} dims={[...]} label="..." />`. `availability(candidate)`
  is called once per option with that option swapped into the current selection; return
  false when the dataset has no result for it. Such options show "Not computed" and cannot be
  chosen. Show only the dimensions the view varies (`dims`).
- If the current selection itself has no result (arrived by a shared link), the bar says so;
  the view shows `<Unavailable />` in place of the answer, or uses
  `firstAvailable(selection, availability, dims)` to choose what to display. Never show a
  substitute result as if it were the selected one.

## Components (`import { ... } from "../../ui"`)

- `Statement` `{ question, level?: 1|2, answer?, caption?, controls?, children?, id? }`. Question at most 8 words.
- `Band` `{ tone?: "field"|"deep"|"ground"|"ink", as?, label?, labelledBy?, flush?, children }`. On `field` and `ink`, text, rules and keys switch to light values automatically.
- `HeadroomLine` `{ above, below, label?, crossed?, aboveLabel?, belowLabel? }`. Resources above, obligations below; `crossed` turns the lower region to shortfall.
- `Segmented` `{ legend, hideLegend?, name, value, options: {value,label,disabled?,note?}[], onChange }` (native radios).
- `Select` `{ label, hideLabel?, value, options, onChange }` (native select; disabled options read "(Not computed)").
- `DataTable` `{ caption, hideCaption?, columns: {key, header, align?, render?, num?}[], rows, rowKey, note? }`. First column is the row header; Figure cells render through `Num`; scrolls in its own focusable region; first column sticky under 768px.
- `Disclosure` `{ summary, open?, children }`.
- `Notice` `{ title?, tone?: "limit"|"fail"|"field", children }`. For limits and caveats beside the result.
- `Placeholder` `{ shape?: "statement"|"chart"|"table"|"lines" }`, `Unavailable` `{ children? }`, `Empty` `{ children }`, `LoadError` `{ children? }`, `DatasetGate` `{ state, shape?, children: (data) => ReactNode }`.
- `Swatch` `{ state: "free"|"pledged"|"owed"|"fail"|"none" }`, always followed by words.
- Labels: `STATE_LABEL`, `FUNDS`, `FUNDING`, `MARKETS`, `POLICIES` and the label functions.

## Charts (`import { ... } from "../../charts"`)

Every chart takes `title` and `reading` (one sentence saying what it shows), draws axes with
units, labels series directly and offers a data table. Domains (horizon, maxima) come from data.

- `ChartFrame` `{ title, reading, height?, margin?, minWidth?, table?, keys?, level?, children: (dims) => svg }` for anything custom. Below `minWidth` the chart scrolls inside a focusable region.
- `IntervalDotPlot` `{ title, reading, rows: {key,label,policy?,figure}[], xLabel?, xMax?, scale?: "linear"|"sqrt", count?, digits?, table? }`. Incidence with intervals across policies; "No failure observed" draws a dashed line to the bound; "Not computed" an outlined empty row.
- `ResourceBars` `{ title, reading, bars: {key,label,above: Segment[], below: Segment[]}[], yLabel?, lineLabel?, segmentLabels? }`, `Segment = {key,label,state,figure}`. Free solid, pledged hatched, obligations graphite, shortfall vermilion, all on the headroom line.
- `DayTimeline` `{ title, reading, horizon, headroom: {day,figure}[], flows?: {day,inflow?,outflow?}[], deadlines?: {day,label}[], failureDay?, yLabel?, lineLabel? }`.
- `SurvivalCurve` `{ title, reading, series: {policy,label?,points:{day,figure}[]}[], horizon, measure?: "surviving"|"failed", yDomain?, yLabel? }`.
- `Distribution` `{ title, reading, bins: {x0,x1,figure}[], xUnit, xLabel?, yLabel?, threshold?, markers?: {label,figure}[] }`.
- `HeatGrid` `{ title, reading, rows, cols, cells: {row,col,kind,figure?}[], rowTitle, colTitle, domain?, showValues? }`; kinds `"severity" | "flat" | "none-found" | "not-computed" | "unconverged"`. Keep column labels short.
- `SmallMultiples` `{ items: {key,title?,content}[], label, minWidth? }`. Pass the same domain (for example `xMax`) to every panel.
- Helpers: `AxisBottom`, `AxisLeft`, `HeadroomRule`, `PolicyMarker`, `MarkerPath`, `PolicyKey`, `StateKeys`, `POLICY_STYLE`, `STATE_FILL`. SVG patterns `url(#mb-hatch-pledged)`, `url(#mb-fail-flat)`, `url(#mb-hatch-none)` are defined once by the shell.

Policy series (hue, dash, marker): Never sells indigo solid circle; Waterfall plum long dash
square; Buffer olive short dash diamond; Borrowed buffer blue dash-dot triangle; Optimising
brown long-gap dash hollow ring. Use `POLICY_STYLE[policy]`, never new colours.

## Tokens (`src/styles/tokens.css`)

Colour: `--ground --ground-deep --ground-lift --ink --ink-soft --ink-muted --field --on-field
--on-field-soft --on-field-fail --state-free --state-free-text --state-pledged --state-owed
--state-fail --state-fail-text --state-fail-deep --state-none --headroom --rule --rule-soft
--focus --policy-never --policy-waterfall --policy-buffer --policy-borrowed --policy-optimising`.
Use `--state-fail` only for shortfall, failure and the headroom line; use `--state-fail-text`
for failure words on the ground. Type: `--font --width-expanded --width-wide --width-normal
--width-condensed --width-compressed --text-xs ... --text-2xl --text-poster --text-figure`.
Space: `--space-1` to `--space-9`, `--gutter`, `--measure`, `--page-max`. Motion: `--ease-out
--dur-press --dur-state --dur-reveal`. Radius is 0 everywhere; no shadows, gradients or glows.

Motion only to explain a change of selection or state: 150 to 250ms, transform and opacity,
`var(--ease-out)`; hover styles inside `@media (hover: hover) and (pointer: fine)`; add
`data-motion="move"` to anything that moves so reduced motion keeps only opacity.

## Copy rules in brief

1. No pronouns: "The fund posts margin", "Select a policy".
2. No engineering, software or research words: not "simulation run", "dataset", "parameter",
   "algorithm", "validation", "test", "code", "JSON", "pipeline", "experiment". Say "trials" or
   "simulated 30-day outcomes" (with the horizon from data). No equations or symbols.
3. No internal identifiers: use the labels in `labels.ts` only.
4. No mention of how the site or its figures were produced, of process, approvals or authorship; no marketing words or superlatives.
5. Results are modelled, for a synthetic fund under stated assumptions. Zero failures is
   "No failure observed" with its bound. A missed payment (liquidity failure) is never called
   insolvency. Reverse stress gives "the least severe failing shock found by the search";
   "No failure found within the searched range" is never "cannot fail". Not computed stays
   "Not computed". Reproduction checks are sample-based.
6. No em or en dashes. Real quotation marks. Units and horizon stated. Counts as "23 of 8,000".
7. Headings at most 8 words, paragraphs about 40 words at most. No section numbers,
   eyebrows, scroll cues, version labels or decorative dots.
