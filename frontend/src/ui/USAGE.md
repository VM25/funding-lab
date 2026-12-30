# Component kit: usage for view builders

Every component is exported from `src/ui/index.ts`. In a view folder:

```tsx
import { Opening, Section, Metric, Comparison, Tally, Switch, Pick, Button, LinkButton, Scrubber,
  DataTable, Disclosure, Note, Loading, Unavailable, Empty, LoadError, DatasetGate, Reveal,
  Num, sourceAttrs, figureText, glossShare, formatUsdM, policyStroke, markerPath, POLICY_MARKER,
  type Column } from "../../ui";
import { useSelection, SelectionBar, conditionsText, nearestAvailable, type Selection } from "../../app/selection";
```

The live gallery of every component with real figures is at `/_system` (source: `src/views/system/index.tsx`).
Copy usage from there.

## Rules in brief

- One theme. Colour only from `src/styles/tokens.css`. Ember (`--ember`) means stress, shortfall, a missed
  payment; also the single primary action and the current-view marker. Liquid (`--liquid`) means cash and
  securities free to use. Everything else is a tint of bone: `--chart-ink-1` to `--chart-ink-4`.
  Pledged collateral is hatched (`--hatch`, `.mb-hatch`, or an SVG pattern from `--hatch-*`).
  Policies differ by dash and marker (`policyStroke`, `markerPath`, `POLICY_MARKER`), never by hue.
  Reverse-stress severity: `--sev-1` (most fragile) to `--sev-5` (most resilient); text inside a cell
  uses `--sev-N-text` on steps 1 to 3 only.
- Type: Host Grotesk for all words. Martian Mono condensed (`.mb-figure`) only for numbers.
- Never box content: no cards, panels, tiles or bordered containers. Group by space and alignment; a 1px
  `--line` rule sparingly (`<Section rule>`). Controls share `--radius` (8px).
- Every view opens with `<Opening>`: a question as h1 (two lines at most at desktop, at most 8 words),
  at most 20 words of supporting text, and the answer as a real interactive visual in the first viewport.
- Below: `<Section>`s, each doing one job, in different layout families (`aside`, `wide`, `stack`,
  `split`). Do not repeat a family down a page. Section spacing is built in (`--section-gap`).
- No eyebrows above headings, no section numbers, no decorative dots, no legend strips of coloured dots
  (label charts directly), no scroll cues, no step labels.
- Copy: no pronouns (we, our, you, it, its, they, their...), no software or research words (dataset,
  simulation run, parameter, test, code...), no internal identifiers, no em or en dash characters,
  headings at most 8 words, paragraphs at most about 30 words. Every result is modelled for a synthetic
  institution. A liquidity failure is never insolvency. Reverse-stress results are the least severe failing
  shock found by the search.
- Traceability: every number is a dataset Figure rendered through `Num`, `Metric`, `Comparison`,
  `DataTable` or an element carrying `{...sourceAttrs(figure)}`. Parts of a figure pass a part:
  `sourceAttrs(fig, "count" | "interval" | "bound" | "gloss")`. Never type a result. Format only with
  `format.ts`. Not computed reads "Not computed"; zero failures read "No failure observed" with the trial
  count and upper bound; an unmet amount under USD 1 reads "Negligible failure" (`isNegligibleUnmet`,
  `NEGLIGIBLE_TEXT`).
- Motion: entrances are built into `Opening` and `Section` (via `Reveal`). State changes 200ms on
  `--ease-out`. Buttons press to scale(0.97). Nothing loops. Under reduced motion only opacity changes.
  Hover effects only inside `@media (hover: hover) and (pointer: fine)`.

## Opening

```tsx
<Opening
  title="When does the fund miss a payment?"
  lede="Failure incidence over 30 business days, by lender behaviour and policy."
  conditions={<SelectionBar availability={available} />}
  answer={<YourAnswerChart />}
  actions={<LinkButton to="/reverse-stress">Reverse stress</LinkButton>}
  aside={<Metric label="..." figure={fig} />}
  layout="split"            // "split" (copy left 5/12, answer right 7/12) | "stack"
/>
```
Classes: `.mb-opening`, `--split`, `--stack`, `__copy`, `__title`, `__lede`, `__actions`, `__aside`,
`__answer`, `__conditions`.

## Section

```tsx
<Section title="Who pays when a dealer defaults" reading="One sentence on what the content shows."
  layout="aside" side={<Switch ... />} id="default-loss">
  <YourChart />
</Section>
```
Props: `title`, `reading?`, `layout?: "stack" | "aside" | "wide" | "split"`, `side?` (aside only),
`rule?`, `reveal?` (default true), `id?`. `split` expects two children. Under 1024px `aside` stacks;
under 768px `split` stacks. Classes: `.mb-section`, `--stack|--aside|--wide|--split|--rule`, `__grid`,
`__head`, `__title`, `__reading`, `__side`, `__body`.

## Metric, Comparison, Tally

```tsx
<Metric label="Payment missed within 30 business days" figure={cell.failure.contractual} tally />
<Metric size="lead" label="..." figure={fig} tally compare={<Comparison title="Other policies" items={items} />} />
<Metric label="Lowest headroom, 1 trial in 20 ends lower" figure={cell.headroom.q05}
  gloss="Lowest point of free cash less overdue payments" />
<Metric label="Free cash at the close of day 5" figure={day.free_cash} tone="liquid" />
```
Props: `label`, `figure`, `gloss?: string | false` (auto for shares via `glossShare`), `detail?` (count
and interval, default true), `tone?: "auto" | "stress" | "liquid" | "plain"`, `size?: "standard" |
"lead"`, `tally?: boolean | 100 | 1000`, `visual?` (replaces the tally, e.g. a chart-kit TrialField),
`compare?`, `note?`, `noneText?` (words when no event was observed, for a measure whose event is
not a failure: `noneText="No insolvency observed"`), `digits`, `suffix`, `signed`.
Statuses: computed (mono figure), "No failure observed" (words, with count and upper bound),
"Not computed" (outlined, with `figure.note`), "Not applicable", "No settled result".
Classes: `.mb-metric`, `--standard|--lead`, `--stress|--liquid|--plain`, `__label`, `__head`,
`__figure`, `__words`, `__none`, `__gloss` (data-part gloss), `__detail` (data-part count, interval,
bound), `__compare`, `__note`.

`<Comparison items={[{ label, figure, current?, id? }]} title? />` a quiet list, current item in full
ink. Classes `.mb-compare`, `li.is-current`.

`<Tally figure={fig} per={1000 | 100} caption? />` one mark per 1,000 (or 100) outcomes: filled ember
at the estimate, outlined ember up to the 95% upper end, quiet bone otherwise. `tallyCounts(fig, per)`
gives the counts. Classes `.mb-tally`, `.mb-tally__m--fail|--partial|--bound|--bound-partial|--rest`.

`glossShare(fig, { noun })`: "about 1 in 5 trials", "fewer than 1 in 1,000 trials",
"none in 8,000 trials; at most about 1 in 2,700", "every trial". Show with `sourceAttrs(fig, "gloss")`.

## Conditions (shared selection)

```tsx
const { selection, setSelection, search } = useSelection();
<SelectionBar availability={(s) => index.has(key(s))} dims={["funding", "market", "policy"]} />
conditionsText(selection, dims)   // "Reference fund (...), tightened lending, rate-stressed market, waterfall policy"
```
Unchanged: URL query (`?fund=&funding=&market=&policy=`), `isAvailable`, `firstAvailable`,
`nearestAvailable`. Options without results read "(Not computed)" and are disabled. A deep link to an
uncomputed combination shows "Not computed for these conditions." and a button to the nearest computed
conditions. Under 768px the bar folds to one plain-words line with a "Change" button.
Classes: `.mb-conditions`, `__summary`, `__reading`, `__terms`, `__status`, `__way`, `.mb-term`.

## Switch and Pick

```tsx
<Switch legend="Lender behaviour" value={v} onChange={setV}
  options={[{ value: "normal", label: "Normal" }, { value: "severe", label: "Severe", disabled: true }]} />
<Pick label="Asset" value={v} onChange={setV} options={options} width="full" />
```
Switch: native radios; `hideLegend`, `name`, `stack?: "auto" | "always" | "never"`. Disabled options
stay visible with "Not computed" (or `note`). Classes `.mb-seg`, `__track`, `__item`, `__label`,
`__mark`, `__note`. Pick: native select; classes `.mb-select`, `--full`, `__box`, `__caret`.
`ChoiceOption = { value, label, short?, disabled?, note? }`. Shared label class `.mb-control-label`.

## Button and LinkButton

```tsx
<Button onClick={...}>Show all policies</Button>                 // variant "quiet" (default)
<Button variant="primary">...</Button>                           // one per view at most
<Button variant="plain">...</Button>
<Button icon aria-label="Next day"><CaretRightIcon /></Button>
<LinkButton to="/stress" variant="primary">Stress results</LinkButton>   // keeps ?selection
<LinkButton href="https://github.com/VM25/funding-lab">Repository</LinkButton>
```
Classes `.mb-button`, `--primary|--quiet|--plain|--icon`.

## Scrubber

```tsx
<Scrubber value={day} min={0} max={30} onChange={setDay}
  markers={[{ day: 10, label: "Payment missed", tone: "stress" }]} />
```
Props: `value`, `onChange`, `min?`, `max?`, `label?` ("Business day"), `interval?` (ms per day, 450),
`markers?`, `ticks?`. Arrow keys, Page Up/Down, Home, End; previous, play/pause, next. Play stops at the
last day. Classes `.mb-scrubber`, `__controls`, `__readout`, `__rail`, `__thumb`, `__marker--stress`,
`__ticks`.

## DataTable and Disclosure

```tsx
<Disclosure>                                    {/* summary defaults to "Exact figures" */}
  <DataTable caption="Failure incidence by policy" hideCaption columns={cols} rows={rows} rowKey="key"
    current={selection.policy} note="Shares of 8,000 trials." />
</Disclosure>
```
`Column<Row> = { key, header, align?, render?, num? }`; Figure cells render through Num; columns of
Figures right-align in mono. One rule under the header and one under the last row. First column sticky
under 768px. The caption is a paragraph above the scroll region (it wraps within the visible width) and
names the table and the region through `aria-labelledby`. Classes `.mb-table`, `__scroll`, `__caption`, `__note`, `tr.is-current`, `.is-num`;
`.mb-disclosure`, `__summary`, `__caret`, `__body`.

## Note

```tsx
<Note lead="Liquidity, not solvency">A payment can be missed while net asset value is positive.</Note>
<Note tone="stress" lead="Every trial fails">...</Note>
```
Classes `.mb-note`, `--plain|--stress`, `__lead`.

## States

```tsx
<DatasetGate state={useDataset<StressData>("stress")} shape="opening">{(data) => <View data={data} />}</DatasetGate>
<Loading shape="opening" | "chart" | "metric" | "table" | "lines" />
<Unavailable height={280}>No published result for these conditions.</Unavailable>
<Empty>No failure to show for these conditions.</Empty>
<LoadError />
```
`Placeholder` is another name for `Loading`. Classes `.mb-loading--*`, `.mb-unavailable`, `.mb-empty`,
`.mb-loaderror`.

## Reveal

```tsx
<Reveal>...</Reveal>                 // fades in once on entering the viewport
<Reveal as="li" delay={0.05}>...</Reveal>
```
`enterProps(reduce, step)` gives the staggered entrance used by Opening, for a custom opening.

## Charts: series and states

```tsx
<path d={d} fill="none" style={policyStroke(policy, policy === selection.policy)} />
<path d={markerPath(POLICY_MARKER[policy], x, y)} fill="var(--series-on)" />
```
Tokens: `--series-on`, `--series-off`, `--series-width`, `--series-width-on`, `--dash-<policy>`,
`--state-free|pledged|owed|fail`, `--chart-ink-1..4`, `--chart-grid`, `--chart-axis`, `--none-line`,
`--none-dash`, `--hatch*`, `--sev-1..5`, `--sev-N-text`. `<Swatch state="pledged" />` is a key placed
directly before a label in text or a table, never a legend strip.

## Page container

`.mb-page` gives the 82rem column with gutters, for content outside `Opening` and `Section`.
