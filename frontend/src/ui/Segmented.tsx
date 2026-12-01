/*
  Segmented: a single-choice control built on native radio inputs (arrow keys, focus and
  disabled handling come from the browser). Disabled options stay visible with their note.

  <Segmented legend="Funding" name="funding" value={v} onChange={setV}
    options={[{ value: "normal", label: "Normal" }, { value: "severe", label: "Severe", disabled: true, note: "Not computed" }]} />

  Props
    legend      visible group label (required: it is the accessible name)
    hideLegend  keep the legend for assistive technology only
    name        radio group name (unique on the page)
    value, onChange
    options     { value, label, short?, disabled?, note? }[]   (short is carried for callers; label is shown)
*/
export type SegmentedOption = {
  value: string;
  label: string;
  short?: string;
  disabled?: boolean;
  note?: string;
};

type SegmentedProps = {
  legend: string;
  hideLegend?: boolean;
  name: string;
  value: string;
  options: SegmentedOption[];
  onChange: (value: string) => void;
};

export function Segmented({ legend, hideLegend = false, name, value, options, onChange }: SegmentedProps) {
  return (
    <fieldset className="mb-seg">
      <legend className={hideLegend ? "mb-visually-hidden" : "mb-seg__legend"}>{legend}</legend>
      <div className="mb-seg__track">
        {options.map((o) => {
          const id = `${name}-${o.value}`;
          return (
            <span key={o.value} className="mb-seg__item" data-disabled={o.disabled || undefined}>
              <input
                className="mb-seg__input"
                type="radio"
                id={id}
                name={name}
                value={o.value}
                checked={value === o.value}
                disabled={o.disabled}
                onChange={() => onChange(o.value)}
              />
              <label className="mb-seg__label mb-press" htmlFor={id}>
                <span className="mb-seg__text">{o.label}</span>
                {o.note && <span className="mb-seg__note">{o.note}</span>}
              </label>
            </span>
          );
        })}
      </div>
    </fieldset>
  );
}
