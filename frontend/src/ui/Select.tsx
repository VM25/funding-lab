/*
  Select: a styled native select with a visible label above it.
  Disabled options read "<label> (Not computed)" and cannot be chosen.

  <Select label="Fund" value={v} onChange={setV} options={[{ value, label, disabled?, note? }]} />
*/
import { useId } from "react";
import type { SegmentedOption } from "./Segmented";

type SelectProps = {
  label: string;
  hideLabel?: boolean;
  value: string;
  options: SegmentedOption[];
  onChange: (value: string) => void;
};

export function Select({ label, hideLabel = false, value, options, onChange }: SelectProps) {
  const id = useId();
  return (
    <div className="mb-select">
      <label htmlFor={id} className={hideLabel ? "mb-visually-hidden" : "mb-select__label"}>
        {label}
      </label>
      <span className="mb-select__box">
        <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
          {options.map((o) => (
            <option key={o.value} value={o.value} disabled={o.disabled}>
              {o.disabled ? `${o.label} (${o.note ?? "Not computed"})` : o.label}
            </option>
          ))}
        </select>
      </span>
    </div>
  );
}
