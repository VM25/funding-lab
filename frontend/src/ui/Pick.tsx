/*
  Pick: a native select with its label above. Disabled options read "<label> (Not computed)"
  and cannot be chosen. Use for more than four options or long labels; Switch otherwise.

  <Pick label="Policy" value={v} onChange={setV} options={[{ value, label, disabled?, note? }]} />

  Props
    label, hideLabel, value, onChange, options (ChoiceOption[] from Switch)
    width   "auto" (default, sized to the content) | "full"
*/
import { CaretDownIcon } from "@phosphor-icons/react";
import { useId } from "react";
import type { ChoiceOption } from "./Switch";

type PickProps = {
  label: string;
  hideLabel?: boolean;
  value: string;
  options: ChoiceOption[];
  onChange: (value: string) => void;
  width?: "auto" | "full";
  className?: string;
};

export function Pick({ label, hideLabel = false, value, options, onChange, width = "auto", className }: PickProps) {
  const id = useId();
  return (
    <div className={["mb-select", width === "full" ? "mb-select--full" : "", className].filter(Boolean).join(" ")}>
      <label htmlFor={id} className={hideLabel ? "mb-visually-hidden" : "mb-control-label"}>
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
        <CaretDownIcon className="mb-select__caret" size={14} weight="bold" aria-hidden />
      </span>
    </div>
  );
}
