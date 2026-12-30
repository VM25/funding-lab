/*
  Switch: a segmented single choice built on native radio inputs, so arrow keys, focus and
  disabled handling come from the browser. The selected segment is marked by an inset fill
  that slides between options (200ms; instant under reduced motion). Not a pill.

  <Switch legend="Lender behaviour" value={v} onChange={setV}
    options={[{ value: "normal", label: "Normal" }, { value: "severe", label: "Severe", disabled: true }]} />

  Props
    legend      visible label above the segments (required: the accessible name)
    hideLegend  keep the legend for assistive technology only
    name        radio group name (default: a generated unique name)
    value, onChange
    options     { value, label, disabled?, note? }[]
                A disabled option stays visible with its note (default "Not computed") and
                cannot be chosen.
    stack       "auto" (default: segments become a vertical list under 480px when there are
                more than three) | "always" | "never"
*/
import { motion, useReducedMotion } from "motion/react";
import { useId } from "react";

export type ChoiceOption = {
  value: string;
  label: string;
  short?: string;
  disabled?: boolean;
  note?: string;
};

type SwitchProps = {
  legend: string;
  hideLegend?: boolean;
  name?: string;
  value: string;
  options: ChoiceOption[];
  onChange: (value: string) => void;
  stack?: "auto" | "always" | "never";
  className?: string;
};

export function Switch({ legend, hideLegend = false, name, value, options, onChange, stack = "auto", className }: SwitchProps) {
  const auto = useId();
  const group = name ?? `sw${auto.replace(/[^a-zA-Z0-9]/g, "")}`;
  const reduce = useReducedMotion();
  const stackMode = stack === "auto" ? (options.length > 3 ? "auto" : "never") : stack;
  return (
    <fieldset className={["mb-seg", className].filter(Boolean).join(" ")} data-stack={stackMode}>
      <legend className={hideLegend ? "mb-visually-hidden" : "mb-control-label"}>{legend}</legend>
      <div className="mb-seg__track">
        {options.map((o) => {
          const id = `${group}-${o.value}`;
          const checked = value === o.value;
          return (
            <span key={o.value} className="mb-seg__item" data-disabled={o.disabled || undefined}>
              <input
                className="mb-seg__input"
                type="radio"
                id={id}
                name={group}
                value={o.value}
                checked={checked}
                disabled={o.disabled}
                onChange={() => onChange(o.value)}
              />
              <label className="mb-seg__label" htmlFor={id}>
                {checked && (
                  <motion.span
                    className="mb-seg__mark"
                    layoutId={`${group}-mark`}
                    transition={reduce ? { duration: 0 } : { duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
                    aria-hidden="true"
                  />
                )}
                <span className="mb-seg__text">{o.label}</span>
                {o.disabled && <span className="mb-seg__note">{o.note ?? "Not computed"}</span>}
              </label>
            </span>
          );
        })}
      </div>
    </fieldset>
  );
}
