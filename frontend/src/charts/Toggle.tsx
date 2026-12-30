/*
  ChartToggle: a chart's own small option switch (scale, variant). Buttons with aria-pressed
  in a labelled group; press feedback scale(0.97).

  <ChartToggle label="Scale" value={scale} onChange={setScale}
               options={[{ value: "linear", label: "Linear" }, { value: "sqrt", label: "Square root" }]} />
*/
import { useId } from "react";

type Option<T extends string> = { value: T; label: string; disabled?: boolean };

type ChartToggleProps<T extends string> = {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
};

export function ChartToggle<T extends string>({ label, value, options, onChange }: ChartToggleProps<T>) {
  const id = useId();
  return (
    <div className="mbc-options">
      <span id={id}>{label}</span>
      <div className="mbc-toggle" role="group" aria-labelledby={id}>
        {options.map((o) => (
          <button
            key={o.value}
            type="button"
            aria-pressed={o.value === value}
            disabled={o.disabled}
            onClick={() => onChange(o.value)}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}
