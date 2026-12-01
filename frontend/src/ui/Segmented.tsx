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

  When the options do not fit on one line the track wraps onto further lines, so every option
  stays visible (no hidden scroller).
*/
import { useLayoutEffect, useRef, useState } from "react";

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

/** True when the options, laid out on one line, are wider than the space the group has. */
function useWraps(options: SegmentedOption[]) {
  const box = useRef<HTMLFieldSetElement>(null);
  const track = useRef<HTMLDivElement>(null);
  const [wraps, setWraps] = useState(false);
  const labels = options.map((o) => `${o.label}|${o.note ?? ""}`).join("/");

  useLayoutEffect(() => {
    const outer = box.current;
    const inner = track.current;
    if (!outer || !inner) return;
    const check = () => {
      // Width on one line: the labels, the hairlines between them and the track's frame.
      // Measured from the labels so the result does not depend on the current layout.
      const items = Array.from(inner.querySelectorAll<HTMLElement>(".mb-seg__label"));
      const natural = items.reduce((sum, el) => sum + el.offsetWidth, 0) + Math.max(0, items.length - 1) + 4;
      // Room: the content width of the group's container (the group may take all of it).
      const parent = outer.parentElement;
      let room = outer.clientWidth;
      if (parent) {
        const cs = getComputedStyle(parent);
        room = Math.max(room, parent.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight));
      }
      const next = natural > room + 0.5;
      setWraps((prev) => (prev === next ? prev : next));
    };
    check();
    const ro = new ResizeObserver(check);
    ro.observe(outer);
    if (outer.parentElement) ro.observe(outer.parentElement);
    document.fonts?.ready.then(check).catch(() => undefined);
    return () => ro.disconnect();
  }, [labels]);

  return { box, track, wraps };
}

export function Segmented({ legend, hideLegend = false, name, value, options, onChange }: SegmentedProps) {
  const { box, track, wraps } = useWraps(options);
  return (
    <fieldset ref={box} className="mb-seg">
      <legend className={hideLegend ? "mb-visually-hidden" : "mb-seg__legend"}>{legend}</legend>
      <div ref={track} className="mb-seg__track" data-wrap={wraps || undefined}>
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
