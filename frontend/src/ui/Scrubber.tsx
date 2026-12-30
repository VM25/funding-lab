/*
  Scrubber: a day slider for day-by-day series, with previous, next and play. Built on a native
  range input, so arrow keys, Page Up and Down, Home and End work; the visible thumb follows on a
  spring (instant under reduced motion). Play steps one day at a time and stops at the last day;
  nothing loops.

  <Scrubber value={day} min={0} max={30} onChange={setDay} />
  <Scrubber value={day} max={30} onChange={setDay} markers={[{ day: 10, label: "Payment missed", tone: "stress" }]} />

  Props
    value, onChange   the current day
    min, max          range (default 0 to 30)
    label             accessible name (default "Business day")
    interval          milliseconds per day while playing (default 450)
    markers           { day, label, tone?: "stress" | "plain" }[]: ticks above the rail with a
                      readable name (a missed payment is "stress", drawn ember); labels
                      that would meet step up to a second lane
    ticks             days that carry a number under the rail (default every 5)
*/
import { CaretLeftIcon, CaretRightIcon, PauseIcon, PlayIcon } from "@phosphor-icons/react";
import { motion, useReducedMotion, useSpring, useTransform } from "motion/react";
import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { formatCount } from "./format";

export type ScrubberMarker = { day: number; label: string; tone?: "stress" | "plain" };

type ScrubberProps = {
  value: number;
  onChange: (day: number) => void;
  min?: number;
  max?: number;
  label?: string;
  interval?: number;
  markers?: ScrubberMarker[];
  ticks?: number[];
  className?: string;
};

export function Scrubber({
  value,
  onChange,
  min = 0,
  max = 30,
  label = "Business day",
  interval = 450,
  markers = [],
  ticks,
  className,
}: ScrubberProps) {
  const id = useId();
  const reduce = useReducedMotion();
  const [playing, setPlaying] = useState(false);
  const span = Math.max(1, max - min);
  const pct = Math.min(100, Math.max(0, ((value - min) / span) * 100));

  const spring = useSpring(pct, reduce ? { duration: 0, bounce: 0 } : { stiffness: 420, damping: 38, mass: 0.6 });
  useEffect(() => {
    if (reduce) spring.jump(pct);
    else spring.set(pct);
  }, [pct, reduce, spring]);
  const carriage = useTransform(spring, (p) => `translateX(${p}%)`);

  useEffect(() => {
    if (!playing) return;
    if (value >= max) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => onChange(Math.min(max, value + 1)), interval);
    return () => window.clearTimeout(timer);
  }, [playing, value, max, interval, onChange]);

  const play = () => {
    if (playing) return setPlaying(false);
    if (value >= max) onChange(min);
    setPlaying(true);
  };

  const tickDays = ticks ?? Array.from({ length: span + 1 }, (_, i) => min + i).filter((d) => d === min || d === max || d % 5 === 0);
  const position = (d: number) => `${((d - min) / span) * 100}%`;
  // Marker labels that would meet on the rail rise to a second lane (a third if need be). A
  // marker's stem never runs through a label in a lane below it, nor another stem through its label.
  const rail = useRef<HTMLDivElement>(null);
  const [lanes, setLanes] = useState<number[]>([]);
  const markerKey = markers.map((m) => `${m.day}:${m.label}`).join("|");
  useLayoutEffect(() => {
    const el = rail.current;
    if (!el) return;
    const place = () => {
      const items = [...el.querySelectorAll<HTMLElement>(".mb-scrubber__marker")].map((m, i) => {
        const r = m.querySelector(".mb-scrubber__marker-label")!.getBoundingClientRect();
        return { i, left: r.left, right: r.right, x: m.getBoundingClientRect().left + 1 };
      });
      const placed: ((typeof items)[number] & { lane: number })[] = [];
      [...items].sort((a, b) => a.x - b.x).forEach((it) => {
        let lane = 0;
        const clear = (p: (typeof placed)[number]) =>
          p.lane === lane
            ? p.right + 6 <= it.left || it.right + 6 <= p.left
            : p.lane < lane
              ? it.x < p.left - 2 || it.x > p.right + 2
              : p.x < it.left - 2 || p.x > it.right + 2;
        while (lane < 2 && !placed.every(clear)) lane += 1;
        placed.push({ ...it, lane });
      });
      const next = items.map((it) => placed.find((p) => p.i === it.i)!.lane);
      setLanes((prev) => (prev.length === next.length && prev.every((l, k) => l === next[k]) ? prev : next));
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(el);
    return () => ro.disconnect();
  }, [markerKey, min, max]);
  const laneCount = Math.max(1, ...lanes.map((l) => l + 1));

  return (
    <div className={["mb-scrubber", className].filter(Boolean).join(" ")}>
      <div className="mb-scrubber__controls">
        <button
          type="button"
          className="mb-button mb-button--quiet mb-button--icon"
          aria-label="Previous day"
          disabled={value <= min}
          onClick={() => {
            setPlaying(false);
            onChange(Math.max(min, value - 1));
          }}
        >
          <CaretLeftIcon size={16} weight="bold" aria-hidden />
        </button>
        <button
          type="button"
          className="mb-button mb-button--quiet mb-button--icon"
          aria-label={playing ? "Pause" : "Play day by day"}
          aria-pressed={playing}
          onClick={play}
        >
          {playing ? <PauseIcon size={16} weight="fill" aria-hidden /> : <PlayIcon size={16} weight="fill" aria-hidden />}
        </button>
        <button
          type="button"
          className="mb-button mb-button--quiet mb-button--icon"
          aria-label="Next day"
          disabled={value >= max}
          onClick={() => {
            setPlaying(false);
            onChange(Math.min(max, value + 1));
          }}
        >
          <CaretRightIcon size={16} weight="bold" aria-hidden />
        </button>
        <p className="mb-scrubber__readout" aria-hidden="true">
          <span>Day</span> <span className="mb-figure">{formatCount(value)}</span>
          <span className="mb-scrubber__of"> of {formatCount(max)}</span>
        </p>
      </div>

      <div className="mb-scrubber__rail" ref={rail} data-lanes={laneCount}>
        {markers.map((m, i) => (
          <span
            key={`${m.day}-${m.label}`}
            className={`mb-scrubber__marker mb-scrubber__marker--${m.tone ?? "plain"}`}
            style={{ left: position(m.day) }}
            data-lane={lanes[i] ?? 0}
            data-edge={(m.day - min) / span > 0.7 ? "end" : (m.day - min) / span < 0.3 ? "start" : "middle"}
          >
            <span className="mb-scrubber__marker-label">{m.label}</span>
          </span>
        ))}
        <span className="mb-scrubber__line" aria-hidden="true" />
        {Array.from({ length: span + 1 }, (_, i) => (
          <span key={i} className="mb-scrubber__day" style={{ left: position(min + i) }} aria-hidden="true" />
        ))}
        <span className="mb-scrubber__track" aria-hidden="true">
          <motion.span className="mb-scrubber__carriage" style={{ transform: carriage }}>
            <span className="mb-scrubber__thumb" />
          </motion.span>
        </span>
        <label className="mb-visually-hidden" htmlFor={id}>
          {label}
        </label>
        <input
          id={id}
          className="mb-scrubber__input"
          type="range"
          min={min}
          max={max}
          step={1}
          value={value}
          aria-valuetext={`Day ${value} of ${max}`}
          onChange={(e) => {
            setPlaying(false);
            onChange(Number(e.target.value));
          }}
        />
      </div>
      <div className="mb-scrubber__ticks" aria-hidden="true">
        {tickDays.map((d) => (
          <span key={d} className="mb-figure" style={{ left: position(d) }}>
            {d}
          </span>
        ))}
      </div>
    </div>
  );
}
