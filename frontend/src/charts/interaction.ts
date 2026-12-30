/*
  Shared interaction and layout helpers.

  useWidth()                                  [ref, width] of an element via ResizeObserver
  useActive(count, controlled?, onChange?)   the mark under the pointer or keyboard focus,
                                              controlled when `controlled` is passed (number or null)
  stepKey(event, index, count, opts)         arrow-key movement between marks; returns the new
                                              index, null for Escape, or undefined when the key
                                              is not handled
  textWidth(text, sizePx, mono?)             width of a label (mono: the condensed figure face)
  wrapText(text, maxWidth, sizePx, lines)    a label broken into lines for narrow layouts
  dodge(items, gap, lo, hi)                  vertical positions for direct labels without overlap
  nearestIndex(values, x)                    index of the value closest to x

  Keyboard movement is instant on purpose: an action repeated many times a minute is never
  animated.
*/
import { useCallback, useLayoutEffect, useRef, useState, type KeyboardEvent, type RefObject } from "react";

/** Width of an element, kept current with a ResizeObserver. */
export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => setWidth(Math.floor(el.clientWidth));
    read();
    const ro = new ResizeObserver(read);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

export function useActive(
  count: number,
  controlled?: number | null,
  onChange?: (index: number | null) => void,
): [number | null, (index: number | null) => void] {
  const [own, setOwn] = useState<number | null>(null);
  const isControlled = controlled !== undefined;
  const value = isControlled ? controlled : own;
  const set = useCallback(
    (index: number | null) => {
      const next = index === null ? null : Math.max(0, Math.min(count - 1, index));
      if (!isControlled) setOwn(next);
      onChange?.(next);
    },
    [count, isControlled, onChange],
  );
  return [value !== null && value >= count ? null : value, set];
}

type StepOptions = {
  /** Columns of a grid: up and down move by a row. */
  columns?: number;
  /** Index to start from when nothing is active yet. */
  start?: number;
  /** Up and down move by one as well (a one-dimensional list drawn vertically). */
  vertical?: boolean;
};

export function stepKey(event: KeyboardEvent, index: number | null, count: number, opts: StepOptions = {}): number | null | undefined {
  if (count <= 0) return undefined;
  const from = index ?? opts.start ?? -1;
  const cols = opts.columns ?? 0;
  const first = from < 0;
  let next: number | null | undefined;
  switch (event.key) {
    case "ArrowRight":
      next = first ? 0 : from + 1;
      break;
    case "ArrowLeft":
      next = first ? 0 : from - 1;
      break;
    case "ArrowDown":
      next = first ? 0 : cols ? from + cols : opts.vertical ? from + 1 : from + 1;
      break;
    case "ArrowUp":
      next = first ? 0 : cols ? from - cols : from - 1;
      break;
    case "PageDown":
      next = first ? 0 : from + (cols || 5);
      break;
    case "PageUp":
      next = first ? 0 : from - (cols || 5);
      break;
    case "Home":
      next = 0;
      break;
    case "End":
      next = count - 1;
      break;
    case "Escape":
      next = null;
      break;
    default:
      return undefined;
  }
  event.preventDefault();
  if (next === null) return null;
  return Math.max(0, Math.min(count - 1, next));
}

let ctx: CanvasRenderingContext2D | null | undefined;

/** Width of a label in px. Sans text is measured; mono figures use the condensed advance. */
export function textWidth(text: string, size = 12, mono = false): number {
  if (ctx === undefined) {
    ctx = typeof document !== "undefined" ? document.createElement("canvas").getContext("2d") : null;
  }
  if (!ctx) return text.length * size * (mono ? 0.62 : 0.55);
  if (mono) {
    // Canvas cannot set the condensed width axis of .mb-figure (wdth 87.5, -0.03em tracking),
    // so the regular advance is measured and narrowed the same way.
    ctx.font = `400 ${size}px "Martian Mono Variable", ui-monospace, Menlo, monospace`;
    return ctx.measureText(text).width * 0.9 + 2;
  }
  ctx.font = `500 ${size}px "Host Grotesk Variable", "Helvetica Neue", Arial, sans-serif`;
  return ctx.measureText(text).width;
}

/** Break a label into at most `maxLines` lines of `maxWidth` px; the last line ends in "..." when cut. */
export function wrapText(text: string, maxWidth: number, size = 12, maxLines = 2): string[] {
  const words = text.split(" ");
  const lines: string[] = [];
  let line = "";
  for (let i = 0; i < words.length; i += 1) {
    const next = line ? `${line} ${words[i]}` : words[i];
    if (textWidth(next, size) <= maxWidth || !line) line = next;
    else {
      lines.push(line);
      line = words[i];
      if (lines.length === maxLines - 1) {
        let rest = words.slice(i).join(" ");
        if (textWidth(rest, size) > maxWidth) {
          while (rest.length > 1 && textWidth(`${rest}...`, size) > maxWidth) rest = rest.slice(0, -1);
          rest = `${rest.trimEnd()}...`;
        }
        lines.push(rest);
        return lines;
      }
    }
  }
  if (line) lines.push(line);
  return lines;
}

/** Spread label positions apart by at least `gap`, keeping them inside [lo, hi] and in order. */
export function dodge(ys: number[], gap: number, lo: number, hi: number): number[] {
  const order = ys.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y);
  const out = order.map((o) => o.y);
  for (let k = 1; k < out.length; k += 1) out[k] = Math.max(out[k], out[k - 1] + gap);
  const overflow = out.length ? out[out.length - 1] - hi : 0;
  if (overflow > 0) for (let k = 0; k < out.length; k += 1) out[k] -= overflow;
  for (let k = 0; k < out.length; k += 1) out[k] = Math.max(out[k], k === 0 ? lo : out[k - 1] + gap);
  const result = new Array<number>(ys.length);
  order.forEach((o, k) => (result[o.i] = out[k]));
  return result;
}

export function nearestIndex(values: number[], x: number): number {
  let best = 0;
  let dist = Infinity;
  values.forEach((v, i) => {
    const d = Math.abs(v - x);
    if (d < dist) {
      dist = d;
      best = i;
    }
  });
  return best;
}
