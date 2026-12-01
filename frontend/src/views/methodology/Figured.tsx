/*
  Figured: renders a dataset sentence whose numbers are {name} placeholders. Each placeholder
  is replaced by the Figure of the same name, through Num, so the number keeps its source
  attributes. Nothing is typed into the sentence.
*/
import type { Figure } from "../../data/core";
import type { MethodParagraph } from "../../data/methodology";
import { Num, exactDecimals } from "../../ui";

type NumSize = "body" | "large" | "poster";

/** Formatting chosen from the figure and the words around it, never from a typed value. */
function optionsFor(figure: Figure, before: string) {
  const v = figure.value;
  if (v === null) return {};
  switch (figure.unit) {
    case "usd_m":
      return { digits: exactDecimals(v, 6) };
    case "ratio":
      return { digits: Math.max(1, exactDecimals(v, 2)), suffix: "x" };
    case "days":
      // "on day {x}" reads as a day number, not a duration
      return /\bday\s$/i.test(before) ? { bare: true } : {};
    default:
      return {};
  }
}

const TOKEN = /\{(\w+)\}/g;

export function figuredParts(text: string): { kind: "text" | "figure"; value: string }[] {
  const parts: { kind: "text" | "figure"; value: string }[] = [];
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    const at = m.index ?? 0;
    if (at > last) parts.push({ kind: "text", value: text.slice(last, at) });
    parts.push({ kind: "figure", value: m[1] });
    last = at + m[0].length;
  }
  if (last < text.length) parts.push({ kind: "text", value: text.slice(last) });
  return parts;
}

export function Figured({ paragraph, text, size = "body" }: { paragraph: MethodParagraph; text?: string; size?: NumSize }) {
  const parts = figuredParts(text ?? paragraph.text);
  let before = "";
  return (
    <>
      {parts.map((p, i) => {
        if (p.kind === "text") {
          before = p.value;
          return <span key={i}>{p.value}</span>;
        }
        const figure = paragraph.figures[p.value];
        if (!figure) return <span key={i} className="methodology__missing">Not computed</span>;
        return <Num key={i} figure={figure} size={size} {...optionsFor(figure, before)} />;
      })}
    </>
  );
}

/** A figure shown on its own, with the same formatting rules as inside a sentence. */
export function FigureNum({ figure, size = "body", className }: { figure: Figure; size?: NumSize; className?: string }) {
  return <Num figure={figure} size={size} className={className} {...optionsFor(figure, "")} />;
}
