/*
  Figured: a published sentence whose numbers are {name} placeholders. Each placeholder is
  replaced by the Figure of the same name, through Num, so every number keeps its source
  attributes. Nothing is typed into the sentence. A sentence that names a step of the work is
  shown in the plain words of plainSentence (copy.ts), placeholders unchanged.
*/
import type { Figure } from "../../data/core";
import type { MethodBlock, MethodParagraph } from "../../data/methodology";
import { Num, exactDecimals } from "../../ui";
import { plainSentence } from "./copy";

type NumSize = "body" | "large" | "poster";

/** Formatting chosen from the figure and the words before it, never from a typed value. */
export function optionsFor(figure: Figure, before = "") {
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

export type Part = { kind: "text" | "figure"; value: string };

export function figuredParts(text: string): Part[] {
  const parts: Part[] = [];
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
  const parts = figuredParts(text ?? plainSentence(paragraph.text));
  let before = "";
  return (
    <>
      {parts.map((p, i) => {
        if (p.kind === "text") {
          before = p.value;
          return <span key={i}>{p.value}</span>;
        }
        const figure = paragraph.figures[p.value];
        if (!figure) return <span key={i} className="methodology-missing">Not computed</span>;
        return <Num key={i} figure={figure} size={size} {...optionsFor(figure, before)} />;
      })}
    </>
  );
}

/** A figure on its own, formatted by the same rules as inside a sentence. */
export function FigureNum({ figure, size = "body", className }: { figure: Figure; size?: NumSize; className?: string }) {
  return <Num figure={figure} size={size} className={className} {...optionsFor(figure)} />;
}

/** A figure of a block by its placeholder name, from whichever paragraph carries it. */
export function blockFigure(block: MethodBlock | undefined, name: string): Figure | undefined {
  return block?.paragraphs.find((p) => name in p.figures)?.figures[name];
}

/** Splits "Term: meaning" at the first colon, for published sentences written that way. */
export function splitTerm(text: string): { term: string; rest: string } | undefined {
  const at = text.indexOf(": ");
  if (at <= 0 || at > 48) return undefined;
  return { term: text.slice(0, at), rest: text.slice(at + 2) };
}

export function upperFirst(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

/** A sentence-led paragraph, figures through Num. */
export function Para({ paragraph, text, className }: { paragraph: MethodParagraph; text?: string; className?: string }) {
  return (
    <p className={className}>
      <Figured paragraph={paragraph} text={text} />
    </p>
  );
}
