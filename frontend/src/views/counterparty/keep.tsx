/*
  Hyphenated words ("close-out", "10-day", "fat-tailed", "wrong-way") never break at the hyphen.

  keepHyphens(text)    nodes: each hyphenated word in a span that does not wrap (.counterparty-keep)
  joinHyphens(text)    a string, for props that take only text: a word joiner (U+2060, invisible)
                       on each side of the hyphen forbids a line break there. The body font has no
                       non-breaking hyphen glyph, so U+2011 would fall back to another font.
*/
import { Fragment, type ReactNode } from "react";

const HYPHENATED = /(\S*\w-\w\S*)/g;

export function keepHyphens(text: string): ReactNode {
  return text.split(HYPHENATED).map((part, i) =>
    i % 2 ? (
      <span key={i} className="counterparty-keep">
        {part}
      </span>
    ) : (
      <Fragment key={i}>{part}</Fragment>
    ),
  );
}

export function joinHyphens(text: string): string {
  return text.replace(/(\w)-(?=\w)/g, "$1⁠-⁠");
}
