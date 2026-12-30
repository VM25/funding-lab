/*
  Section: one job per section, with the standard vertical rhythm (4.5rem to 7rem between
  sections). Never boxed. Each layout is a different family; do not repeat one down a page.

  <Section title="Who pays when a dealer defaults" reading="One sentence that says what the content shows.">
    ...content...
  </Section>

  Props
    title     h2, at most 8 words
    reading   optional one-line reading under the heading (at most about 30 words)
    layout    "stack" (default)   heading and reading above, content at reading width or wider
              "aside"             asymmetric two columns at 1024px and over: heading, reading and
                                  `side` in a narrow left column, content in the wide right column
              "wide"              heading above a full-width visual
              "split"             content in two equal columns (pass two children)
    side      content for the narrow column in "aside" layout (controls, a Metric, a Note)
    rule      draw a 1px rule above the section (default false; use sparingly)
    reveal    fade in once on entering the viewport (default true)
    id        anchor id; the heading id is `${id}-title`
*/
import { useId, type ReactNode } from "react";
import { Reveal } from "./Reveal";

type SectionProps = {
  title: ReactNode;
  reading?: ReactNode;
  layout?: "stack" | "aside" | "wide" | "split";
  side?: ReactNode;
  rule?: boolean;
  reveal?: boolean;
  id?: string;
  className?: string;
  children: ReactNode;
};

export function Section({ title, reading, layout = "stack", side, rule = false, reveal = true, id, className, children }: SectionProps) {
  const auto = useId();
  const headingId = `${id ?? auto}-title`;
  const cls = ["mb-section", `mb-section--${layout}`, rule ? "mb-section--rule" : "", className].filter(Boolean).join(" ");
  const inner = (
    <>
      <div className="mb-section__head">
        <h2 id={headingId} className="mb-section__title">
          {title}
        </h2>
        {reading && <p className="mb-section__reading">{reading}</p>}
        {layout === "aside" && side && <div className="mb-section__side">{side}</div>}
      </div>
      <div className="mb-section__body">{children}</div>
    </>
  );
  return (
    <section id={id} className={cls} aria-labelledby={headingId}>
      {reveal ? <Reveal className="mb-section__grid">{inner}</Reveal> : <div className="mb-section__grid">{inner}</div>}
    </section>
  );
}
