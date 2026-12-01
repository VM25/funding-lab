/*
  Statement: the opening of every view. The question as a plain heading, then the answer
  as the largest thing on the page, then optional context and the selection bar.

  <Statement question="How often does the fund fail under stress?"
             answer={<Num figure={fig} size="poster" />}
             caption="of simulated 30-day outcomes end in a missed payment"
             controls={<SelectionBar availability={fn} />}>
    optional supporting paragraph
  </Statement>

  Props
    question   heading text, at most 8 words (rendered as h1 unless level={2})
    level      1 | 2 (default 1)
    answer     the figure or chart that answers the question
    caption    one short line read with the answer
    controls   placed directly under the heading, before the answer
    children   one supporting paragraph (about 40 words at most)
    id         heading id for aria-labelledby (generated when omitted)
*/
import { useId, type ReactNode } from "react";

type StatementProps = {
  question: string;
  level?: 1 | 2;
  answer?: ReactNode;
  caption?: ReactNode;
  controls?: ReactNode;
  children?: ReactNode;
  id?: string;
};

export function Statement({ question, level = 1, answer, caption, controls, children, id }: StatementProps) {
  const auto = useId();
  const headingId = id ?? `${auto}-q`;
  const Heading = level === 1 ? "h1" : "h2";
  return (
    <section className={`mb-statement mb-statement--l${level}`} aria-labelledby={headingId}>
      <Heading id={headingId} className="mb-statement__q" tabIndex={level === 1 ? -1 : undefined}>
        {question}
      </Heading>
      {controls && <div className="mb-statement__controls">{controls}</div>}
      {answer && (
        <div className="mb-statement__answer">
          <div className="mb-statement__figure">{answer}</div>
          {caption && <p className="mb-statement__caption">{caption}</p>}
        </div>
      )}
      {children && <div className="mb-statement__body">{children}</div>}
    </section>
  );
}
