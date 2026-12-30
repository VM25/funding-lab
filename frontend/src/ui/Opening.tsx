/*
  Opening: how every view begins. The question as an h1 (at most two lines at desktop), at most
  20 words of supporting text, the ANSWER as a real interactive visual built from the data in the
  first viewport, and optional actions. A short staggered entrance; opacity only under reduced motion.

  <Opening
    title="When does the fund miss a payment?"
    lede="Failure incidence over 30 business days, by lender behaviour and policy."
    conditions={<SelectionBar availability={available} />}
    answer={<MyChart />}
    actions={<LinkButton to="/reverse-stress">Reverse stress</LinkButton>}
  />

  Props
    title       h1 text (a question or a plain finding; at most 8 words is the house rule)
    lede        supporting text
    answer      the answer visual (required)
    conditions  optional controls placed directly above the answer (SelectionBar, Switch, Pick)
    actions     optional buttons under the lede
    layout      "split" (default): copy left, answer right, at 1024px and over
                "stack": copy above a full-width answer
    aside       optional small content under the copy in split layout (a lead Metric)
*/
import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";
import { enterProps } from "./Reveal";

type OpeningProps = {
  title: ReactNode;
  lede?: ReactNode;
  answer: ReactNode;
  conditions?: ReactNode;
  actions?: ReactNode;
  aside?: ReactNode;
  layout?: "split" | "stack";
  className?: string;
};

export function Opening({ title, lede, answer, conditions, actions, aside, layout = "split", className }: OpeningProps) {
  const reduce = useReducedMotion();
  return (
    <section className={["mb-opening", `mb-opening--${layout}`, className].filter(Boolean).join(" ")} aria-labelledby="mb-opening-title">
      <div className="mb-opening__copy">
        <motion.h1 id="mb-opening-title" className="mb-opening__title" {...enterProps(reduce, 0)}>
          {title}
        </motion.h1>
        {lede && (
          <motion.p className="mb-opening__lede" {...enterProps(reduce, 1)}>
            {lede}
          </motion.p>
        )}
        {actions && (
          <motion.div className="mb-opening__actions" {...enterProps(reduce, 2)}>
            {actions}
          </motion.div>
        )}
        {aside && (
          <motion.div className="mb-opening__aside" {...enterProps(reduce, 3)}>
            {aside}
          </motion.div>
        )}
      </div>
      <motion.div className="mb-opening__answer" {...enterProps(reduce, 2)}>
        {conditions && <div className="mb-opening__conditions">{conditions}</div>}
        {answer}
      </motion.div>
    </section>
  );
}
