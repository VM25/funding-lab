/*
  Reveal: fades a block in once when it first enters the viewport (8px rise, 450ms, ease-out).
  Under reduced motion only the opacity changes. Nothing repeats on scroll back.

  <Reveal><Section ... /></Reveal>
  <Reveal as="li" delay={0.05}>...</Reveal>

  Props
    as      "div" (default) | "section" | "li" | "figure"
    delay   seconds, for a short stagger (keep under 0.2)
    className, id
*/
import { motion, useReducedMotion } from "motion/react";
import type { ReactNode } from "react";

export const EASE_OUT = [0.23, 1, 0.32, 1] as const;

/**
 * When a block counts as in view: as soon as its top is 10% of the screen above the bottom edge.
 * A share of the block's own height is not used, because a block several screens tall (a stack
 * of charts on a phone) could then never reach it and would stay hidden.
 */
export const IN_VIEW = { once: true, amount: "some", margin: "0px 0px -10% 0px" } as const;

type RevealProps = {
  as?: "div" | "section" | "li" | "figure";
  delay?: number;
  className?: string;
  id?: string;
  children: ReactNode;
};

export function Reveal({ as = "div", delay = 0, className, id, children }: RevealProps) {
  const reduce = useReducedMotion();
  const Tag = motion[as];
  return (
    <Tag
      className={className}
      id={id}
      initial={reduce ? { opacity: 0 } : { opacity: 0, transform: "translateY(8px)" }}
      whileInView={reduce ? { opacity: 1 } : { opacity: 1, transform: "translateY(0px)" }}
      viewport={IN_VIEW}
      transition={{ duration: reduce ? 0.2 : 0.45, delay, ease: EASE_OUT }}
    >
      {children}
    </Tag>
  );
}

/** Props for a one-time staggered entrance of a view's opening (used by Opening). */
export function enterProps(reduce: boolean | null, step: number) {
  return reduce
    ? { initial: { opacity: 0 }, animate: { opacity: 1 }, transition: { duration: 0.2 } }
    : {
        initial: { opacity: 0, transform: "translateY(10px)" },
        animate: { opacity: 1, transform: "translateY(0px)" },
        transition: { duration: 0.45, delay: step * 0.06, ease: EASE_OUT },
      };
}
