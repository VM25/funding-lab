/*
  Note: a plain caveat line beside the result it qualifies. Not an alert box: no fill, no border,
  no icon. A short lead in full ink, then the text in secondary ink.

  <Note lead="Liquidity, not solvency">A missed payment can happen while net asset value is positive.</Note>
  <Note tone="stress" lead="Every trial fails">...</Note>   the lead in ember, for failure context

  Props
    lead   optional short lead phrase (rendered bold, followed by a full stop)
    tone   "plain" (default) | "stress"
*/
import type { ReactNode } from "react";

type NoteProps = {
  lead?: string;
  tone?: "plain" | "stress";
  className?: string;
  children: ReactNode;
};

export function Note({ lead, tone = "plain", className, children }: NoteProps) {
  return (
    <p className={["mb-note", `mb-note--${tone}`, className].filter(Boolean).join(" ")}>
      {lead && <strong className="mb-note__lead">{lead}. </strong>}
      {children}
    </p>
  );
}
