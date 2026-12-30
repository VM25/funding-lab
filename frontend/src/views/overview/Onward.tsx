/*
  Ways into the other six views, each named by the question it answers, grouped by the part of
  the problem it covers. A plain list of links: no cards.
*/
import { ArrowRightIcon } from "@phosphor-icons/react";
import { Link } from "react-router";
import { Section } from "../../ui";

const GROUPS = [
  {
    key: "obligations",
    title: "Obligations and resources",
    links: [
      { path: "/funding", view: "Funding", question: "Which funding terms cause a missed payment?" },
      { path: "/collateral", view: "Collateral", question: "Which collateral policy keeps the fund paying?" },
      { path: "/counterparty", view: "Counterparty", question: "Does a dealer default cause a missed payment?" },
    ],
  },
  {
    key: "stress",
    title: "Stress and the failure boundary",
    links: [
      { path: "/stress", view: "Stress", question: "How often does the fund fail under stress?" },
      { path: "/reverse-stress", view: "Reverse stress", question: "What is the least severe failing shock found?" },
    ],
  },
  {
    key: "basis",
    title: "Basis of the results",
    links: [{ path: "/methodology", view: "Methodology", question: "What do these results assume?" }],
  },
];

export function Onward({ search }: { search: string }) {
  return (
    <Section id="onward" layout="stack" rule className="overview-onward" title="Questions the other views answer">
      <div className="overview-onward__groups">
        {GROUPS.map((g) => (
          <div key={g.key} className="overview-onward__group">
            <h3 className="overview-onward__title">{g.title}</h3>
            <ul className="overview-onward__list">
              {g.links.map((l) => (
                <li key={l.path}>
                  <Link className="overview-onward__link" to={{ pathname: l.path, search }}>
                    <span className="overview-onward__q">{l.question}</span>
                    <span className="overview-onward__view">
                      {l.view}
                      <ArrowRightIcon size={14} weight="bold" aria-hidden />
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </Section>
  );
}
