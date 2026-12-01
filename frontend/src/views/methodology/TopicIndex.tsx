/*
  Topic index: in-page links to every topic. Vertical and sticky beside the topics on wide
  screens; one horizontally scrollable line, sticky at the top, on narrow screens. The topic in
  view is marked with aria-current="location".
*/
import { useEffect, useRef, useState } from "react";

export type Topic = { id: string; label: string };

/** Watches topic headings and returns the id of the one nearest the top of the viewport. */
function useActiveTopic(ids: string[]): string | undefined {
  const [active, setActive] = useState<string | undefined>(ids[0]);
  const key = ids.join("|");
  useEffect(() => {
    const targets = key
      .split("|")
      .map((id) => document.getElementById(id))
      .filter((el): el is HTMLElement => el !== null);
    if (targets.length === 0 || typeof IntersectionObserver === "undefined") return;
    const visible = new Map<string, boolean>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const e of entries) visible.set(e.target.id, e.isIntersecting);
        // the last visible target wins, so a sub-topic inside a topic can be current
        const current = [...targets].reverse().find((t) => visible.get(t.id));
        if (current) setActive(current.id);
      },
      { rootMargin: "-15% 0px -70% 0px" },
    );
    targets.forEach((t) => observer.observe(t));
    return () => observer.disconnect();
  }, [key]);
  return active;
}

export function goToTopic(id: string) {
  const target = document.getElementById(id);
  if (!target) return;
  target.scrollIntoView({ block: "start" });
  const heading = target.querySelector<HTMLElement>("h2, h3");
  heading?.focus({ preventScroll: true });
  try {
    window.history.replaceState(window.history.state, "", `${window.location.pathname}${window.location.search}#${id}`);
  } catch {
    /* address bar update is a convenience only */
  }
}

export function TopicIndex({ topics }: { topics: Topic[] }) {
  const active = useActiveTopic(topics.map((t) => t.id));
  const listRef = useRef<HTMLUListElement>(null);

  // Keep the current topic visible inside the narrow, horizontally scrolling index.
  useEffect(() => {
    const list = listRef.current;
    if (!list || !active || list.scrollWidth <= list.clientWidth) return;
    const link = list.querySelector<HTMLElement>(`a[href="#${active}"]`);
    if (!link) return;
    const left = link.offsetLeft - list.offsetLeft - 16;
    list.scrollTo({ left: Math.max(0, left) });
  }, [active]);

  return (
    <nav className="methodology__index" aria-label="Methodology topics">
      <p className="methodology__index-title" aria-hidden="true">
        Topics
      </p>
      <ul ref={listRef} className="methodology__index-list">
        {topics.map((t) => (
          <li key={t.id}>
            <a
              href={`#${t.id}`}
              className="methodology__index-link"
              aria-current={active === t.id ? "location" : undefined}
              onClick={(e) => {
                e.preventDefault();
                goToTopic(t.id);
              }}
            >
              {t.label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
