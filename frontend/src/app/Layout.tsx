/* The frame every view sits in: masthead with navigation, the main stage, and the footer. */
import { ArrowUpRightIcon, GithubLogoIcon, ListIcon, XIcon } from "@phosphor-icons/react";
import { Suspense, useCallback, useEffect, useRef, useState, type FocusEvent } from "react";
import { NavLink, Outlet, useLocation } from "react-router";
import { ErrorBoundary } from "./ErrorBoundary";
import { Mark } from "./Mark";
import { REPOSITORY, STANDING_LEAD, STANDING_STATEMENT, VIEWS, titleFor } from "./site";

/** The "Views" menu under 1024px: opens from its button, closes on Escape, outside press and navigation. */
function useMenu(pathname: string) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLUListElement>(null);

  const close = useCallback((restoreFocus: boolean) => {
    setOpen(false);
    if (restoreFocus) button.current?.focus();
  }, []);

  useEffect(() => setOpen(false), [pathname]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        close(true);
      }
    };
    const onPointer = (event: PointerEvent) => {
      const target = event.target as Node;
      if (!list.current?.contains(target) && !button.current?.contains(target)) close(false);
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onPointer);
    // Focus moves into the menu, onto the current view, so Tab continues through the links.
    const current = list.current?.querySelector<HTMLAnchorElement>('a[aria-current="page"]') ?? list.current?.querySelector("a");
    current?.focus({ preventScroll: true });
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onPointer);
    };
  }, [open, close]);

  // Closing when focus leaves the menu keeps Tab order honest.
  const onBlur = (event: FocusEvent<HTMLUListElement>) => {
    const next = event.relatedTarget as Node | null;
    if (open && next && !list.current?.contains(next) && !button.current?.contains(next)) setOpen(false);
  };

  return { open, setOpen, button, list, onBlur };
}

export function Layout() {
  const { pathname, search } = useLocation();
  const menu = useMenu(pathname);

  useEffect(() => {
    document.title = titleFor(pathname);
    window.scrollTo(0, 0);
    document.getElementById("main")?.focus({ preventScroll: true });
  }, [pathname]);

  return (
    <>
      <a className="mb-skip" href="#main">
        Skip to content
      </a>
      <header className="mb-masthead">
        <div className="mb-masthead__inner">
          <NavLink className="mb-wordmark" to={{ pathname: "/", search }} aria-label="MarginBound, overview">
            <Mark />
            MarginBound
          </NavLink>
          <button
            ref={menu.button}
            type="button"
            className="mb-menu"
            aria-expanded={menu.open}
            aria-controls="mb-nav"
            onClick={() => menu.setOpen((value) => !value)}
          >
            {menu.open ? <XIcon size={16} weight="bold" aria-hidden /> : <ListIcon size={16} weight="bold" aria-hidden />}
            Views
          </button>
          <nav aria-label="Views">
            <ul ref={menu.list} className="mb-nav" id="mb-nav" data-open={menu.open} onBlur={menu.onBlur}>
              {VIEWS.map((view) => (
                <li key={view.path}>
                  <NavLink to={{ pathname: view.path, search }} end>
                    {view.nav}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
          <a className="mb-repo" href={REPOSITORY} aria-label="MarginBound repository on GitHub">
            <GithubLogoIcon size={18} aria-hidden />
            <span>GitHub</span>
          </a>
        </div>
      </header>
      <main id="main" tabIndex={-1}>
        <ErrorBoundary key={pathname}>
          <Suspense fallback={null}>
            <Outlet />
          </Suspense>
        </ErrorBoundary>
      </main>
      <footer className="mb-footer">
        <div className="mb-footer__inner">
          <p className="mb-footer__statement">
            <strong>{STANDING_LEAD}</strong>
            {STANDING_STATEMENT}
          </p>
          <a href={REPOSITORY}>
            <GithubLogoIcon size={18} aria-hidden />
            Source and published results
            <ArrowUpRightIcon size={14} aria-hidden />
          </a>
        </div>
      </footer>
    </>
  );
}
