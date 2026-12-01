/* Site shell: skip link, masthead, main region with error boundary, footer. */
import { Suspense, useEffect, useRef } from "react";
import { NavLink, Outlet, useLocation } from "react-router";
import { ChartDefs } from "../charts/ChartDefs";
import { Placeholder } from "../ui/States";
import { ErrorBoundary } from "./ErrorBoundary";
import { DIMENSIONS } from "./selection";
import { REPOSITORY, SITE_NAME, STANDING_STATEMENT, VIEWS, titleFor } from "./site";

/** Keep only the shared selection keys when moving between views. */
function selectionQuery(search: string): string {
  const from = new URLSearchParams(search);
  const to = new URLSearchParams();
  for (const d of DIMENSIONS) {
    const v = from.get(d);
    if (v) to.set(d, v);
  }
  const text = to.toString();
  return text ? `?${text}` : "";
}

function useRouteEffects() {
  const { pathname } = useLocation();
  const first = useRef(true);

  useEffect(() => {
    document.title = titleFor(pathname);
    if (first.current) {
      first.current = false;
      return;
    }
    window.scrollTo(0, 0);
    document.getElementById("main")?.focus({ preventScroll: true });
  }, [pathname]);
}

function Masthead() {
  const { search } = useLocation();
  const query = selectionQuery(search);
  return (
    <header className="mb-masthead">
      <NavLink className="mb-wordmark mb-wordmark-type" to={{ pathname: "/", search: query }} aria-label={`${SITE_NAME}, overview`}>
        {SITE_NAME}
      </NavLink>
      <nav className="mb-nav" aria-label="Views">
        <ul>
          {VIEWS.map((v) => (
            <li key={v.path}>
              <NavLink to={{ pathname: v.path, search: query }} end={v.path === "/"}>
                {v.nav}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <a className="mb-repo" href={REPOSITORY} rel="noopener">
        GitHub
      </a>
    </header>
  );
}

function Footer() {
  return (
    <footer className="mb-footer">
      <p>{STANDING_STATEMENT}</p>
      <a href={REPOSITORY} rel="noopener">
        Source and published results on GitHub
      </a>
    </footer>
  );
}

export function Layout() {
  const { pathname } = useLocation();
  useRouteEffects();
  return (
    <>
      <a
        className="mb-skip"
        href="#main"
        onClick={(e) => {
          e.preventDefault();
          document.getElementById("main")?.focus();
        }}
      >
        Skip to content
      </a>
      <Masthead />
      <main id="main" tabIndex={-1}>
        <ErrorBoundary key={pathname}>
          <Suspense
            fallback={
              <div className="mb-page">
                <Placeholder shape="statement" />
              </div>
            }
          >
            <Outlet />
          </Suspense>
        </ErrorBoundary>
      </main>
      <Footer />
      <ChartDefs />
    </>
  );
}
