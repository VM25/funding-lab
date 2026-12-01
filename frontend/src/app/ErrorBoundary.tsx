/* Catches a failure while drawing a view and replaces it with a plain message. */
import { Component, type ErrorInfo, type ReactNode } from "react";
import { Link } from "react-router";

type Props = { children: ReactNode };
type State = { failed: boolean };

export class ErrorBoundary extends Component<Props, State> {
  state: State = { failed: false };

  static getDerivedStateFromError(): State {
    return { failed: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    if (import.meta.env.DEV) console.error(error, info.componentStack);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="mb-page">
        <section className="mb-statement" aria-labelledby="mb-error-heading">
          <h1 id="mb-error-heading" className="mb-statement__q" tabIndex={-1}>
            This view could not be displayed.
          </h1>
          <p className="mb-lede">The published results are unaffected. Reload the page or open another view.</p>
          <p>
            <Link className="mb-button mb-press" to="/">
              Open the overview
            </Link>
          </p>
        </section>
      </div>
    );
  }
}

/** Last-resort message when the shell itself cannot be drawn. */
export function RootError() {
  return (
    <main id="main" className="mb-page">
      <h1 className="mb-statement__q">This page could not be displayed.</h1>
      <p className="mb-lede" style={{ marginTop: "var(--space-4)" }}>
        Reload the page, or open <a href="/">the overview</a>.
      </p>
    </main>
  );
}
