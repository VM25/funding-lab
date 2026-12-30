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
      <section className="mb-fallback" aria-labelledby="mb-error-heading">
        <h1 id="mb-error-heading">This view could not be displayed.</h1>
        <p>The published results are unchanged. Reloading the page or opening another view restores the display.</p>
        <div className="mb-fallback__actions">
          <button type="button" className="mb-button mb-button--primary" onClick={() => window.location.reload()}>
            Reload the page
          </button>
          <Link className="mb-button mb-button--quiet" to="/">
            Open the overview
          </Link>
        </div>
      </section>
    );
  }
}

/** Last-resort message when the frame itself cannot be drawn. */
export function RootError() {
  return (
    <main id="main" className="mb-fallback">
      <h1>This page could not be displayed.</h1>
      <p>
        The published results are unchanged. Reload the page, or open <a href="/">the overview</a>.
      </p>
    </main>
  );
}
