import { Link } from "react-router";
import { Statement } from "../../ui";

export default function NotFoundView() {
  return (
    <div className="mb-page">
      <Statement question="No page at this address.">
        <p className="mb-lede">The address may be mistyped or out of date.</p>
        <p style={{ marginTop: "var(--space-5)" }}>
          <Link className="mb-button mb-press" to="/">
            Open the overview
          </Link>
        </p>
      </Statement>
    </div>
  );
}
