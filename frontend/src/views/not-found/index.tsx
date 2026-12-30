/* Any address outside the site map. */
import { VIEWS } from "../../app/site";
import { LinkButton } from "../../ui";
import "./not-found.css";

export default function NotFound() {
  return (
    <section className="mb-fallback nf" aria-labelledby="nf-title">
      <h1 id="nf-title">No view at this address.</h1>
      <p>The modelled results are arranged in seven views.</p>
      <ul className="nf__views">
        {VIEWS.map((v) => (
          <li key={v.path}>
            <LinkButton to={v.path} variant={v.path === "/" ? "primary" : "quiet"}>
              {v.nav}
            </LinkButton>
          </li>
        ))}
      </ul>
    </section>
  );
}
