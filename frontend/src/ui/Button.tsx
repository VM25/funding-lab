/*
  Button and LinkButton: one radius, press feedback scale(0.97), ember only for the one primary
  action of a view.

  <Button onClick={...}>Show the nearest computed conditions</Button>
  <Button variant="primary">...</Button>       variant: "quiet" (default) | "primary" | "plain"
  <Button icon aria-label="Next day"><CaretRightIcon /></Button>   square 44px icon button
  <LinkButton to="/stress" variant="primary">Stress results</LinkButton>   keeps the selection query
  <LinkButton href="https://..." >External</LinkButton>
*/
import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Link, useLocation } from "react-router";

export type ButtonVariant = "primary" | "quiet" | "plain";

function classes(variant: ButtonVariant, icon?: boolean, extra?: string) {
  return ["mb-button", `mb-button--${variant}`, icon ? "mb-button--icon" : "", extra ?? ""].filter(Boolean).join(" ");
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  /** Square icon-only button; give it an aria-label. */
  icon?: boolean;
};

export function Button({ variant = "quiet", icon, className, type = "button", ...rest }: ButtonProps) {
  return <button type={type} className={classes(variant, icon, className)} {...rest} />;
}

type LinkButtonProps = {
  variant?: ButtonVariant;
  className?: string;
  children: ReactNode;
  /** An in-site path; the current selection query is carried along unless keepSearch is false. */
  to?: string;
  keepSearch?: boolean;
  /** An external address, opened in place. */
  href?: string;
  "aria-label"?: string;
};

export function LinkButton({ variant = "quiet", className, children, to, keepSearch = true, href, ...aria }: LinkButtonProps) {
  const { search } = useLocation();
  if (href) {
    return (
      <a className={classes(variant, false, className)} href={href} {...aria}>
        {children}
      </a>
    );
  }
  return (
    <Link className={classes(variant, false, className)} to={{ pathname: to ?? "/", search: keepSearch ? search : "" }} {...aria}>
      {children}
    </Link>
  );
}
