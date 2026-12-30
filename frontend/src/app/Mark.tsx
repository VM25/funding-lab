/*
  The MarginBound mark: three cash bars run toward a boundary; the third crosses it in ember.
  The same drawing is public/favicon.svg.
*/
export function Mark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect x="4" y="7" width="15" height="4" rx="1" fill="var(--ink)" />
      <rect x="4" y="14" width="11" height="4" rx="1" fill="var(--ink)" opacity="0.62" />
      <rect x="4" y="21" width="24" height="4" rx="1" fill="var(--ember)" />
      <rect x="21.5" y="4" width="1.75" height="24" fill="var(--ink)" opacity="0.62" />
    </svg>
  );
}
