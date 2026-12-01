/*
  ChartDefs: SVG patterns shared by every chart on the page, rendered once by the app shell.
  Reference them as fill="url(#mb-hatch-pledged)" (see STATE_FILL in series.ts).

  mb-hatch-pledged   teal diagonal hatch: pledged or encumbered resources
  mb-fail-flat       vermilion with crossing light lines: fails with no market shock
  mb-hatch-none      faint diagonal on transparent: optional fill for "Not computed" areas
*/
export function ChartDefs() {
  return (
    <svg width="0" height="0" aria-hidden="true" focusable="false" style={{ position: "absolute" }}>
      <defs>
        <pattern id="mb-hatch-pledged" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill="var(--ground)" />
          <rect width="2.4" height="6" fill="var(--state-pledged)" />
        </pattern>
        <pattern id="mb-fail-flat" width="8" height="8" patternUnits="userSpaceOnUse">
          <rect width="8" height="8" fill="var(--state-fail)" />
          <path d="M0 0 L8 8 M8 0 L0 8" stroke="var(--ground)" strokeWidth="1.2" />
        </pattern>
        <pattern id="mb-hatch-none" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="1" height="7" fill="var(--state-none)" opacity="0.35" />
        </pattern>
      </defs>
    </svg>
  );
}
