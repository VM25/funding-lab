/*
  Axes with units. Draw inside ChartFrame's translated group.

  <AxisBottom scale={x} innerHeight={ih} innerWidth={iw} label="Business day" ticks={x.ticks(6)} format={(d) => String(d)} />
  <AxisLeft   scale={y} innerWidth={iw} innerHeight={ih} label="USD millions" grid />

  Props (both)
    scale       a d3 continuous scale (number -> px)
    ticks       tick values (default scale.ticks(5))
    format      tick text (default String)
    label       axis title, always with its unit
    grid        draw faint gridlines across the plot (left axis only)
  AxisBottom: innerHeight (y position of the axis), innerWidth (label placement)
  AxisLeft:   innerWidth (grid length), innerHeight (label placement)
*/
type Continuous = {
  (v: number): number;
  ticks: (count?: number) => number[];
  range: () => number[];
};

type AxisProps = {
  scale: Continuous;
  ticks?: number[];
  format?: (v: number) => string;
  label: string;
  innerWidth: number;
  innerHeight: number;
};

export function AxisBottom({ scale, ticks, format = String, label, innerWidth, innerHeight }: AxisProps) {
  const values = ticks ?? scale.ticks(5);
  return (
    <g className="mb-ax mb-ax--x" transform={`translate(0,${innerHeight})`}>
      <line className="mb-ax__base" x1={0} x2={innerWidth} />
      {values.map((v) => (
        <g key={v} transform={`translate(${scale(v)},0)`}>
          <line className="mb-ax__tick" y2={5} />
          <text className="mb-ax__text" y={18} textAnchor="middle">
            {format(v)}
          </text>
        </g>
      ))}
      <text className="mb-ax__label" x={0} y={40}>
        {label}
      </text>
    </g>
  );
}

export function AxisLeft({ scale, ticks, format = String, label, innerWidth, innerHeight, grid = false }: AxisProps & { grid?: boolean }) {
  const values = ticks ?? scale.ticks(5);
  return (
    <g className="mb-ax mb-ax--y">
      {values.map((v) => (
        <g key={v} transform={`translate(0,${scale(v)})`}>
          {grid && <line className="mb-ax__grid" x1={0} x2={innerWidth} />}
          <line className="mb-ax__tick" x1={-5} x2={0} />
          <text className="mb-ax__text" x={-9} dy="0.32em" textAnchor="end">
            {format(v)}
          </text>
        </g>
      ))}
      <text className="mb-ax__label" x={0} y={-6} transform={`translate(${-48},${innerHeight / 2}) rotate(-90)`} textAnchor="middle">
        {label}
      </text>
    </g>
  );
}

/** The headroom line drawn inside a chart at a given y (usually y(0)). */
export function HeadroomRule({ y, x1 = 0, x2, label }: { y: number; x1?: number; x2: number; label?: string }) {
  return (
    <g className="mb-hr">
      <line className="mb-hr__line" x1={x1} x2={x2} y1={y} y2={y} />
      {label && (
        <text className="mb-hr__label" x={x2} y={y - 7} textAnchor="end">
          {label}
        </text>
      )}
    </g>
  );
}
