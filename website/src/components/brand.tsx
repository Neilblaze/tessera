const FACES = {
  regular: {
    top: "M15.3 3.07Q16 2.67 16.7 3.07L24.34 7.49Q26.44 8.7 24.34 9.91L16.7 14.33Q16 14.73 15.3 14.33L7.66 9.91Q5.56 8.7 7.66 7.49Z",
    left: "M4.46 13.03Q4.46 10.61 6.56 11.82L14.2 16.23Q14.9 16.64 14.9 17.44L14.9 26.27Q14.9 28.69 12.8 27.48L5.16 23.07Q4.46 22.66 4.46 21.86Z",
    right: "M17.1 17.44Q17.1 16.64 17.8 16.23L25.44 11.82Q27.54 10.61 27.54 13.03L27.54 21.86Q27.54 22.66 26.84 23.07L19.2 27.48Q17.1 28.69 17.1 26.27Z",
  },
  small: {
    top: "M15.45 3.28Q16 2.96 16.55 3.28L23.94 7.55Q25.59 8.5 23.94 9.45L16.55 13.72Q16 14.04 15.45 13.72L8.06 9.45Q6.41 8.5 8.06 7.55Z",
    left: "M4.71 13.35Q4.71 11.44 6.36 12.4L13.75 16.66Q14.3 16.98 14.3 17.62L14.3 26.15Q14.3 28.06 12.65 27.1L5.26 22.84Q4.71 22.52 4.71 21.88Z",
    right: "M17.7 17.62Q17.7 16.98 18.25 16.66L25.64 12.4Q27.29 11.44 27.29 13.35L27.29 21.88Q27.29 22.52 26.74 22.84L19.35 27.1Q17.7 28.06 17.7 26.15Z",
  },
} as const;

export function Mark({ size = 24, intro = false, className = "" }: { size?: number; intro?: boolean; className?: string }) {
  const f = size <= 20 ? FACES.small : FACES.regular;
  return (
    <svg
      className={`mark${intro ? " mark-intro" : ""} ${className}`.trim()}
      width={size}
      height={size}
      viewBox="0 0 32 32"
      aria-hidden="true"
    >
      <path className="mark-left" d={f.left} />
      <path className="mark-right" d={f.right} />
      <path className="mark-top" d={f.top} />
    </svg>
  );
}

export function Lockup({ size = 24, intro = false }: { size?: number; intro?: boolean }) {
  return (
    <>
      <Mark size={size} intro={intro} />
      <span className="wordmark">tessera</span>
    </>
  );
}
