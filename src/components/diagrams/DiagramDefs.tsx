import { strokes } from "./types";
export function DiagramDefs({ id }: { id: string }) {
  return (
    <defs>
      {Object.entries(strokes).map(([name, { stroke }]) => (
        <marker
          key={name}
          id={id + "-" + name}
          viewBox="0 0 10 10"
          refX="10"
          refY="5"
          markerWidth="5"
          markerHeight="5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10Z" fill={stroke} />
        </marker>
      ))}
      <pattern
        id={id + "-hatch"}
        width="7"
        height="7"
        patternUnits="userSpaceOnUse"
        patternTransform="rotate(35)"
      >
        <path d="M0 0V7" stroke="var(--color-key)" strokeWidth="2" />
      </pattern>
    </defs>
  );
}
