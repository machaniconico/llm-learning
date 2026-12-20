import { DiagramError } from "../DiagramError";
export function TokenStrip({
  tokens,
  selected,
}: {
  tokens: readonly string[];
  selected?: readonly number[];
}) {
  if (!tokens.length) return <DiagramError message="トークンがありません。" />;
  return (
    <ol className="diagram-tokens">
      {tokens.map((token, i) => (
        <li key={i} data-highlight={selected?.includes(i)}>
          {token}
        </li>
      ))}
    </ol>
  );
}
