export function DiagramError({
  message = "図に表示できる数値がありません。",
}: {
  message?: string;
}) {
  return <p role="alert">{message}</p>;
}
