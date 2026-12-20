export function DiagramDataTable({
  headers,
  rows,
  title = "数値表",
}: {
  headers: string[];
  rows: (string | number)[][];
  title?: string;
}) {
  return (
    <details className="diagram-data">
      <summary>{title}</summary>
      {rows.length ? (
        <table aria-label={title}>
          <thead>
            <tr>
              {headers.map((h) => (
                <th key={h} scope="col">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, ...cells], i) => (
              <tr key={i}>
                <th scope="row">{name}</th>
                {cells.map((v, j) => (
                  <td key={j}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        "データがありません。"
      )}
    </details>
  );
}
