export function tensorRank(shape: string) {
  const value = shape.trim();
  if (
    /^(scalar|スカラー|正の整数|正の実数または0|非負の実数|FLOP|確率と同じ尺度|d ÷ h|\(\)|\[\])$/i.test(
      value,
    )
  )
    return 0;
  if (!value || value.includes("入力と同じ形")) return null;
  const axes = value
    .replace(/^[[(]|[\])]$/g, "")
    .split(/\s*(?:×|,|\s+x\s+)\s*/)
    .filter(Boolean);
  return axes.length >= 1 && axes.length <= 4 ? axes.length : null;
}

export default function TensorRankGlyph({ shape }: { shape: string }) {
  const rank = tensorRank(shape);
  return (
    <span className="rank-glyph" data-testid="tensor-rank">
      <svg
        aria-hidden="true"
        width="48"
        height="36"
        viewBox="0 0 48 36"
        stroke="var(--color-value)"
        fill="none"
        strokeWidth="1.5"
      >
        {rank === null ? (
          <path
            strokeDasharray="3 2"
            d="M6 6H42V30H6Z M14 18H34 M29 13L34 18L29 23"
          />
        ) : rank === 0 ? (
          <circle cx="24" cy="18" r="4" fill="var(--color-value)" />
        ) : rank === 1 ? (
          <path d="M4 13H44V23H4Z M14 13V23M24 13V23M34 13V23" />
        ) : (
          (rank === 4 ? [0, 22] : [0]).map((x) => (
            <g
              key={x}
              transform={
                rank === 4 ? "translate(" + x + " 6) scale(.55 .7)" : undefined
              }
            >
              {rank >= 3 && (
                <path d="M6 11L14 3H44V23L36 31 M36 11L44 3 M10 7H40V27" />
              )}
              <path
                fill="var(--color-value)"
                fillOpacity=".1"
                d="M6 11H36V31H6Z M16 11V31 M26 11V31 M6 21H36"
                transform={rank === 2 ? "translate(3 -3)" : undefined}
              />
            </g>
          ))
        )}
      </svg>
      {rank === null ? "入力依存" : rank + "D"}
    </span>
  );
}
