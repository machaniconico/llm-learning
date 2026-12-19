import { useState } from "react";
import { decode, encode, trainBpe } from "../numerics/bpe";
import { LiveDiagram, useMission } from "../components/CourseKit";

export default function BpeStepperLab({ slug }: { slug: string }) {
  const { mission, complete } = useMission(slug, [
    "一組ずつ結合してみる",
    "回数を10以上にする",
    "日本語などを含む文で一括学習する",
  ]);
  const [text, set] = useState("雨あがりの空。雨あがりの道。"),
    [count, change] = useState("5"),
    [merges, learn] = useState<[number, number][]>([]);
  const ids = encode(text, merges),
    bytes = new TextEncoder().encode(text).length,
    ratio = bytes / ids.length;
  const valid =
    count !== "" && Number.isInteger(+count) && +count >= 0 && +count <= 256;
  return (
    <div className="lab" data-testid="bpe-lab">
      {mission}
      <label>
        練習用の文（最大512文字）
        <textarea
          value={text}
          maxLength={512}
          data-testid="bpe-text"
          onChange={(e) => {
            set(e.target.value);
            learn([]);
          }}
        />
      </label>
      <p>文章を編集すると結合の履歴を消し、元のバイト列に戻します。</p>
      <label>
        一括学習する回数（0〜256）
        <input
          type="number"
          min="0"
          max="256"
          value={count}
          data-testid="bpe-merge-count"
          onChange={(e) => {
            const value = e.target.value;
            change(value);
            if (Number.isInteger(+value) && +value >= 10 && +value <= 256)
              complete(1);
          }}
        />
      </label>
      {!valid && <p role="alert">0から256までの整数を指定してください。</p>}
      <div className="row">
        <button
          data-testid="bpe-step"
          disabled={ids.length < 2 || merges.length >= 256}
          onClick={() => {
            learn(trainBpe(text, merges.length + 1));
            complete(0);
          }}
        >
          一組ずつ結合
        </button>
        <button
          className="primary"
          data-testid="bpe-train"
          disabled={!text || !valid}
          onClick={() => {
            learn(trainBpe(text, +count));
            if (/[^\x00-\x7f]/.test(text)) complete(2);
          }}
        >
          最初から一括学習
        </button>
      </div>
      <p aria-live="polite">
        語彙{" "}
        <strong data-testid="bpe-vocab-size" data-value={256 + merges.length}>
          {256 + merges.length}
        </strong>{" "}
        種類　列の長さ{" "}
        <strong data-testid="bpe-token-count" data-value={ids.length}>
          {ids.length}
        </strong>{" "}
        個
      </p>
      {ids.length ? (
        <>
          <p>
            平均{" "}
            <strong data-testid="bpe-bytes-per-token" data-value={ratio}>
              {ratio.toFixed(3)}
            </strong>{" "}
            バイト / トークン
          </p>
          <LiveDiagram
            id="encoded-length"
            values={[bytes, ids.length]}
            caption="左は最初のバイト数、右は結合後の記号数です。"
          />
          <h4>符号化した番号</h4>
          <div
            className="row token-stream"
            role="region"
            aria-label="符号化した番号"
            tabIndex={0}
          >
            {ids.map((v, i) => (
              <code
                key={i}
                data-testid="bpe-token"
                data-token-id={v}
                className={v >= 256 ? "q" : ""}
              >
                {v}
              </code>
            ))}
          </div>
          <h4>復元した文章</h4>
          <p className="decoded" data-testid="bpe-decoded">
            {decode(ids, merges)}
          </p>
        </>
      ) : (
        <p role="status">比較する文を入力してください。</p>
      )}
      {merges.length > 0 && (
        <table>
          <caption>結合の履歴　上から順に適用</caption>
          <thead>
            <tr>
              <th>左</th>
              <th>右</th>
              <th>新しい番号</th>
            </tr>
          </thead>
          <tbody>
            {merges.map(([a, b], i) => (
              <tr
                data-testid="bpe-merge-row"
                data-left={a}
                data-right={b}
                data-new-id={256 + i}
                key={i}
              >
                <td>{a}</td>
                <td>{b}</td>
                <td>{256 + i}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
