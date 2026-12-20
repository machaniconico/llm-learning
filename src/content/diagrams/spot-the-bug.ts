export type BugModule = 1 | 3 | 4 | 6;
export type Hotspot = {
  id: string;
  x: number;
  y: number;
  label: string;
  detail?: string;
  hint?: string;
};
type Question = {
  prompt: string;
  spots: Hotspot[];
  answer: string;
  explanation: string;
};

function matrix(rows: string[][], attention: boolean): Hotspot[] {
  return rows.flatMap((row, i) =>
    row.map((label, j) => ({
      id: `${i + 1}-${j + 1}`,
      x: 90 + j * 82,
      y: 56 + i * 62,
      label,
      hint: attention
        ? j > i
          ? "未来への重みは 0 です。上三角の残りを確認しましょう。"
          : "現在と過去は参照できます。列番号が行番号より大きい場所を探しましょう。"
        : i === j
          ? "新しい位置には初回の計算が必要です。対角線より左を見ましょう。"
          : "ここは保存済みの値を読んでいます。同じ位置で計算が繰り返されていませんか。",
    })),
  );
}

export const spotQuestions: Record<BugModule, Question> = {
  1: {
    prompt:
      "a = 3、f = a² + a。矢印に沿って逆伝播し、記録された勾配の誤りを選んでください。",
    spots: [
      {
        id: "seed",
        x: 150,
        y: 34,
        label: "df/df = 1",
        hint: "出力自身の微分は 1 です。二つの枝を戻った先を確認しましょう。",
      },
      {
        id: "square",
        x: 78,
        y: 116,
        label: "a² の寄与",
        detail: "2a = 6",
        hint: "積の両入力から 3 ずつ戻ります。合流後にも 6 が残っていますか。",
      },
      {
        id: "linear",
        x: 222,
        y: 116,
        label: "a の寄与",
        detail: "1",
        hint: "一次項の微分は 1 です。もう一方の寄与も含めた値を確認しましょう。",
      },
      { id: "a", x: 150, y: 200, label: "a.grad = 1" },
    ],
    answer: "a",
    explanation:
      "a で一次項の 1 が二乗項の 6 を上書きしました。正しくは 6 + 1 = 7。勾配をゼロから加算し、両方そろってから上流へ渡します。",
  },
  3: {
    prompt:
      "行が Query、列が Key の因果 Attention です。行和はすべて 1。参照できない位置の重みを選んでください。",
    spots: matrix(
      [
        ["1.0", "0.0", "0.0"],
        ["0.3", "0.5", "0.2"],
        ["0.2", "0.3", "0.5"],
      ],
      true,
    ),
    answer: "2-3",
    explanation:
      "Q2 に未来の 0.2 V3 が混ざり、次の語を先読みできます。softmax 前に K3 の点数をこの行で −∞ にすると、重みは (0.375, 0.625, 0) になります。",
  },
  4: {
    prompt:
      "Pre-LN の Attention サブ層です。入力 x から加算までをたどり、信号が途切れた箇所を選んでください。",
    spots: [
      {
        id: "input",
        x: 150,
        y: 34,
        label: "入力 x",
        hint: "入力は両方の枝に届きます。加算まで各枝をたどりましょう。",
      },
      {
        id: "ln",
        x: 78,
        y: 116,
        label: "LayerNorm",
        hint: "Pre-LN では変換の前に正規化します。入力をそのまま運ぶ枝を確認しましょう。",
      },
      { id: "skip", x: 222, y: 157, label: "残差" },
      {
        id: "attention",
        x: 78,
        y: 198,
        label: "Attention",
        hint: "正規化後の変換は正常です。変換を通らない経路を見ましょう。",
      },
      {
        id: "add",
        x: 150,
        y: 280,
        label: "加算 (+)",
        hint: "二つの枝を足す演算は正しいです。両方から信号が届いていますか。",
      },
    ],
    answer: "skip",
    explanation:
      "残差の断線で y = x + F(LN(x)) から x が消えます。入力勾配には変換経由の項しか残らず、変換のヤコビアンがゼロなら勾配もゼロになります。",
  },
  6: {
    prompt:
      "行 t は生成ステップ、列 P は位置です。各回 1 語を追加し、全履歴の KV を保持します。不要な計算を選んでください。",
    spots: matrix(
      [["計算"], ["再利用", "計算"], ["再利用", "計算", "計算"]],
      false,
    ),
    answer: "3-2",
    explanation:
      "t3 の P2 は t2 で保存済みです。3 ステップの KV 投影は 3 位置分で済むのに 4 位置分を実行しています。同じ値を再計算しても出力は変わらず、余分な演算が発生します。",
  },
};
