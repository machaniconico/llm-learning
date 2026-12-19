export interface Prompt {
  id: string;
  question: string;
  rubric: string[];
  model: string;
}
export function response(form: FormData, prompt: Prompt) {
  const promptId = prompt.id;
  return {
    promptId,
    answer: String(form.get(promptId) ?? "").trim(),
    ratings: prompt.rubric.map((_, i) => {
      const itemId = "point-" + i,
        name = "rubric-" + promptId + "-" + itemId;
      return { itemId, rating: form.has(name) ? Number(form.get(name)) : NaN };
    }),
  };
}
export function Defence({
  prompt,
  answer,
  standalone = false,
}: {
  prompt: Prompt;
  answer?: string;
  standalone?: boolean;
}) {
  return (
    <div data-testid="defend-prompt" data-prompt-id={prompt.id}>
      <label>
        {prompt.question}
        <textarea
          data-testid="defend-input"
          name={prompt.id}
          required={standalone}
        />
      </label>
      {prompt.rubric.map((r, i) => (
        <fieldset
          key={r}
          data-testid="rubric-item"
          data-rubric-id={"point-" + i}
        >
          <legend>{r}</legend>
          <div className="row">
            {["未記入", "触れた", "根拠も示した"].map((name, j) => (
              <label key={j}>
                <input
                  name={"rubric-" + prompt.id + "-point-" + i}
                  type="radio"
                  value={j}
                />
                {j}　{name}
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      {standalone && (
        <button data-testid="defend-submit">模範解答と比べる</button>
      )}
      {answer && (
        <div
          className="panel"
          data-radius="panel"
          data-testid="defend-model-diff"
        >
          <strong>あなたの回答</strong>
          <p>{answer}</p>
          <strong>回答例</strong>
          <p>{prompt.model}</p>
          <p>
            例の中で自分が触れなかった条件や数値はありますか。根拠を一つ補ってみましょう。
          </p>
        </div>
      )}
    </div>
  );
}
