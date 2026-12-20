import { useState, useRef, useEffect } from "react";
import { createPythonClient } from "../runtime/python-client";
import type { PythonResponse } from "../runtime/protocol";
import { checkPythonCode } from "../runtime/resource-budget";
import { advance, db } from "../stores/session";

import { fromSlug } from "../domain/curriculum/course";
import { lessonKey } from "./course-content";
import { Play, Square, CheckCheck } from "lucide-react";
const labels = ["Pure NumPy/PyTorch", "Production", "Kernel Intuition"];
const states = {
  idle: "実行前",
  running: "実行中",
  success: "成功",
  failed: "もう一度確認",
  timeout: "時間切れ",
  error: "エラー",
  stopped: "停止しました",
};
export default function Exercise({
  exercise,
}: {
  exercise: { id: string; starterCode: string; hiddenTests: string };
}) {
  const hints = lessonKey(exercise.id).tabs;
  const [tab, setTab] = useState(0),
    [mounted, setMounted] = useState(false),
    [confirmReset, confirm] = useState(false),
    [preparing, prepare] = useState(false),
    [status, setStatus] = useState<keyof typeof states>("idle"),
    [output, setOutput] = useState(""),
    [error, setError] = useState(""),
    [draftError, warnDraft] = useState(false),
    [gradeError, warnGrade] = useState(false),
    [result, setResult] =
      useState<Extract<PythonResponse, { type: "result" }>>();
  const host = useRef<HTMLDivElement>(null),
    editor = useRef<import("codemirror").EditorView | null>(null),
    client = useRef<ReturnType<typeof createPythonClient> | null>(null),
    id = useRef(0);
  useEffect(() => {
    const el = host.current!;
    let alive = true;
    async function mount() {
      const [
        { basicSetup, EditorView },
        { python },
        { syntaxHighlighting },
        { classHighlighter },
        draft,
      ] = await Promise.all([
        import("codemirror"),
        import("@codemirror/lang-python"),
        import("@codemirror/language"),
        import("@lezer/highlight"),
        db
          .table("codeDrafts")
          .get(exercise.id)
          .catch(() => {
            warnDraft(true);
            return undefined;
          }),
      ]);
      if (!alive) return;
      editor.current = new EditorView({
        parent: el,
        doc: draft?.code ?? exercise.starterCode,
        extensions: [
          basicSetup,
          python(),
          syntaxHighlighting(classHighlighter),
          EditorView.contentAttributes.of({ "aria-label": "Python コード" }),
          EditorView.updateListener.of((u) => {
            if (u.docChanged)
              void db
                .table("codeDrafts")
                .put({
                  exerciseId: exercise.id,
                  code: u.state.doc.toString(),
                  updatedAtMs: Date.now(),
                })
                .then(
                  () => warnDraft(false),
                  () => warnDraft(true),
                );
          }),
        ],
      });
      setMounted(true);
      editor.current.scrollDOM.tabIndex = 0;
      editor.current.scrollDOM.setAttribute(
        "aria-label",
        "コードのスクロール領域",
      );
      editor.current.scrollDOM.setAttribute("role", "region");
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          observer.disconnect();
          void mount();
        }
      },
      { rootMargin: "200px" },
    );
    observer.observe(el);
    client.current = createPythonClient(async (r) => {
      if (r.type === "ready") {
        prepare(false);
        setOutput("");
        return;
      }
      if (r.type === "error") {
        setStatus(r.code === "TIMEOUT" ? "timeout" : "error");
        setError(r.code);
        setOutput(r.message);
        return;
      }
      const grade = r.grade;
      if (grade) {
        try {
          await db.transaction(
            "rw",
            ["exerciseAttempts", "moduleProgress"],
            async () => {
              await db.table("exerciseAttempts").add({
                exerciseId: exercise.id,
                passedTests: grade.passed,
                totalTests: grade.total,
                durationMs: r.durationMs,
                attemptedAtMs: Date.now(),
              });
              await advance(
                {
                  implementPassRate: grade.passed / (grade.total || 1),
                },
                fromSlug(exercise.id).id,
              );
            },
          );
        } catch {
          if (r.requestId === id.current) warnGrade(true);
        }
      }
      if (r.requestId !== id.current) return;
      setOutput(r.stdout + r.stderr);
      setResult(r);
      setStatus(r.ok ? "success" : "failed");
    });
    return () => {
      alive = false;
      observer.disconnect();
      editor.current?.destroy();
      client.current?.dispose();
    };
  }, []);
  function run(type: "run" | "grade") {
    if (!editor.current || status === "running") return;
    const code = editor.current.state.doc.toString();
    warnGrade(false);
    setResult(undefined);
    setError("");
    setOutput("");
    if (!checkPythonCode(code).ok) {
      setError("CODE_TOO_LARGE");
      setStatus("error");
      setOutput("コード上限は 64 KiB です");
      return;
    }
    confirm(false);
    prepare(type === "grade" || !client.current?.ready);
    setStatus("running");
    client.current?.run({
      type,
      code,
      requestId: ++id.current,
      hiddenTests: type === "grade" ? exercise.hiddenTests : undefined,
    });
  }
  return (
    <div data-radius="panel" className="panel" data-testid="python-exercise">
      <div className="row" role="tablist" aria-label="実装の視点">
        {labels.map((label, i) => (
          <button
            key={i}
            role="tab"
            id={"code-tab-" + i}
            tabIndex={i === tab ? 0 : -1}
            aria-controls={"code-panel-" + i}
            onKeyDown={(event) => {
              const next =
                event.key === "ArrowRight"
                  ? (i + 1) % labels.length
                  : event.key === "ArrowLeft"
                    ? (i + labels.length - 1) % labels.length
                    : event.key === "Home"
                      ? 0
                      : event.key === "End"
                        ? labels.length - 1
                        : null;
              if (next === null) return;
              event.preventDefault();
              setTab(next);
              document.getElementById("code-tab-" + next)?.focus();
            }}
            aria-selected={i === tab}
            onClick={() => setTab(i)}
          >
            {label}
          </button>
        ))}
      </div>
      {labels.map((label, i) => (
        <div
          key={label}
          role="tabpanel"
          tabIndex={0}
          aria-labelledby={"code-tab-" + i}
          id={"code-panel-" + i}
          hidden={tab !== i}
        >
          <p>
            {hints?.[i] ??
              [
                "float64 で2関数を実装します。True の位置だけを参照し、出力と重みの順で返します。",
                "PyTorch の関数に同じ形状の Q、K、V を渡す場合、is_causal=True で未来を遮断します。評価時は dropout_p=0 にします。",
                "FlashAttention は小さな領域ごとに最大値と分母を更新し、全スコアをメモリに書き戻さずに V を集約します。",
              ][i]}
          </p>
          {!hints && i === 1 && (
            <pre>
              <code>
                torch.nn.functional.scaled_dot_product_attention({" "}
                <span className="q">q</span>, <span className="k">k</span>,{" "}
                <span className="v">v</span>, is_causal=True, dropout_p=0.0 )
              </code>
            </pre>
          )}
          {!hints && i === 2 && (
            <p>
              まず <span className="q">Q</span> の行を固定します。次に{" "}
              <span className="k">K</span> と <span className="v">V</span>{" "}
              を分割して読み込み、最大値が増えたら、それまでの集計値も同じ基準にそろえ直します。
            </p>
          )}
        </div>
      ))}
      <h4>NumPy 実装演習</h4>
      <div data-testid="python-editor" ref={host} />
      <div className="row">
        <button
          disabled={!mounted || status === "running"}
          data-testid="python-run"
          onClick={() => run("run")}
        >
          <Play />
          実行
        </button>
        <button
          className="primary"
          disabled={!mounted || status === "running"}
          data-testid="python-grade"
          onClick={() => run("grade")}
        >
          <CheckCheck />
          採点
        </button>
        <button
          data-testid="python-stop"
          disabled={status !== "running"}
          onClick={() => {
            id.current++;
            client.current?.stop();
            setStatus("stopped");
          }}
        >
          <Square />
          停止
        </button>
        <button
          disabled={!mounted || status === "running"}
          aria-expanded={confirmReset}
          onClick={() => confirm(!confirmReset)}
        >
          初期コードに戻す
        </button>
      </div>
      {confirmReset && (
        <div className="row">
          <p>現在の下書きを初期コードで置き換えますか？</p>
          <button
            onClick={() => {
              confirm(false);
              editor.current?.focus();
            }}
          >
            キャンセル
          </button>
          <button
            onClick={() => {
              const view = editor.current!;
              view.dispatch({
                changes: {
                  from: 0,
                  to: view.state.doc.length,
                  insert: exercise.starterCode,
                },
                selection: { anchor: 0 },
                scrollIntoView: true,
              });
              confirm(false);
              setResult(undefined);
              setOutput("");
              setError("");
              warnGrade(false);
              setStatus("idle");
              view.focus();
            }}
          >
            戻す
          </button>
        </div>
      )}
      <p
        data-testid="python-status"
        data-status={status}
        data-error-code={error || undefined}
        role="status"
      >
        {status !== "running"
          ? states[status]
          : preparing
            ? "ランタイム準備中 (Pyodide/NumPy)"
            : "テスト実行中 (上限 5.0 秒)"}
      </p>
      {draftError && (
        <p role="alert">
          下書きを保存できません。ページを離れる前にコードをコピーしてください。
        </p>
      )}
      {gradeError && (
        <p role="alert">
          採点は終わりましたが、結果と進捗を保存できませんでした。ブラウザーの保存設定や空き容量を確認し、もう一度採点してください。
        </p>
      )}
      <pre data-testid="python-output">{output}</pre>
      {result?.grade && (
        <div
          data-testid="grade-result"
          data-passed={result.grade.passed}
          data-total={result.grade.total}
          data-all-passed={result.ok}
          data-duration-ms={result.durationMs}
        >
          {result.grade.passed} / {result.grade.total} 通過 ·{" "}
          {result.durationMs.toFixed(1)} ms
          {result.grade.results.map((r) => (
            <div key={r.name}>
              {r.passed ? "合格" : "再確認"} {r.name} {r.message}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
