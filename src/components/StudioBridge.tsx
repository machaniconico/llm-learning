import { useState, type ReactNode } from "react";
import { studioExperimentFor } from "../domain/curriculum/studio-links";
import "../styles/studio-bridge.css";

function StudioCommand({ label, command }: { label: string; command: string }) {
  const [state, setState] = useState<"idle" | "copying" | "copied" | "failed">(
    "idle",
  );
  const messages = {
    idle: "",
    copying: "コピー中…",
    copied: "コピーしました",
    failed: "コピーできませんでした。コマンドを選択してコピーしてください。",
  };

  async function copyCommand() {
    setState("copying");
    try {
      await navigator.clipboard.writeText(command);
      setState("copied");
    } catch {
      setState("failed");
    }
  }

  return (
    <div>
      <p className="studio-command-label">{label}</p>
      <div className="studio-command">
        <code>{command}</code>
        <button
          type="button"
          aria-label={`${label}をコピー`}
          aria-disabled={state === "copying"}
          onClick={() => {
            if (state !== "copying") void copyCommand();
          }}
        >
          コピー
        </button>
      </div>
      <p className="studio-copy-status muted" role="status" aria-live="polite">
        {messages[state]}
      </p>
    </div>
  );
}

export default function StudioBridge({
  slug,
  children,
}: {
  slug?: string;
  children?: ReactNode;
}) {
  const {
    tab,
    title,
    description,
    command,
    url,
    launchCommand,
    highlights,
    relatedTabs,
  } = studioExperimentFor(slug);

  return (
    <section
      className="panel studio-bridge"
      id="studio-experiment"
      aria-labelledby="studio-experiment-title"
    >
      <h2 id="studio-experiment-title">{title}</h2>
      {slug && <span className="studio-tab">{tab}</span>}
      <p className="studio-description">{description}</p>
      {highlights && highlights.length > 0 && (
        <ul className="studio-highlights" role="list" aria-label="試せる機能">
          {highlights.map((highlight) => (
            <li key={highlight}>{highlight}</li>
          ))}
        </ul>
      )}
      <p className="studio-instructions">
        Studio が未起動なら、端末でリポジトリのルートから起動します。
        {launchCommand !== command && " 実験コマンドは別の端末で実行します。"}
      </p>
      <StudioCommand label="起動コマンド" command={launchCommand} />
      {launchCommand !== command && (
        <StudioCommand label="実験コマンド" command={command} />
      )}
      <div className="studio-actions">
        <a href={url} target="_blank" rel="noopener noreferrer">
          Small LLM Studio を開く (localhost:8765)
          <span className="sr-only">（新しいタブ）</span>
        </a>
        {relatedTabs?.map(({ tabId, label, url }) => (
          <a key={tabId} href={url} target="_blank" rel="noopener noreferrer">
            {label}
            <span className="sr-only">（新しいタブ）</span>
          </a>
        ))}
        {children}
      </div>
    </section>
  );
}
