import { useEffect, useRef, useState, type ReactNode } from "react";
import { Check, Copy, Plus, X } from "lucide-react";
import {
  defaults,
  filterModels,
  unitPrice,
  type Model,
} from "../domain/models/catalog";
import { course } from "../domain/curriculum/course";
import { pathFor } from "../paths";

import {
  STUDIO_RADAR_URL,
  STUDIO_START_COMMAND,
} from "../domain/curriculum/studio-links";
import { estimateVram, inferParameterCount } from "../numerics/vram";
import { formatBytesIEC } from "../numerics/cost-models";
import {
  ModelVramCalculator,
  SizeOptions,
  attentionNote,
  initialSettings,
  type Settings,
} from "./ModelVramCalculator";

type Selection = Model & { manualSize?: number };
const missing = "未取得";
const usd = (value?: number | null) =>
  value == null ? missing : "$" + unitPrice(value);
const pageSize = 24;
const count = (n?: number | null) => n?.toLocaleString("en-US") ?? missing;
const weight = (m: Model) =>
  m.router?.isOpenWeight == null
    ? missing
    : m.router.isOpenWeight
      ? "公開"
      : "非公開";
const sources = (m: Model) =>
  [m.router && "OpenRouter", m.hub && "Hugging Face"]
    .filter(Boolean)
    .join(" · ") || missing;
function Lessons({ model }: { model: Model }) {
  return (
    <div className="model-links">
      {model.lessonIds.map((id) => {
        const lesson = course.find((c) => c.id === id)!;
        return (
          <a key={id} href={pathFor("learn/" + lesson.slug)}>
            M{lesson.number} {lesson.title}
          </a>
        );
      })}
    </div>
  );
}
const metrics: [string, (m: Model) => ReactNode][] = [
  ["モデル ID", (m) => <code>{m.id}</code>],
  ["掲載元", sources],
  ["コンテキスト長", (m) => count(m.router?.contextTokens)],
  ["入力単価", (m) => usd(m.router?.pricingUsdPerToken.prompt)],
  ["出力単価", (m) => usd(m.router?.pricingUsdPerToken.completion)],
  ["入力形式", (m) => m.router?.inputModalities.join("、") || missing],
  ["出力形式", (m) => m.router?.outputModalities.join("、") || missing],
  ["公開ウェイト", weight],
  ["知識カットオフ", (m) => m.router?.knowledgeCutoff],
  [
    "OpenRouter 掲載日時",
    (m) => m.router?.listedAt?.replace("T", " ").replace(/\.\d+Z$/, " UTC"),
  ],
  ["Hugging Face ID", (m) => m.hub?.modelId ?? m.hfId],
  [
    "リポジトリ作成日時",
    (m) => m.hub?.createdAt?.replace("T", " ").replace(/\.\d+Z$/, " UTC"),
  ],
  ["ライブラリ", (m) => m.hub?.libraryName],
  ["Hub 人気順位（テキスト生成）", (m) => m.hub?.rank],
  ["Hub トレンドスコア", (m) => m.hub?.trendingScore],
  ["Hub いいね", (m) => count(m.hub?.likes)],
  ["Hub ダウンロード", (m) => count(m.hub?.downloads)],
  ["関連教材", (m) => (m.lessonIds.length ? <Lessons model={m} /> : "なし")],
];
function Comparison({
  selected,
  settings,
  setSize,
  close,
}: {
  selected: Selection[];
  settings: Settings;
  setSize: (key: string, size?: number) => void;
  close: () => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const wrapper = useRef<HTMLDivElement>(null);
  const [overflow, setOverflow] = useState(false);
  const [fade, setFade] = useState(false);
  const columns = selected.map((m) => {
    const inferred = inferParameterCount(m.title, m.id);
    const parameterCount = m.manualSize ?? inferred;
    const limit = m.router?.contextTokens;
    const exceeded = limit != null && settings.contextTokens > limit;
    const result =
      parameterCount && !exceeded
        ? estimateVram({ ...settings, parameterCount })
        : null;
    const pending = exceeded ? "上限超過のため保留" : "規模を選択";
    return {
      model: m,
      result,
      pending,
      size: (
        <>
          <select
            aria-label={m.title + " のモデル規模"}
            value={m.manualSize ?? ""}
            onChange={(e) =>
              setSize(m.key, Number(e.target.value) || undefined)
            }
          >
            <option value="">
              {inferred ? inferred / 1e9 + "B（自動）" : "規模を選択"}
            </option>
            <SizeOptions />
          </select>
          {!m.manualSize && inferred && <p>名称から推定</p>}
          {m.manualSize && (
            <p>
              手動プリセット
              {m.router?.isOpenWeight === false &&
                "（ウェイト非公開のため仮定に基づく試算）"}
            </p>
          )}
          {limit == null && <p>上限未取得。共通条件で試算します。</p>}
          {exceeded && (
            <p className="vram-over">上限 {count(limit)} tokens を超過</p>
          )}
        </>
      ),
    };
  });
  const description = "取得時点の基本単価（USD / 100万トークン）と仕様";
  useEffect(() => {
    heading.current?.focus();
  }, []);
  useEffect(() => {
    const el = wrapper.current!;
    function updateScroll() {
      const maxScroll = el.scrollWidth - el.clientWidth;
      setOverflow(maxScroll > 0);
      setFade(maxScroll - el.scrollLeft > 1);
    }
    const observer = new ResizeObserver(updateScroll);
    observer.observe(el);
    observer.observe(el.querySelector("table")!);
    el.addEventListener("scroll", updateScroll, { passive: true });
    return () => {
      observer.disconnect();
      el.removeEventListener("scroll", updateScroll);
    };
  }, []);
  return (
    <section
      onKeyDown={(e) => {
        if (e.key === "Escape" && !(e.target instanceof HTMLSelectElement))
          close();
      }}
    >
      <div className="model-bar">
        <h2 ref={heading} tabIndex={-1}>
          モデル比較
        </h2>
        {overflow && <p className="muted">横にスクロールして比較できます</p>}
      </div>
      <p className="model-comparison-description" aria-hidden="true">
        {description}
      </p>
      <p>
        重み {settings.weightPrecision.toUpperCase()} · KV{" "}
        {settings.kvPrecision.toUpperCase()} · {count(settings.contextTokens)}{" "}
        tokens · バッチ {settings.batchSize}
      </p>
      <p className="muted">{attentionNote(settings.attention)}</p>
      <div className="model-scroll-frame" data-fade={fade}>
        <div
          ref={wrapper}
          role="region"
          aria-label="モデル比較表"
          tabIndex={overflow ? 0 : undefined}
          className="model-scroll"
        >
          <table>
            <caption className="sr-only">{description}</caption>
            <thead>
              <tr>
                <th scope="col">項目</th>
                {selected.map((m) => (
                  <th scope="col" key={m.key}>
                    {m.title}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">モデル規模</th>
                {columns.map(({ model, size }) => (
                  <td key={model.key}>{size}</td>
                ))}
              </tr>
              <tr>
                <th scope="row">KV キャッシュ</th>
                {columns.map(({ model, result, pending }) => (
                  <td key={model.key}>
                    {result ? formatBytesIEC(result.kvBytes) : pending}
                  </td>
                ))}
              </tr>
              <tr>
                <th scope="row">
                  推定 VRAM 合計（{settings.weightPrecision.toUpperCase()}）
                </th>
                {columns.map(({ model, result, pending }) => (
                  <td key={model.key}>
                    <strong>
                      {result ? formatBytesIEC(result.totalBytes) : pending}
                    </strong>
                  </td>
                ))}
              </tr>
              {metrics.map(([label, value]) => (
                <tr key={label}>
                  <th scope="row">{label}</th>
                  {selected.map((m) => (
                    <td key={m.key}>{value(m) ?? missing}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <button onClick={close}>比較を閉じる</button>
    </section>
  );
}
function ModelId({ id, ready }: { id: string; ready: boolean }) {
  const [message, set] = useState("");
  async function copy() {
    try {
      await navigator.clipboard.writeText(id);
      set("コピーしました");
    } catch {
      set("ID を選択して手動でコピーしてください");
    }
  }
  return (
    <>
      <div className="model-id">
        <code>{id}</code>
        <button
          disabled={!ready}
          aria-label={id + " の ID をコピー"}
          onClick={copy}
        >
          <Copy size={16} aria-hidden />
        </button>
      </div>
      <small role="status">{message}</small>
    </>
  );
}
const filters = [
  [
    "source",
    "掲載元",
    [
      ["", "すべて"],
      ["router", "OpenRouter"],
      ["hub", "Hugging Face"],
    ],
  ],
  [
    "weight",
    "公開ウェイト",
    [
      ["", "すべて"],
      ["true", "公開"],
      ["false", "非公開"],
      ["null", missing],
    ],
  ],
  [
    "sort",
    "並び順",
    [
      ["", "教材付き・新着順"],
      ["context", "コンテキスト長順"],
      ["price", "入力単価の安い順"],
    ],
  ],
] as const;
export default function ModelCatalog({ models }: { models: Model[] }) {
  const [ready, setReady] = useState(false);
  const [conditions, setConditions] = useState(defaults);
  const [page, setPage] = useState(0);
  const [selected, select] = useState<Selection[]>([]);
  const [settings, setSettings] = useState(initialSettings);
  const [open, setOpen] = useState(false);
  const search = useRef<HTMLInputElement>(null);
  const tray = useRef<HTMLHeadingElement>(null);
  const compare = useRef<HTMLButtonElement>(null);
  const results = useRef<HTMLHeadingElement>(null);
  useEffect(() => setReady(true), []);
  const rows = filterModels(models, conditions);
  const start = page * pageSize;
  function change(patch: Partial<typeof defaults>) {
    setConditions({ ...conditions, ...patch });
    setPage(0);
  }
  function choose(next: Selection[], fromTray = false) {
    select(next);
    if (fromTray || (open && next.length < 2)) tray.current?.focus();
    if (next.length < 2) setOpen(false);
  }
  function close() {
    setOpen(false);
    compare.current?.focus();
  }
  function move(n: number) {
    setPage(n);
    results.current?.focus();
  }
  const calculator = (
    <ModelVramCalculator
      ready={ready}
      settings={settings}
      onChange={setSettings}
    />
  );
  const radar = (
    <div className="model-radar">
      <a href={STUDIO_RADAR_URL}>Studio Model Radar を開く</a>
      <p>
        自分の端末でリポジトリ直下から <code>{STUDIO_START_COMMAND}</code>{" "}
        を実行し、Studio を起動してから開いてください。
      </p>
    </div>
  );
  if (!models.length)
    return (
      <>
        {calculator}
        {radar}
        <p>掲載モデルはまだありません</p>
      </>
    );
  return (
    <>
      <div className="model-filters" role="search">
        <label>
          モデルを検索
          <input
            ref={search}
            type="search"
            disabled={!ready}
            placeholder="名前・ID・メモ・タグ"
            value={conditions.query}
            onChange={(e) => change({ query: e.target.value })}
          />
        </label>
        {filters.map(([key, label, options]) => (
          <label key={key}>
            {label}
            <select
              disabled={!ready}
              value={conditions[key]}
              onChange={(e) => change({ [key]: e.target.value })}
            >
              {options.map(([value, name]) => (
                <option key={value} value={value}>
                  {name}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <section className="model-tray">
        <div className="model-bar">
          <div>
            <h2 tabIndex={-1} ref={tray}>
              比較トレイ　{selected.length} / 3
            </h2>
            <small aria-live="polite">
              {
                [
                  "比較するモデルを2〜3件選択してください",
                  "あと1件選択してください",
                  "もう1件追加できます",
                  "上限の3件を選択中です",
                ][selected.length]
              }
            </small>
          </div>
          <div className="model-actions">
            <button
              disabled={!selected.length}
              onClick={() => choose([], true)}
            >
              全解除
            </button>
            <button
              className="primary"
              ref={compare}
              disabled={selected.length < 2}
              aria-expanded={open}
              aria-controls="comparison"
              onClick={() => (open ? close() : setOpen(true))}
            >
              {open ? "比較をたたむ" : "比較する"}
            </button>
          </div>
        </div>
        {selected.length > 0 && (
          <div className="model-chips">
            {selected.map((m) => (
              <button
                key={m.key}
                aria-label={m.title + " を解除"}
                onClick={() =>
                  choose(
                    selected.filter((x) => x.key !== m.key),
                    true,
                  )
                }
              >
                {m.title}
                <X size={16} aria-hidden />
              </button>
            ))}
          </div>
        )}
      </section>
      {calculator}
      <div id="comparison">
        {open && (
          <Comparison
            selected={selected}
            settings={settings}
            setSize={(key, manualSize) =>
              select(
                selected.map((m) => (m.key === key ? { ...m, manualSize } : m)),
              )
            }
            close={close}
          />
        )}
      </div>
      {radar}
      <div className="model-bar">
        <h2 ref={results} tabIndex={-1} aria-live="polite">
          掲載モデル　{rows.length}件
        </h2>
        <button
          disabled={!ready}
          onClick={() => {
            change(defaults);
            search.current?.focus();
          }}
        >
          条件をクリア
        </button>
      </div>
      {!rows.length ? (
        <p>条件に一致するモデルがありません</p>
      ) : (
        <>
          <div className="muted">取得時点の基本単価（USD / 100万トークン）</div>
          <div className="model-list">
            {rows.slice(start, start + pageSize).map((m) => {
              const active = selected.some((x) => x.key === m.key);
              return (
                <article key={m.key} data-selected={active}>
                  <div>
                    <small>{sources(m)}</small>
                    <h3>{m.title}</h3>
                    <ModelId id={m.id} ready={ready} />
                    {m.note && <p>{m.note}</p>}
                    <Lessons model={m} />
                  </div>
                  <dl>
                    {[
                      ["コンテキスト長", count(m.router?.contextTokens)],
                      ["入力単価", usd(m.router?.pricingUsdPerToken.prompt)],
                      [
                        "出力単価",
                        usd(m.router?.pricingUsdPerToken.completion),
                      ],
                      ["公開ウェイト", weight(m)],
                    ].map(([label, value]) => (
                      <div key={label}>
                        <dt>{label}</dt>
                        <dd>{value}</dd>
                      </div>
                    ))}
                  </dl>
                  <div className="model-buttons">
                    <button
                      disabled={!ready || (!active && selected.length === 3)}
                      aria-pressed={active}
                      onClick={() =>
                        choose(
                          active
                            ? selected.filter((x) => x.key !== m.key)
                            : [...selected, m],
                        )
                      }
                    >
                      {active ? (
                        <Check size={16} aria-hidden />
                      ) : (
                        <Plus size={16} aria-hidden />
                      )}
                      {active ? "比較から解除" : "比較に追加"}
                    </button>
                    {active && (
                      <button onClick={() => tray.current?.focus()}>
                        比較トレイへ
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
          <div className="model-bar">
            <button disabled={!ready || !page} onClick={() => move(page - 1)}>
              前のページ
            </button>
            <span role="status">
              {start + 1}〜{Math.min(start + pageSize, rows.length)}件
            </span>
            <button
              disabled={!ready || start + pageSize >= rows.length}
              onClick={() => move(page + 1)}
            >
              次のページ
            </button>
          </div>
        </>
      )}
    </>
  );
}
