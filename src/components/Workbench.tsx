import LlmPipelineMap from "./diagrams/overview/LlmPipelineMap";
import StudioBridge from "./StudioBridge";
import { useEffect, useState, useRef } from "react";
import { useStore } from "@nanostores/react";
import * as Dialog from "@radix-ui/react-dialog";
import {
  BookOpen,
  PanelLeft,
  Search,
  Menu,
  List,
  SunMoon,
  ArrowUpRight,
  ChartNoAxesColumn,
  LibraryBig,
  RotateCcw,
  X,
  ArrowRight,
  Layers3,
} from "lucide-react";
import {
  UI_TRACK_IDS,
  applyTrackToUrl,
  parseTrack,
} from "../curriculum/tracks";
import {
  $track,
  $notationInspector,
  clearNotation,
  pinNotation,
  setTrack,
} from "../stores/learning-store";
import { $reviewQueue, $progressReady, $overview } from "../stores/session";
import { diagramCatalog } from "../content/diagrams/catalog";
import { pathFor } from "../paths";
import { symbols as baseSymbols } from "../content/glossary/notation.json";
import { terms as baseTerms } from "../content/glossary/terms.json";
import { papers } from "../content/glossary/papers.json";
import extra from "../content/glossary/notation-1b.json";
import additions from "../content/glossary/terms-1b.json";
import { course } from "../domain/curriculum/course";
import { toDotLevel } from "../domain/progress/mastery-fsm";
import art from "../content/figures/generated.json";
const symbols = [...baseSymbols, ...extra.symbols];
const terms = [
  ...baseTerms,
  ...additions.terms.map((t) => ({ ...t, alias: "" })),
];
function useOverview() {
  const { rows, start } = useStore($overview, { ssr: "initial" });
  const active = rows
    .filter((r) => r.state === "in_progress")
    .sort((a, b) => b.updatedAtMs - a.updatedAtMs)[0];
  const selected = active?.moduleId ?? start;
  return {
    dot: (id: string) =>
      toDotLevel(rows.find((r) => r.moduleId === id)?.state ?? "available"),
    active,
    selected,
  };
}
const stages = [
  "intuition",
  "derive",
  "lab",
  "implement",
  "break",
  "estimate-defend",
];
const labels = [
  "直感と動機",
  "式の導出",
  "実験室",
  "実装と採点",
  "異常の診断",
  "見積もりと設計",
];
const lenses = [
  "式・実験・実装を順に進める",
  "式の前提と実験結果を検証する",
  "実装手順と計算資源に注目する",
];
type DialogName = "sidebar" | "context-rail" | "search" | "";
function TrackSwitcher() {
  const selected = useStore($track);
  const [count, setCount] = useState(0);
  useEffect(() => {
    const main = document.querySelector("main")!;
    main.dataset.track = selected;
    const targets = {
      unified: "article > section > h2, .diagram-heading",
      research: '[data-testid="math-block"], .diagram-frame figcaption',
      systems:
        "#stage-implement > h2, #stage-estimate-defend > h2, #capstone-measure, .diagram-controls, .diagram-result b",
    };
    function highlight() {
      main
        .querySelectorAll("[data-track-focus]")
        .forEach((el) => el.removeAttribute("data-track-focus"));
      const nodes = main.querySelectorAll<HTMLElement>(targets[selected]);
      nodes.forEach((el) => (el.dataset.trackFocus = selected));
      main
        .querySelectorAll<HTMLElement>("[data-diagram-id]")
        .forEach((el) => (el.dataset.track = selected));
      setCount(nodes.length);
    }
    highlight();
    const observer = new MutationObserver((records) => {
      if (
        records.some((r) =>
          Array.from(r.addedNodes).some(
            (n) =>
              n instanceof Element &&
              (n.matches("[data-diagram-id]") ||
                n.querySelector("[data-diagram-id]")),
          ),
        )
      )
        highlight();
    });
    observer.observe(main, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [selected]);
  return (
    <div className="track-selector">
      <div
        className="tabs"
        data-testid="track-switcher"
        role="tablist"
        aria-label="学習の視点"
      >
        {UI_TRACK_IDS.map((t, i) => (
          <button
            key={t}
            data-testid={"track-" + t}
            role="tab"
            aria-selected={selected === t}
            tabIndex={selected === t ? 0 : -1}
            title={lenses[i]}
            onKeyDown={(e) => {
              if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
                const next = e.currentTarget.parentElement!.children[
                  (i +
                    UI_TRACK_IDS.length +
                    (e.key === "ArrowRight" ? 1 : -1)) %
                    UI_TRACK_IDS.length
                ] as HTMLButtonElement;
                next.focus();
                next.click();
              }
            }}
            onClick={() => {
              setTrack(t);
              history.replaceState(
                history.state,
                "",
                applyTrackToUrl(location.href, t),
              );
            }}
          >
            {["Unified 総合", "Researcher 研究", "Systems 実装"][i]}
          </button>
        ))}
      </div>
      <div className="lens" aria-live="polite">
        {lenses[UI_TRACK_IDS.indexOf(selected)]}
        <span className="sr-only">、強調 {count} 件</span>
      </div>
    </div>
  );
}
const curriculumNodes = [
  ...course,
  {
    number: course.length + 1,
    id: "capstone",
    slug: "capstone",
    phase: 4,
    title: "最終課題",
  },
];
function CurriculumSidebar({
  collapsed,
  toggle,
  home,
}: {
  collapsed: boolean;
  toggle: () => void;
  home: boolean;
}) {
  const { dot } = useOverview();
  const [path, select] = useState("");
  useEffect(() => select(location.pathname), []);
  // Home groups the eight roadmap modules together, with the final project directly below.
  const separateProject = home && !collapsed;
  function node(m: (typeof curriculumNodes)[number]) {
    const cap = m.id === "capstone";
    const name = cap
      ? "最終課題 Mini-Capstone"
      : "M" + m.number + " " + m.title;
    return (
      <a
        key={m.id}
        className="node"
        role={cap && separateProject ? undefined : "treeitem"}
        aria-current={path.includes("/" + m.slug) ? "page" : undefined}
        data-module-id={m.id}
        data-node-id={m.phase === 1 ? m.id : undefined}
        data-state-dot={dot(m.id)}
        href={pathFor(cap ? m.slug : "learn/" + m.slug)}
        aria-label={collapsed ? name : undefined}
        title={name}
        onKeyDown={(e) => {
          if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
          e.preventDefault();
          const nodes = Array.from(
            e.currentTarget
              .closest("aside,.sidebar")!
              .querySelectorAll<HTMLElement>(".node"),
          );
          const next =
            e.key === "Home"
              ? 0
              : e.key === "End"
                ? nodes.length - 1
                : nodes.indexOf(e.currentTarget) +
                  (e.key === "ArrowDown" ? 1 : -1);
          nodes[next]?.focus();
        }}
      >
        <i aria-hidden="true" />
        <span>
          {cap ? (collapsed ? "終" : "Mini-Capstone") : "M" + m.number}
        </span>{" "}
        {!collapsed && m.title}
      </a>
    );
  }
  return (
    <>
      <div className="row spread">
        {!collapsed && <strong>カリキュラム</strong>}
        <button
          className="icon fold-control"
          data-testid="sidebar-collapse"
          aria-label="目次の幅を切り替える"
          onClick={toggle}
        >
          <PanelLeft />
        </button>
      </div>
      {["計算の基礎", "注意機構", "モデルと学習", "推論", "計画と評価"].map(
        (label, i) => (
          <div className="phase" key={label}>
            {!collapsed && (
              <div className="eyebrow row">
                <span aria-hidden="true">Phase 0{i}</span>
                {label}
              </div>
            )}
            <div
              role="tree"
              aria-label={label}
              data-testid={i === 1 ? "sidebar-tree" : "sidebar-tree-phase-" + i}
            >
              {(separateProject ? course : curriculumNodes)
                .filter((m) => m.phase === i)
                .map(node)}
            </div>
          </div>
        ),
      )}
      {separateProject && (
        <div className="phase">{node(curriculumNodes.at(-1)!)}</div>
      )}
      {!collapsed && (
        <nav aria-label="学習ツール">
          <a href={pathFor()}>
            <BookOpen />
            ホーム
          </a>
          <a href={pathFor("diagnostic")}>
            <List />
            診断テスト
          </a>

          <a href={pathFor("review")}>
            <RotateCcw />
            復習
          </a>
          <a href={pathFor("reference")}>
            <LibraryBig />
            記号台帳
          </a>
          <a href={pathFor("progress")}>
            <ChartNoAxesColumn />
            進捗と保存
          </a>
        </nav>
      )}
    </>
  );
}
const lessonSections = stages.map((stage, i) => ({
  id: "stage-" + stage,
  label: labels[i]!,
}));
const capSections = [
  { id: "capstone-example", label: "倍率の考え方" },
  { id: "capstone-record", label: "実験記録" },
  { id: "capstone-measure", label: "見積もりと実測" },
  { id: "capstone-design", label: "設計の説明" },
];
function useReadingPosition(sections: typeof lessonSections) {
  const [current, set] = useState(0);
  useEffect(() => {
    const main = document.querySelector("main")!;
    function update() {
      let index = 0;
      sections.forEach(({ id }, i) => {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top <= innerHeight / 2) index = i;
      });
      set(index);
    }
    const observer = new ResizeObserver(update);
    observer.observe(main);
    update();
    addEventListener("scroll", update);
    addEventListener("resize", update);
    return () => {
      observer.disconnect();
      removeEventListener("scroll", update);
      removeEventListener("resize", update);
    };
  }, [sections]);
  return current;
}
function Definition({ symbol }: { symbol: (typeof symbols)[number] }) {
  return (
    <>
      <strong>
        {symbol.id} · {symbol.name}
      </strong>{" "}
      <code>{symbol.shape}</code>
      <p>
        {symbol.nameEn} · {symbol.definition}
      </p>
    </>
  );
}
function ContextRail({
  close,
  slug,
  current,
  minutes,
  recent,
  inspect,
}: {
  close: () => void;
  slug?: string;
  current: number;
  minutes?: number;
  recent: string[];
  inspect: (id: string) => void;
}) {
  const pinned = useStore($notationInspector);
  const symbol = symbols.find((s) => s.id === pinned);
  const cap = slug === "mini-capstone";
  const sections = cap ? capSections : lessonSections;
  const lesson = course.find((m) => m.slug === slug);
  const stage = sections[current]!.id;
  const diagrams = diagramCatalog.filter(
    (d) =>
      d.slug === slug &&
      (d.id === "CAP-03" ? "capstone-measure" : d.stage) === stage,
  );
  const [inline, setInline] = useState<string[]>([]);
  useEffect(() => {
    const section = document.getElementById(stage);
    setInline(
      Array.from(
        section?.querySelectorAll<HTMLElement>("[data-notation-id]") ?? [],
        (el) => el.dataset.notationId!,
      ),
    );
  }, [stage]);
  const related = Array.from(
    new Set([...inline, ...diagrams.flatMap((d) => [...d.notationIds])]),
  );
  function chips(ids: string[]) {
    return (
      <div className="row">
        {ids.map((id) => (
          <button
            key={id}
            onClick={() => inspect(id)}
            aria-pressed={id === pinned}
          >
            {id}
          </button>
        ))}
      </div>
    );
  }
  return (
    <>
      {slug && (
        <>
          <strong>
            {cap ? "最終課題" : "M" + lesson?.number + " 学習の流れ"}
          </strong>
          {minutes && (
            <div className="muted">
              残り約{" "}
              {Math.ceil(
                (minutes * (sections.length - current)) / sections.length,
              )}{" "}
              分
            </div>
          )}
          <nav data-testid="stage-indicator" aria-label="教材の段階">
            {sections.map(({ id, label }, i) => (
              <a
                key={id}
                href={"#" + id}
                data-stage={id.replace(/^stage-/, "")}
                data-stage-state={
                  current === i ? "current" : i < current ? "done" : "todo"
                }
                aria-current={current === i ? "step" : undefined}
                onClick={close}
              >
                <code>0{i + 1}</code>
                {label}
              </a>
            ))}
          </nav>
          {diagrams.length > 0 && (
            <nav aria-label="この段階の図解" className="diagram-index">
              <strong>この段階の図解</strong>
              {diagrams.map((d) => (
                <a
                  key={d.id}
                  href={"#" + d.id}
                  onClick={(e) => {
                    const target = document.getElementById(d.id);
                    if (!target) return;
                    e.preventDefault();
                    close();
                    history.pushState(null, "", "#" + d.id);
                    requestAnimationFrame(() =>
                      target.scrollIntoView({
                        behavior: matchMedia("(prefers-reduced-motion: reduce)")
                          .matches
                          ? "instant"
                          : "smooth",
                      }),
                    );
                  }}
                >
                  {d.title}
                </a>
              ))}
            </nav>
          )}
        </>
      )}
      <div
        data-testid="reference-inspector"
        className="inspector"
        aria-live="polite"
      >
        <div className="eyebrow">記号の参照</div>
        {chips(related)}
        {symbol ? (
          <Definition symbol={symbol} />
        ) : (
          <p>本文の記号を押すと、定義と形状をここに表示します。</p>
        )}
        {recent.length > 0 && (
          <>
            <small>最近の参照</small>
            {chips(recent)}
          </>
        )}
        <a href={pathFor("reference")}>
          記号台帳を開く <ArrowUpRight />
        </a>
      </div>
    </>
  );
}
function SearchBox({
  slug,
  recent,
  close,
}: {
  slug?: string;
  recent: string[];
  close: () => void;
}) {
  const [text, query] = useState("");
  const [index, select] = useState(0);
  const track = useStore($track);
  const chapter = (s: string) =>
    pathFor(s === "mini-capstone" ? "capstone" : "learn/" + s);
  const entries = [
    {
      group: "資料",
      title: "モデル図鑑・LLM モデル比較",
      href: pathFor("models"),
      local: false,
    },
    ...course.map((m) => ({
      group: "教材",
      title: "M" + m.number + " · " + m.title + " " + m.en,
      href: chapter(m.slug),
      local: m.slug === slug,
    })),
    {
      group: "教材",
      title: "最終課題 Mini-Capstone",
      href: chapter("mini-capstone"),
      local: slug === "mini-capstone",
    },
    ...diagramCatalog.map((d) => ({
      group: "図解",
      title: d.id + " · " + d.title,
      href: chapter(d.slug) + "#" + d.id,
      local: d.slug === slug,
    })),
    ...symbols.map((s) => ({
      group: "記号",
      title: s.id + " · " + s.name + " " + s.nameEn,
      href: pathFor("reference") + "#" + s.id,
      local:
        recent.includes(s.id) ||
        diagramCatalog.some(
          (d) => d.slug === slug && d.notationIds.some((id) => id === s.id),
        ),
    })),
    ...terms.map((t) => ({
      group: "用語",
      title: [t.ja, t.en, t.alias].filter(Boolean).join(" "),
      href: pathFor("reference") + "#term-" + t.id,
      local: false,
    })),
    ...papers.map((p) => ({
      group: "論文",
      title: p.ref + " " + p.pointer.replaceAll("\u3000", " "),
      href: chapter(p.slug) + "#stage-break",
      local: p.slug === slug,
    })),
  ];
  const q = text.trim().toLowerCase();
  const options = q
    ? entries.filter((o) => (o.group + " " + o.title).toLowerCase().includes(q))
    : entries
        .filter((o) => o.local || (!slug && o.group === "教材"))
        .slice(0, 12);
  useEffect(() => {
    document
      .getElementById("option-" + index)
      ?.scrollIntoView({ block: "nearest" });
  }, [index, text]);
  return (
    <>
      <input
        role="combobox"
        aria-expanded={options.length > 0}
        aria-controls="results"
        aria-activedescendant={options.length ? "option-" + index : undefined}
        aria-label="教材を検索"
        data-testid="command-palette-input"
        value={text}
        placeholder="教材・図解・記号・用語・論文"
        onChange={(e) => {
          query(e.target.value);
          select(0);
        }}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing || !options.length) return;
          if (e.key === "Enter") {
            e.preventDefault();
            document.getElementById("option-" + index)?.click();
          }
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            select(
              (index + options.length + (e.key === "ArrowDown" ? 1 : -1)) %
                options.length,
            );
          }
        }}
      />
      <div
        hidden={!options.length}
        role="listbox"
        id="results"
        aria-label="検索結果"
      >
        {Array.from(new Set(options.map((o) => o.group))).map((group) => (
          <div key={group} role="group" aria-label={group}>
            <h3 aria-hidden="true" className="eyebrow">
              {group}
            </h3>
            {options.map(
              (o, i) =>
                o.group === group && (
                  <a
                    role="option"
                    tabIndex={-1}
                    id={"option-" + i}
                    key={i}
                    aria-selected={i === index}
                    href={
                      track === "unified"
                        ? o.href
                        : applyTrackToUrl(
                            new URL(o.href, location.href).href,
                            track,
                          )
                    }
                    onClick={close}
                  >
                    {o.title}
                  </a>
                ),
            )}
          </div>
        ))}
      </div>
      {!options.length && <p role="status">見つかりません</p>}
    </>
  );
}
export default function TopBar({
  title,
  slug,
  minutes,
}: {
  title: string;
  slug?: string;
  minutes?: number;
}) {
  const sections = slug === "mini-capstone" ? capSections : lessonSections;
  const current = useReadingPosition(sections);
  const [recent, remember] = useState<string[]>([]);
  useEffect(() => {
    try {
      const stored: unknown = JSON.parse(
        sessionStorage.getItem("llm-learning:notation") ?? "[]",
      );
      if (Array.isArray(stored))
        remember(
          stored.filter((id) => symbols.some((s) => s.id === id)).slice(0, 5),
        );
    } catch {
      /* Storage may be unavailable in private browsing. */
    }
  }, []);
  useEffect(() => {
    if (!recent.length) return;
    try {
      sessionStorage.setItem("llm-learning:notation", JSON.stringify(recent));
    } catch {
      /* Keep the in-memory history. */
    }
  }, [recent]);
  const origin = useRef<HTMLElement | null>(null);
  const pinned = useStore($notationInspector);
  const symbol = symbols.find((s) => s.id === pinned);
  function inspect(id: string) {
    pinNotation(id);
    remember((ids) => [id, ...ids.filter((i) => i !== id)].slice(0, 5));
  }
  function dismiss() {
    clearNotation();
    origin.current?.focus();
    origin.current = null;
  }
  const [drawer, open] = useState<DialogName>(""),
    [collapsed, collapse] = useState(false),
    { due, upcoming } = useStore($reviewQueue, { ssr: "initial" });
  const description = `復習キューの内訳は期限到来 ${due.length} 件、初回予定 ${upcoming.length} 件`;
  useEffect(() => {
    setTrack(parseTrack(new URL(location.href).searchParams.get("track")));
    function key(e: KeyboardEvent) {
      if (
        e.key === "Escape" &&
        innerWidth < 1280 &&
        !document.querySelector('[role="dialog"]') &&
        $notationInspector.get()
      )
        dismiss();
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        open("search");
      }
    }
    function pin(e: MouseEvent) {
      const button = (e.target as Element).closest<HTMLElement>(
        "button[data-notation-id]",
      );
      if (button?.dataset.notationId) {
        origin.current = button;
        inspect(button.dataset.notationId);
      }
    }
    function alignHash() {
      const id = location.hash.slice(1);
      if (!diagramCatalog.some((d) => d.id === id)) return;
      const target = document.getElementById(id);
      if (target) target.scrollIntoView();
      else {
        const observer = new MutationObserver(() => {
          const frame = document.getElementById(id);
          if (frame) {
            observer.disconnect();
            if (location.hash === "#" + id) frame.scrollIntoView();
          }
        });
        observer.observe(document.querySelector("main")!, {
          subtree: true,
          childList: true,
        });
        return () => observer.disconnect();
      }
    }
    const disconnect = alignHash();
    addEventListener("keydown", key);
    dispatchEvent(new Event("shell-ready"));
    if (document.documentElement.dataset.pendingSearch) {
      delete document.documentElement.dataset.pendingSearch;
      open("search");
    }
    addEventListener("click", pin);
    return () => {
      disconnect?.();
      removeEventListener("keydown", key);
      removeEventListener("click", pin);
    };
  }, []);
  const sidebar = (
    <CurriculumSidebar
      home={title === "ホーム"}
      collapsed={collapsed && drawer !== "sidebar"}
      toggle={() => collapse(!collapsed)}
    />
  );
  const rail = (
    <ContextRail
      slug={slug}
      current={current}
      minutes={minutes}
      recent={recent}
      inspect={inspect}
      close={() => open("")}
    />
  );
  return (
    <>
      <header data-testid="topbar">
        <button
          data-testid="sidebar-toggle"
          className="icon sidebar-toggle"
          aria-label="教材一覧"
          onClick={() => open("sidebar")}
        >
          <Menu />
        </button>
        <a className="brand" href={pathFor()}>
          <Layers3 />
          LLM-learning
        </a>
        <span className="crumb">
          <span aria-hidden="true">/</span>
          {title}
        </span>
        <TrackSwitcher />
        <button
          data-testid="command-palette-button"
          className="icon"
          aria-label="検索 Ctrl K"
          onClick={() => open("search")}
        >
          <Search />
          <kbd>Ctrl K</kbd>
        </button>
        <span className="sr-only" id="review-summary">
          {description}
        </span>
        <a
          aria-describedby="review-summary"
          title={description}
          data-testid="srs-badge"
          className="badge"
          href={pathFor("review")}
        >
          Review: {due.length + upcoming.length}
        </a>
        <button
          data-testid="theme-toggle"
          className="icon"
          aria-label="配色切替"
          onClick={() => {
            const root = document.documentElement;
            root.dataset.theme =
              root.dataset.theme === "dark" ? "light" : "dark";
            localStorage.setItem("llm-learning:theme", root.dataset.theme);
          }}
        >
          <SunMoon />
        </button>
        <button
          data-testid="rail-toggle"
          className="icon rail-toggle"
          aria-label="参照と段階"
          onClick={() => open("context-rail")}
        >
          <List />
        </button>
      </header>
      {slug && (
        <div className="stage-strip" data-testid="stage-progress-strip">
          {current + 1} / {sections.length} {sections[current]!.label}
          <progress
            aria-label="現在の段階"
            max={sections.length}
            value={current + 1}
          />
        </div>
      )}
      {symbol && (
        <div
          className="mini-inspector"
          data-testid="mini-inspector"
          role="status"
        >
          <button
            className="icon"
            aria-label="記号の参照を閉じる"
            onClick={dismiss}
          >
            <X />
          </button>
          <Definition symbol={symbol} />
        </div>
      )}
      <aside
        data-testid={drawer === "sidebar" ? undefined : "sidebar"}
        className={"side " + (collapsed ? "fold" : "")}
      >
        {sidebar}
      </aside>
      <aside
        data-testid={drawer === "context-rail" ? undefined : "context-rail"}
        className="rail"
      >
        {drawer !== "context-rail" && rail}
      </aside>
      <Dialog.Root
        open={!!drawer}
        onOpenChange={(shown) => {
          if (!shown) open("");
        }}
      >
        <Dialog.Portal>
          <Dialog.Overlay className="overlay" />
          <Dialog.Content
            className={"dialog " + drawer}
            aria-describedby={undefined}
            data-testid={drawer}
          >
            <Dialog.Title>
              {drawer === "search"
                ? "横断検索"
                : drawer === "sidebar"
                  ? "教材とツール"
                  : "参照と段階"}
            </Dialog.Title>
            {drawer === "search" ? (
              <SearchBox slug={slug} recent={recent} close={() => open("")} />
            ) : drawer === "sidebar" ? (
              sidebar
            ) : (
              rail
            )}
            <Dialog.Close className="icon close" aria-label="閉じる">
              <X />
            </Dialog.Close>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </>
  );
}
export function Home() {
  const ready = useStore($progressReady, { ssr: "initial" });
  const { active, selected } = useOverview();
  const cap = selected === "capstone",
    m = course.find((item) => item.id === selected) ?? course[2]!;
  const fig =
    art.figures.find(
      (f) => f.id === (cap ? "mini-capstone-vignette" : m.slug + "-vignette"),
    ) ?? art.figures[0]!;
  const track = useStore($track);
  return (
    <div className="home">
      <div className="eyebrow row">
        LLM-learning<span aria-hidden="true">/</span>計算から評価まで
      </div>
      <h1 data-testid="concept-statement">
        式を導き、コードで試す。
        <br />
        LLM のしくみを学ぶ。
      </h1>
      {ready ? (
        <section
          data-testid="resume-card"
          className="resume"
          data-radius="panel"
        >
          <div>
            <div className="eyebrow">
              {cap ? (
                "Capstone"
              ) : (
                <span className="row">
                  Module 0{m.number}
                  <span aria-hidden="true">·</span>Phase 0{m.phase}
                </span>
              )}
            </div>
            <h2>{cap ? "最終課題" : m.title}</h2>
            <p>{lenses[UI_TRACK_IDS.indexOf(track)]}</p>
            <div className="row">
              <a
                className="primary"
                data-radius="control"
                data-testid="resume-link"
                href={pathFor(cap ? "capstone" : "learn/" + m.slug)}
              >
                {active ? "学習を再開" : "学習を始める"}
                <ArrowRight />
              </a>
              <a data-testid="diagnostic-cta" href={pathFor("diagnostic")}>
                診断テストへ
              </a>
            </div>
          </div>
          <img src={pathFor(fig.file)} alt={fig.alt} />
        </section>
      ) : (
        <p role="status">進捗を読み込んでいます。</p>
      )}
      <Roadmap />
    </div>
  );
}
function Roadmap() {
  const { dot } = useOverview();
  const grid = useRef<HTMLDivElement>(null);
  const [active, activate] = useState("");
  const [paths, setPaths] = useState<{ from: string; to: string; d: string }[]>(
    [],
  );
  useEffect(() => {
    const root = grid.current!;
    const cards = Array.from(root.querySelectorAll("a"));
    function draw() {
      const bounds = root.getBoundingClientRect();
      const boxes = new Map(
        cards.map((card) => [
          card.dataset.moduleId!,
          card.getBoundingClientRect(),
        ]),
      );
      const vertical = matchMedia("(max-width: 1010px)").matches;
      setPaths(
        course.flatMap((item) =>
          item.prerequisites.map((from) => {
            const a = boxes.get(from)!,
              b = boxes.get(item.id)!;
            const x = (vertical ? a.left + a.width / 2 : a.right) - bounds.left;
            const y = (vertical ? a.bottom : a.top + a.height / 2) - bounds.top;
            const endX =
              (vertical ? b.left + b.width / 2 : b.left) - bounds.left;
            const endY = (vertical ? b.top : b.top + b.height / 2) - bounds.top;
            const midX = (x + endX) / 2,
              midY = (y + endY) / 2;
            const curve = vertical
              ? [x, midY, endX, midY]
              : [midX, y, midX, endY];
            return {
              from,
              to: item.id,
              d:
                "M " +
                x +
                " " +
                y +
                " C " +
                curve.join(" ") +
                " " +
                endX +
                " " +
                endY,
            };
          }),
        ),
      );
    }
    const observer = new ResizeObserver(draw);
    cards.forEach((card) => observer.observe(card));
    observer.observe(root);
    return () => observer.disconnect();
  }, []);
  const selected = course.find((m) => m.id === active);
  function relation(from: string, to: string) {
    return active === to ? "parent" : active === from ? "child" : undefined;
  }
  return (
    <div data-testid="dag-roadmap" className="roadmap">
      <div className="wave-launch">
        <h2>学習ロードマップ</h2>
        <div className="wave-buttons">
          <Dialog.Root>
            <Dialog.Trigger>全体図</Dialog.Trigger>
            <Dialog.Portal>
              <Dialog.Overlay className="overlay" />
              <Dialog.Content
                className="dialog wave-dialog"
                aria-describedby={undefined}
              >
                <div className="wave-launch">
                  <Dialog.Title>LLM 全体図</Dialog.Title>
                  <Dialog.Close>閉じる</Dialog.Close>
                </div>
                <LlmPipelineMap />
              </Dialog.Content>
            </Dialog.Portal>
          </Dialog.Root>
          <Dialog.Root>
            <Dialog.Trigger>Studio 実機実験</Dialog.Trigger>
            <Dialog.Portal>
              <Dialog.Overlay className="overlay" />
              <Dialog.Content
                className="dialog wave-dialog studio-dialog"
                aria-modal="true"
                aria-describedby={undefined}
              >
                <div className="wave-launch">
                  <Dialog.Title>Studio 実機実験</Dialog.Title>
                  <Dialog.Close>閉じる</Dialog.Close>
                </div>
                <StudioBridge>
                  {course.map(({ id, slug, number, title }) => (
                    <a
                      key={id}
                      href={pathFor("learn/" + slug) + "#studio-experiment"}
                    >
                      M{number} {title}の実機実験へ
                    </a>
                  ))}
                  <a href={pathFor("capstone") + "#studio-experiment"}>
                    最終課題の実機実験へ
                  </a>
                </StudioBridge>
              </Dialog.Content>
            </Dialog.Portal>
          </Dialog.Root>
        </div>
      </div>
      <div className="map-grid" ref={grid}>
        <svg className="edges" aria-hidden="true" width="100%" height="100%">
          {paths.map(({ from, to, d }) => (
            <path
              key={from + to}
              data-testid="dag-edge"
              data-from={from}
              data-to={to}
              d={d}
              data-relation={relation(from, to)}
            />
          ))}
        </svg>
        {course.map((item) => (
          <a
            key={item.id}
            href={pathFor("learn/" + item.slug)}
            data-node-id={item.number === 3 ? item.id : undefined}
            data-module-id={item.id}
            data-state-dot={dot(item.id)}
            data-relation={
              selected?.prerequisites.some((p) => p === item.id)
                ? "parent"
                : item.prerequisites.some((p) => p === active)
                  ? "child"
                  : undefined
            }
            onMouseEnter={() => activate(item.id)}
            onMouseLeave={() => activate("")}
            onFocus={() => activate(item.id)}
            onBlur={() => activate("")}
          >
            <i aria-hidden="true" />
            <span>
              <b>M{item.number}</b> {item.title}
              <small>
                {item.prerequisites.length
                  ? "前提 " +
                    item.prerequisites.map((p) => p.slice(0, 2)).join("・")
                  : "用語の起点"}
              </small>
            </span>
            <span className="sr-only">
              {
                {
                  "not-started": "未着手",
                  "in-progress": "進行中",
                  passed: "合格",
                  retained: "定着",
                }[dot(item.id)]
              }
            </span>
          </a>
        ))}
      </div>
    </div>
  );
}
export function Prerequisites({ slug }: { slug: string }) {
  const { dot } = useOverview();
  const current = course.find((m) => m.slug === slug)!;
  return (
    <div className="prerequisites">
      <small>関連する前提知識</small>
      {course
        .filter((m) => current.prerequisites.includes(m.id))
        .map((m) => (
          <a href={pathFor("learn/" + m.slug)} key={m.id}>
            M{m.number} {m.title}（
            {["passed", "retained"].includes(dot(m.id))
              ? "合格済み"
              : "未合格でも受講可"}
            ）
          </a>
        ))}
    </div>
  );
}
