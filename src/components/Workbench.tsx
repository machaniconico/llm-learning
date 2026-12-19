import { useEffect, useState } from "react";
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
  pinNotation,
  setTrack,
} from "../stores/learning-store";
import { $reviewQueue, $progressReady, $overview } from "../stores/session";
import { lesson, pathFor } from "../paths";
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
  "分散と位置表現を検証する",
  "容量と計算量を比較する",
];
type DialogName = "sidebar" | "context-rail" | "search" | "";
function TrackSwitcher() {
  const selected = useStore($track);
  return (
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
          title={lenses[i]}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
              const next = e.currentTarget.parentElement!.children[
                (i + (e.key === "ArrowRight" ? 1 : 2)) % 3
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
          {["Unified", "Researcher", "Systems"][i]}
        </button>
      ))}
    </div>
  );
}
function CurriculumSidebar({
  collapsed,
  toggle,
}: {
  collapsed: boolean;
  toggle: () => void;
}) {
  const { dot } = useOverview();
  const [path, select] = useState("");
  useEffect(() => select(location.pathname), []);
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
      {!collapsed && (
        <>
          {["計算の基礎", "注意機構", "モデルと学習", "推論", "計画と評価"].map(
            (label, i) => (
              <div className="phase" key={label}>
                <div className="eyebrow">
                  Phase 0{i}　{label}
                </div>
                <div
                  role="tree"
                  aria-label={label}
                  data-testid={
                    i === 1 ? "sidebar-tree" : "sidebar-tree-phase-" + i
                  }
                >
                  {course
                    .filter((m) => m.phase === i)
                    .map((m) => (
                      <a
                        key={m.id}
                        className="node"
                        role="treeitem"
                        aria-current={
                          path.includes("/" + m.slug) ? "page" : undefined
                        }
                        data-module-id={m.id}
                        data-node-id={i === 1 ? m.id : undefined}
                        data-state-dot={dot(m.id)}
                        href={pathFor("learn/" + m.slug)}
                        onKeyDown={(e) => {
                          if (
                            !["ArrowDown", "ArrowUp", "Home", "End"].includes(
                              e.key,
                            )
                          )
                            return;
                          e.preventDefault();
                          const nodes = e.currentTarget
                            .closest("aside,.sidebar")
                            ?.querySelectorAll<HTMLElement>(
                              '[role="treeitem"]',
                            );
                          nodes?.[
                            e.key === "Home"
                              ? 0
                              : e.key === "End"
                                ? 7
                                : m.number -
                                  1 +
                                  (e.key === "ArrowDown" ? 1 : -1)
                          ]?.focus();
                        }}
                      >
                        <i /> M{m.number}　{m.title}
                      </a>
                    ))}
                </div>
              </div>
            ),
          )}
          <nav aria-label="学習ツール">
            <a href={pathFor()}>
              <BookOpen />
              ホーム
            </a>
            <a href={pathFor("diagnostic")}>
              <List />
              診断テスト
            </a>
            <a href={pathFor("capstone")}>
              <Layers3 />
              最終課題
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
        </>
      )}
    </>
  );
}
function ContextRail({ close }: { close: () => void }) {
  const [current, set] = useState(0),
    pinned = useStore($notationInspector),
    track = useStore($track);
  const [currentLesson, selectLesson] = useState(course[2]!);
  useEffect(
    () =>
      selectLesson(
        course.find((m) => location.pathname.includes(m.slug)) ?? course[2]!,
      ),
    [],
  );
  const symbol = symbols.find((s) => s.id === pinned);
  useEffect(() => {
    const sections = stages.map((stage) =>
      document.getElementById("stage-" + stage),
    );
    function update() {
      // The lab can grow after a deep link or a scroll as its worker and data load.
      const readingLine = window.innerHeight / 2;
      let active = 0;
      sections.forEach((section, i) => {
        if (section && section.getBoundingClientRect().top <= readingLine)
          active = i;
      });
      set(active);
    }
    const observer = new ResizeObserver(update);
    sections.forEach((section) => {
      if (section) observer.observe(section);
    });
    update();
    addEventListener("scroll", update);
    addEventListener("resize", update);
    return () => {
      observer.disconnect();
      removeEventListener("scroll", update);
      removeEventListener("resize", update);
    };
  }, []);
  return (
    <>
      <strong>M{currentLesson.number}　学習の流れ</strong>
      <p className="muted">{lenses[UI_TRACK_IDS.indexOf(track)]}</p>
      <nav data-testid="stage-indicator" aria-label="教材の段階">
        {stages.map((stage, i) => (
          <a
            data-stage={stage}
            aria-current={i === current ? "step" : undefined}
            key={stage}
            onClick={close}
            href={
              pathFor("learn/" + currentLesson.slug) +
              "?track=" +
              track +
              "#stage-" +
              stage
            }
          >
            <code>0{i + 1}</code>
            {labels[i]}
          </a>
        ))}
      </nav>
      <div data-testid="reference-inspector" className="inspector">
        <div className="eyebrow">Reference</div>
        {symbol ? (
          <>
            <strong>
              {symbol.id} · {symbol.name}
            </strong>
            <p>{symbol.nameEn}</p>
            <code>{symbol.shape}</code>
            <p>{symbol.definition}</p>
          </>
        ) : (
          <p>本文の記号を押すと、定義と形状をここに表示します。</p>
        )}
        <a href={pathFor("reference")}>
          記号台帳を開く <ArrowUpRight />
        </a>
      </div>
    </>
  );
}
function SearchBox() {
  const [text, query] = useState("");
  const options = [
    ...course.map((m) => [
      "M" + m.number + " · " + m.title + " " + m.en,
      pathFor("learn/" + m.slug),
    ]),
    ...symbols.map((s) => [
      s.id + " · " + s.name + " " + s.nameEn,
      pathFor("reference") + "#" + s.id,
    ]),
    ...terms.map((t) => [
      [t.ja, t.en, t.alias].filter(Boolean).join(" "),
      pathFor("reference") + "#term-" + t.id,
    ]),
    ...papers.map((p) => [
      p.ref + " " + p.pointer,
      pathFor("learn/" + p.slug) + "#stage-break",
    ]),
    ["Vaswani · Attention Is All You Need", lesson + "#stage-break"],
    ["Su · RoFormer", lesson + "#stage-break"],
  ];
  return (
    <>
      <input
        aria-label="教材を検索"
        data-testid="command-palette-input"
        value={text}
        placeholder="用語・記号・論文・教材"
        onChange={(e) => query(e.target.value)}
      />
      <div role="listbox" aria-label="検索結果">
        {options
          .filter(([title]) =>
            title!.toLowerCase().includes(text.toLowerCase()),
          )
          .map(([title, href]) => (
            <a role="option" aria-selected="false" key={title} href={href}>
              {title}
            </a>
          ))}
      </div>
    </>
  );
}
export default function TopBar({ title }: { title: string }) {
  const [drawer, open] = useState<DialogName>(""),
    [collapsed, collapse] = useState(false),
    { due, upcoming } = useStore($reviewQueue, { ssr: "initial" });
  const description = `復習キューの内訳　期限到来 ${due.length} 件、初回予定 ${upcoming.length} 件`;
  useEffect(() => {
    setTrack(parseTrack(new URL(location.href).searchParams.get("track")));
    function key(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        open("search");
      }
    }
    function pin(e: MouseEvent) {
      const id = (e.target as Element)
        .closest("button[data-notation-id]")
        ?.getAttribute("data-notation-id");
      if (id) {
        pinNotation(id);
        if (innerWidth < 1280) open("context-rail");
      }
    }
    addEventListener("keydown", key);
    dispatchEvent(new Event("shell-ready"));
    if (document.documentElement.dataset.pendingSearch) {
      delete document.documentElement.dataset.pendingSearch;
      open("search");
    }
    addEventListener("click", pin);
    return () => {
      removeEventListener("keydown", key);
      removeEventListener("click", pin);
    };
  }, []);
  const sidebar = (
    <CurriculumSidebar
      collapsed={collapsed}
      toggle={() => collapse(!collapsed)}
    />
  );
  const rail = <ContextRail close={() => open("")} />;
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
        <span className="crumb">/　{title}</span>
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
        {rail}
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
              <SearchBox />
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
  const { dot, active, selected } = useOverview();
  const cap = selected === "capstone",
    m = course.find((item) => item.id === selected) ?? course[2]!;
  const fig =
    art.figures.find(
      (f) => f.id === (cap ? "mini-capstone-vignette" : m.slug + "-vignette"),
    ) ?? art.figures[0]!;
  const track = useStore($track);
  return (
    <div className="home">
      <div className="eyebrow">LLM-learning　/　計算から評価まで</div>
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
              {cap
                ? "Capstone"
                : "Module 0" + m.number + "　·　Phase 0" + m.phase}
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
      <div data-testid="dag-roadmap" className="roadmap">
        <h2>学習ロードマップ</h2>
        <div className="map-grid">
          {course.map((item) => (
            <a
              key={item.id}
              href={pathFor("learn/" + item.slug)}
              data-node-id={item.number === 3 ? item.id : undefined}
              data-module-id={item.id}
              data-state-dot={dot(item.id)}
            >
              <i />
              <span>
                M{item.number}　{item.title}
                <small>
                  {item.prerequisites.length ? "関連 " : "用語の起点"}
                  {item.prerequisites.map((p) => (
                    <span
                      data-testid="dag-edge"
                      data-from={p}
                      data-to={item.id}
                      key={p}
                    >
                      {p.slice(0, 2)}{" "}
                    </span>
                  ))}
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
            M{m.number}　{m.title}（
            {["passed", "retained"].includes(dot(m.id))
              ? "合格済み"
              : "未合格でも受講可"}
            ）
          </a>
        ))}
    </div>
  );
}
