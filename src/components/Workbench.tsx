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
import { $reviewQueue, $progressReady, $dot } from "../stores/session";
import { lesson, pathFor } from "../paths";
import { symbols } from "../content/glossary/notation.json";
import { terms } from "../content/glossary/terms.json";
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
  const dot = useStore($dot, { ssr: "initial" });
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
          <div className="eyebrow">Phase 01　基礎</div>
          <div data-testid="sidebar-tree" role="tree" aria-label="教材一覧">
            <a
              className="node"
              role="treeitem"
              data-node-id="M3-ATTN"
              data-state-dot={dot}
              href={lesson}
              onKeyDown={(e) => {
                if (e.key.startsWith("Arrow")) {
                  e.preventDefault();
                  e.currentTarget.focus();
                }
              }}
            >
              <i />
              M3　Attention
            </a>
          </div>
          <nav aria-label="学習ツール">
            <a href={pathFor()}>
              <BookOpen />
              ホーム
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
  const symbol = symbols.find((s) => s.id === pinned);
  useEffect(() => {
    function update() {
      let active = 0;
      stages.forEach((stage, i) => {
        if (
          (document.getElementById("stage-" + stage)?.getBoundingClientRect()
            .top ?? Infinity) < 150
        )
          active = i;
      });
      set(active);
    }
    update();
    addEventListener("scroll", update);
    return () => removeEventListener("scroll", update);
  }, []);
  return (
    <>
      <strong>M3　学習の流れ</strong>
      <p className="muted">{lenses[UI_TRACK_IDS.indexOf(track)]}</p>
      <nav data-testid="stage-indicator" aria-label="教材の段階">
        {stages.map((stage, i) => (
          <a
            data-stage={stage}
            aria-current={i === current ? "step" : undefined}
            key={stage}
            onClick={close}
            href={lesson + "?track=" + track + "#stage-" + stage}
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
    ["M3 · Attention", lesson],
    ...symbols.map((s) => [
      s.id + " · " + s.name + " " + s.nameEn,
      pathFor("reference") + "#" + s.id,
    ]),
    ...terms.map((t) => [
      [t.ja, t.en, t.alias].filter(Boolean).join(" "),
      pathFor("reference") + "#term-" + t.id,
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
          aria-label="検索"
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
  const dot = useStore($dot, { ssr: "initial" }),
    track = useStore($track);
  return (
    <div className="home">
      <div className="eyebrow">LLM-learning　/　Phase 01</div>
      <h1 data-testid="concept-statement">
        式を導き、コードで試す。
        <br />
        LLM のしくみを学ぶ。
      </h1>
      {ready ? (
        <section
          data-testid="resume-card"
          data-radius="panel"
          className="resume"
        >
          <div>
            <div className="eyebrow">Module 03　·　45 min</div>
            <h2>Attention</h2>
            <p>{lenses[UI_TRACK_IDS.indexOf(track)]}</p>
            <a
              className="primary"
              data-radius="control"
              data-testid="resume-link"
              href={lesson}
            >
              {dot === "not-started" ? "学習を始める" : "学習を再開"}
              <ArrowRight />
            </a>
          </div>
          <img
            alt="問い合わせと索引を照合するカードの図"
            src={pathFor("figures/lookup.png")}
          />
        </section>
      ) : (
        <p role="status">進捗を読み込んでいます。</p>
      )}
      <div data-testid="dag-roadmap" className="roadmap">
        <h2>学習ロードマップ</h2>
        <a data-node-id="M3-ATTN" data-state-dot={dot} href={lesson}>
          <i />
          <span> M3　Attention</span>{" "}
          <small>
            {
              {
                "not-started": "未着手",
                "in-progress": "進行中",
                passed: "合格",
                retained: "定着",
              }[dot]
            }
          </small>
          <ArrowRight />
        </a>
      </div>
    </div>
  );
}
