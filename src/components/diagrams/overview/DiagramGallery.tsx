import {
  Blocks,
  ChartNoAxesCombined,
  Database,
  NotebookPen,
} from "lucide-react";
import { diagramCatalog } from "../../../content/diagrams/catalog";
import type { DiagramMeta } from "../../../content/diagrams/schema";
import { course } from "../../../domain/curriculum/course";
import { pathFor } from "../../../paths";

const sources = {
  concept: ["概念", Blocks],
  numerics: ["数値計算", ChartNoAxesCombined],
  fixture: ["固定データ", Database],
  learner: ["学習記録", NotebookPen],
} as const;

export function DiagramLink({
  entry,
  compact = false,
}: {
  entry: DiagramMeta;
  compact?: boolean;
}) {
  const [label, Icon] = sources[entry.source];
  return (
    <a
      className="gallery-link"
      data-source={entry.source}
      data-module={entry.slug}
      href={
        pathFor(
          entry.slug === "mini-capstone" ? "capstone" : "learn/" + entry.slug,
        ) +
        "#" +
        entry.id
      }
    >
      <span className="gallery-kind">
        <Icon size={18} aria-hidden="true" />
        {entry.id} · {label}
      </span>
      <strong>{entry.title}</strong>
      {!compact && (
        <span className="gallery-tags">
          {entry.mathIds.map((id) => (
            <span key={id}>式 {id}</span>
          ))}
          {entry.notationIds.map((id) => (
            <span key={id}>記号 {id}</span>
          ))}
        </span>
      )}
    </a>
  );
}
export default function DiagramGallery() {
  return (
    <section id="diagram-gallery">
      <h2>全図解ギャラリー</h2>
      <div className="gallery-filters">
        <label>
          モジュール
          <select id="gallery-module">
            <option value="">すべて</option>
            {course.map((m) => (
              <option key={m.id} value={m.slug}>
                M{m.number} {m.title}
              </option>
            ))}
            <option value="mini-capstone">Capstone</option>
          </select>
        </label>
        <label>
          種別
          <select id="gallery-source">
            <option value="">すべて</option>
            {Object.entries(sources).map(([id, [label]]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <output>{diagramCatalog.length} 件</output>
      </div>
      <div className="gallery-grid">
        {diagramCatalog.map((entry) => (
          <DiagramLink key={entry.id} entry={entry} />
        ))}
      </div>
    </section>
  );
}
