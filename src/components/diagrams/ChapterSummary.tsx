import { chapterDiagrams, summaries } from "../../content/diagrams/summaries";
import { fromSlug } from "../../domain/curriculum/course";
import { DiagramLink } from "./overview/DiagramGallery";

export default function ChapterSummary({ slug }: { slug: string }) {
  const chapter = fromSlug(slug);
  const summary = summaries[chapter.slug];
  return (
    <div className="chapter-summary" data-testid="chapter-summary">
      <h2>
        <span>M{chapter.number}</span> {chapter.title}の要点
      </h2>
      <code>{summary.formula}</code>
      <p>{summary.meaning}</p>
      <dl>
        <dt>計算とメモリ</dt>
        <dd>{summary.cost}</dd>
        <dt>典型バグ</dt>
        <dd>{summary.bug}</dd>
        <dt>設計の選択</dt>
        <dd>{summary.tradeoff}</dd>
      </dl>
      <strong>図で振り返る</strong>
      {chapterDiagrams(slug).map((entry) => (
        <DiagramLink compact entry={entry} key={entry.id} />
      ))}
    </div>
  );
}
