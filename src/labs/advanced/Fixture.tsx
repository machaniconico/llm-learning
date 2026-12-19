import { useState, type ReactNode } from "react";
import type { ZodType } from "zod";
import { useFixture } from "../../components/CourseKit";

interface Source<T> {
  slug: string;
  schema: ZodType<T>;
  children: (data: T) => ReactNode;
}
function Load<T>({
  slug,
  schema,
  children,
  retry,
}: Source<T> & { retry: () => void }) {
  const { data, error } = useFixture<unknown>(slug);
  if (error) return error;
  const parsed = schema.safeParse(data);
  return parsed.success ? (
    <>{children(parsed.data)}</>
  ) : (
    <div role="alert">
      <p data-testid="lab-fixture-error">
        実験データの形式に誤りがあります。もう一度読み込んでください。
      </p>
      <button data-testid="lab-fixture-retry" onClick={retry}>
        再読み込み
      </button>
    </div>
  );
}
export function Fixture<T>(props: Source<T>) {
  const [attempt, retry] = useState(0);
  return <Load key={attempt} {...props} retry={() => retry((a) => a + 1)} />;
}
