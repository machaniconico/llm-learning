type Pair = [number, number];
const bytes = (text: string) => Array.from(new TextEncoder().encode(text));

function replace(
  seq: number[],
  [a, b]: Pair,
  id: number,
  positions?: number[],
) {
  const result: number[] = [];
  for (let i = 0; i < seq.length; i++) {
    if (seq[i] === a && seq[i + 1] === b) {
      positions?.push(i);
      result.push(id);
      i++;
    } else result.push(seq[i]!);
  }
  return result;
}

function selectPair(seq: number[]) {
  const freq = new Map<string, number>();
  let best = 0,
    pair: Pair = [0, 0];
  for (let i = 1; i < seq.length; i++) {
    const a = seq[i - 1]!,
      b = seq[i]!,
      key = a + "," + b;
    const n = (freq.get(key) ?? 0) + 1;
    freq.set(key, n);
    if (
      n > best ||
      (n === best && (a < pair[0] || (a === pair[0] && b < pair[1])))
    ) {
      best = n;
      pair = [a, b];
    }
  }

  return { pair, freq };
}

// Zero-based step. Positions refer to the input sequence before replacement.
export function traceBpeStep(text: string, step = 0) {
  const { merges, seq: before } = train(text, step);
  if (before.length < 2) return null;
  const { pair, freq } = selectPair(before);
  const positions: number[] = [];
  const vocabBefore = 256 + merges.length;
  const after = replace(before, pair, vocabBefore, positions);
  return {
    before,
    after,
    pair,
    frequencies: freq,
    positions,
    vocabBefore,
    vocabAfter: vocabBefore + 1,
  };
}

export function trainBpe(text: string, count: number): Pair[] {
  return train(text, count).merges;
}
function train(text: string, count: number) {
  if (!Number.isInteger(count) || count < 0)
    throw new RangeError("結合数は0以上の整数です");
  let seq = bytes(text);
  const merges: Pair[] = [];
  while (merges.length < count && seq.length > 1) {
    const { pair } = selectPair(seq);
    seq = replace(seq, pair, 256 + merges.length);
    merges.push(pair);
  }
  return { seq, merges };
}
export function encode(text: string, merges: Pair[]) {
  return merges.reduce(
    (seq, pair, i) => replace(seq, pair, 256 + i),
    bytes(text),
  );
}
export function decode(ids: number[], merges: Pair[]) {
  const out: number[] = [];
  const stack = ids.slice().reverse();
  while (stack.length) {
    const id = stack.pop()!;
    if (!Number.isInteger(id) || id < 0 || id >= 256 + merges.length)
      throw new RangeError("語彙にない番号です");
    if (id < 256) out.push(id);
    else {
      const [a, b] = merges[id - 256]!;
      if (a >= id || b >= id) throw new RangeError("結合の順序が不正です");
      stack.push(b, a);
    }
  }
  return new TextDecoder("utf-8", { ignoreBOM: true }).decode(
    Uint8Array.from(out),
  );
}
