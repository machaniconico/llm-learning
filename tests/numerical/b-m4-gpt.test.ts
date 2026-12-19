import * as fc from "fast-check";
import { describe, expect, it } from "vitest";
import {
  GPT2_SMALL,
  countParams,
  gptShapeTrace,
  type GptConfig,
} from "../../src/numerics/gpt";
import { referenceForward } from "../helpers/b-num-gpt-ref";
import {
  at,
  flatten,
  loadFixture,
  m4Schema,
  maxAbsDiff,
} from "../helpers/b-num-fixtures";

const fixture = loadFixture("m4-transformer-gpt", m4Schema);
const FC = { seed: 20261220, numRuns: 200 } as const;

function expectedBlock(c: GptConfig): number {
  const d = c.dModel;
  const f = c.dFF ?? 4 * d;
  const biases = c.bias ? 3 * d + d + f + d : 0;
  return 4 * d + d * 3 * d + d * d + d * f + f * d + biases;
}

describe("AC-M4-01 parameter accounting", () => {
  it("GPT-2 small is 124,439,808 with the exact breakdown", () => {
    const b = countParams(GPT2_SMALL);
    expect(b.total).toBe(124_439_808);
    expect(b.wte).toBe(38_597_376);
    expect(b.wpe).toBe(786_432);
    expect(b.blockEach).toBe(7_087_872);
    expect(b.blocks).toBe(7_087_872 * 12);
    expect(b.lnF).toBe(1_536);
    expect(b.lmHead).toBe(0);
  });

  it("GPT2_SMALL has the published configuration", () => {
    expect(GPT2_SMALL).toMatchObject({
      vocabSize: 50257,
      contextLength: 1024,
      dModel: 768,
      numLayers: 12,
      numHeads: 12,
      tieWeights: true,
      bias: true,
    });
    expect(GPT2_SMALL.dFF ?? 4 * GPT2_SMALL.dModel).toBe(3072);
  });

  it("untied weights add vocabSize x dModel as the output head", () => {
    const tied = countParams(GPT2_SMALL);
    const untied = countParams({ ...GPT2_SMALL, tieWeights: false });
    expect(untied.lmHead).toBe(50257 * 768);
    expect(untied.total - tied.total).toBe(50257 * 768);
  });

  it("dropping biases removes exactly the bias vectors of every block", () => {
    const on = countParams(GPT2_SMALL);
    const off = countParams({ ...GPT2_SMALL, bias: false });
    expect(on.blockEach - off.blockEach).toBe(3 * 768 + 768 + 3072 + 768);
  });

  it("matches every fixture case from the generator", () => {
    for (const c of fixture.paramCases) {
      const got = countParams(c.config);
      expect(got.total, JSON.stringify(c.config)).toBe(c.expected.total);
      expect(got.wte).toBe(c.expected.wte);
      expect(got.wpe).toBe(c.expected.wpe);
      expect(got.blockEach).toBe(c.expected.blockEach);
      expect(got.blocks).toBe(c.expected.blocks);
      expect(got.lnF).toBe(c.expected.lnF);
      expect(got.lmHead).toBe(c.expected.lmHead);
    }
    expect(fixture.paramCases.some((c) => c.config.tieWeights)).toBe(true);
    expect(fixture.paramCases.some((c) => !c.config.tieWeights)).toBe(true);
    expect(fixture.paramCases.some((c) => c.config.bias)).toBe(true);
    expect(fixture.paramCases.some((c) => !c.config.bias)).toBe(true);
  });

  it("agrees with an independent per-tensor formula for arbitrary configs", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 2, max: 3000 }),
        fc.integer({ min: 1, max: 600 }),
        fc.integer({ min: 1, max: 8 }),
        fc.integer({ min: 1, max: 16 }),
        fc.integer({ min: 1, max: 24 }),
        fc.boolean(),
        fc.boolean(),
        fc.option(fc.integer({ min: 1, max: 200 }), { nil: undefined }),
        (vocabSize, contextLength, heads, perHead, layers, tie, bias, dFF) => {
          const config: GptConfig = {
            vocabSize,
            contextLength,
            dModel: heads * perHead,
            numLayers: layers,
            numHeads: heads,
            ...(dFF === undefined ? {} : { dFF }),
            tieWeights: tie,
            bias,
          };
          const d = config.dModel;
          const got = countParams(config);
          const block = expectedBlock(config);
          expect(got.wte).toBe(vocabSize * d);
          expect(got.wpe).toBe(contextLength * d);
          expect(got.blockEach).toBe(block);
          expect(got.blocks).toBe(block * layers);
          expect(got.lnF).toBe(2 * d);
          expect(got.lmHead).toBe(tie ? 0 : vocabSize * d);
          expect(got.total).toBe(
            got.wte + got.wpe + got.blocks + got.lnF + got.lmHead,
          );
        },
      ),
      FC,
    );
  });

  it("rejects invalid configurations with RangeError", () => {
    const bad: Partial<GptConfig>[] = [
      { vocabSize: 0 },
      { dModel: -768 },
      { numLayers: 1.5 },
      { numHeads: 5 },
      { contextLength: Number.NaN },
      { dFF: 0 },
    ];
    for (const patch of bad) {
      expect(() => countParams({ ...GPT2_SMALL, ...patch }), JSON.stringify(patch)).toThrow(
        RangeError,
      );
    }
  });
});

interface TraceInput {
  batch: number;
  seqLen: number;
  dModel: number;
  numHeads: number;
  numLayers: number;
  vocabSize: number;
  contextLength: number;
  dFF?: number;
}

function expectedTrace(c: TraceInput): { name: string; shape: number[] }[] {
  const { batch: B, seqLen: T, dModel: d, numHeads: h, vocabSize: V } = c;
  const dh = d / h;
  const f = c.dFF ?? 4 * d;
  const rows: { name: string; shape: number[] }[] = [
    { name: "tokens", shape: [B, T] },
    { name: "tok_emb", shape: [B, T, d] },
    { name: "pos_emb", shape: [T, d] },
    { name: "x0", shape: [B, T, d] },
  ];
  for (let l = 0; l < c.numLayers; l += 1) {
    const p = `block${l}`;
    rows.push(
      { name: `${p}.ln1`, shape: [B, T, d] },
      { name: `${p}.q`, shape: [B, h, T, dh] },
      { name: `${p}.k`, shape: [B, h, T, dh] },
      { name: `${p}.v`, shape: [B, h, T, dh] },
      { name: `${p}.scores`, shape: [B, h, T, T] },
      { name: `${p}.context`, shape: [B, h, T, dh] },
      { name: `${p}.attn_out`, shape: [B, T, d] },
      { name: `${p}.resid1`, shape: [B, T, d] },
      { name: `${p}.ln2`, shape: [B, T, d] },
      { name: `${p}.mlp_hidden`, shape: [B, T, f] },
      { name: `${p}.mlp_out`, shape: [B, T, d] },
      { name: `${p}.resid2`, shape: [B, T, d] },
    );
  }
  rows.push(
    { name: "ln_f", shape: [B, T, d] },
    { name: "logits", shape: [B, T, V] },
  );
  return rows;
}

describe("AC-M4-03 shape trace", () => {
  it("matches the independent formula for arbitrary valid (B,T,d,h,L)", () => {
    fc.assert(
      fc.property(
        fc.integer({ min: 1, max: 4 }),
        fc.integer({ min: 1, max: 40 }),
        fc.integer({ min: 0, max: 60 }),
        fc.integer({ min: 1, max: 8 }),
        fc.integer({ min: 1, max: 16 }),
        fc.integer({ min: 1, max: 6 }),
        fc.integer({ min: 2, max: 1200 }),
        fc.option(fc.integer({ min: 1, max: 50 }), { nil: undefined }),
        (batch, seqLen, extra, heads, perHead, layers, vocabSize, dFF) => {
          const input: TraceInput = {
            batch,
            seqLen,
            dModel: heads * perHead,
            numHeads: heads,
            numLayers: layers,
            vocabSize,
            contextLength: seqLen + extra,
            ...(dFF === undefined ? {} : { dFF }),
          };
          expect(gptShapeTrace(input)).toEqual(expectedTrace(input));
        },
      ),
      FC,
    );
  });

  it("has 4 + 12 L + 2 rows and ends with the logits", () => {
    const rows = gptShapeTrace({
      batch: 2,
      seqLen: 5,
      dModel: 8,
      numHeads: 2,
      numLayers: 3,
      vocabSize: 11,
      contextLength: 16,
    });
    expect(rows.length).toBe(4 + 12 * 3 + 2);
    expect(at(rows, rows.length - 1)).toEqual({
      name: "logits",
      shape: [2, 5, 11],
    });
    expect(at(rows, 0)).toEqual({ name: "tokens", shape: [2, 5] });
  });

  it("GPT-2 small attention scores are [B,12,T,T]", () => {
    const rows = gptShapeTrace({
      batch: 1,
      seqLen: 1024,
      dModel: 768,
      numHeads: 12,
      numLayers: 12,
      vocabSize: 50257,
      contextLength: 1024,
    });
    const scores = rows.find((r) => r.name === "block11.scores");
    expect(scores?.shape).toEqual([1, 12, 1024, 1024]);
    expect(rows.find((r) => r.name === "block0.mlp_hidden")?.shape).toEqual([
      1, 1024, 3072,
    ]);
  });

  it("throws RangeError for every invalid input", () => {
    const ok: TraceInput = {
      batch: 1,
      seqLen: 4,
      dModel: 8,
      numHeads: 2,
      numLayers: 1,
      vocabSize: 10,
      contextLength: 8,
    };
    const patches: Partial<TraceInput>[] = [
      { batch: 0 },
      { seqLen: -1 },
      { seqLen: 9 },
      { dModel: 9 },
      { numHeads: 3 },
      { numLayers: 0 },
      { vocabSize: 1.5 },
      { contextLength: 0 },
      { dFF: 0 },
    ];
    for (const patch of patches) {
      expect(() => gptShapeTrace({ ...ok, ...patch }), JSON.stringify(patch)).toThrow(
        RangeError,
      );
    }
  });
});

describe("AC-M4-02 fixture self consistency against an independent forward", () => {
  const tiny = fixture.tinyGpt;
  const c = tiny.config;

  it("parameter tensors have the shapes the config implies", () => {
    const d = c.dModel;
    const f = c.dFF ?? 4 * d;
    expect(tiny.params.wte.length).toBe(c.vocabSize);
    expect(at(tiny.params.wte, 0).length).toBe(d);
    expect(tiny.params.wpe.length).toBe(c.contextLength);
    expect(tiny.params.blocks.length).toBe(c.numLayers);
    const b = at(tiny.params.blocks, 0);
    expect(b.w_qkv.length).toBe(d);
    expect(at(b.w_qkv, 0).length).toBe(3 * d);
    expect(at(b.w_fc, 0).length).toBe(f);
    expect(b.w_proj2.length).toBe(f);
    expect(tiny.params.lnf_g.length).toBe(d);
  });

  it("float32 logits equal a float64 re-computation within 1e-4", () => {
    const logits = tiny.logits;
    expect(logits.length).toBe(tiny.tokens.length);
    tiny.tokens.forEach((row, b) => {
      const want = referenceForward(c.numHeads, tiny.params, row);
      const got = at(logits, b);
      expect(got.length).toBe(row.length);
      expect(
        maxAbsDiff(flatten(got), flatten(want)),
        `row ${b}`,
      ).toBeLessThanOrEqual(1e-4);
      expect(at(got, 0).length).toBe(c.vocabSize);
    });
  });

  it("the initial loss fixture is ln V within 0.1 as the mean of 20 batches", () => {
    const { config, losses, mean } = fixture.initLoss;
    expect(losses.length).toBe(20);
    expect(Math.abs(mean - losses.reduce((s, v) => s + v, 0) / 20)).toBeLessThan(
      1e-12,
    );
    expect(Math.abs(mean - Math.log(config.vocabSize))).toBeLessThan(0.1);
  });
});
