import { readRootJson } from "./files";

export type Rows = number[][];

export interface SdpaCase {
  id: string;
  causal: boolean;
  mask: boolean[][] | null;
  q: Rows;
  k: Rows;
  v: Rows;
  output: Rows;
  weights: Rows;
}

export interface MhaCase {
  id: string;
  numHeads: number;
  numKvHeads?: number;
  causal: boolean;
  x: Rows;
  wQ: Rows;
  wK: Rows;
  wV: Rows;
  wO: Rows;
  output: Rows;
  weights: Rows[];
}

export interface RopeCase {
  id: string;
  base: number;
  positions: number[];
  x: Rows;
  output: Rows;
}

export interface HelixCase {
  m: number;
  pairIndex: number;
  headDim: number;
  base: number;
  x: number;
  y: number;
  z: number;
}

export interface M3Fixture {
  schemaVersion: number;
  generator: string;
  numpyVersion: string;
  seed: number;
  sdpa: SdpaCase[];
  mha: MhaCase[];
  gqa: MhaCase[];
  rope: RopeCase[];
  ropeHelix: HelixCase[];
  estimate: {
    batch: number;
    heads: number;
    seqLen: number;
    bytesPerElement: number;
    bytes: number;
  };
}

export const M3_FIXTURE_PATH = ["tests", "fixtures", "m3-attention.json"];

export function loadM3Fixture(): M3Fixture {
  return readRootJson<M3Fixture>(...M3_FIXTURE_PATH);
}
