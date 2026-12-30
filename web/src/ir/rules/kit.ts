// Checks and shape rules that several node families share. Mirror of
// src/weightsmith/core/nodes/_checks.py.

import { dimDiv, FLOAT_DTYPES, ShapeError, SymbolEnv, TensorType, fmtShape } from "../shapes";

export type P = Record<string, any>;
export type Ins = Record<string, TensorType | null>;
export type Outs = Record<string, TensorType>;

export interface Rules {
  infer?: (p: P, ins: Ins, env: SymbolEnv) => Outs;
  weights?: (p: P) => Record<string, number>;
  linearTargets?: (p: P) => Record<string, [number, number]>;
  outFeatures?: (p: P) => number | null;
}

export const mod = (a: number, n: number) => ((a % n) + n) % n;

export function need(ins: Ins, port: string): TensorType {
  const t = ins[port];
  if (!t) throw new ShapeError("input not connected", port);
  return t;
}
export function float(t: TensorType, port: string) {
  if (!FLOAT_DTYPES.includes(t.dtype)) throw new ShapeError(`expects a float tensor, got ${t.dtype}`, port);
}
export function rankAtLeast(t: TensorType, n: number, port: string, env: SymbolEnv) {
  if (t.shape.length < n) throw new ShapeError(`expects rank ≥ ${n}, got ${fmtShape(env.resolveShape(t.shape))}`, port);
}
export function lastDim(t: TensorType, size: any, port: string, env: SymbolEnv, pname: string) {
  rankAtLeast(t, 1, port, env);
  if (!env.unify(t.shape[t.shape.length - 1], size))
    throw new ShapeError(
      `last dim ${env.resolve(t.shape[t.shape.length - 1])} ≠ ${pname}=${size} (input ${fmtShape(env.resolveShape(t.shape))})`,
      port,
    );
}
export const same = (_p: P, ins: Ins): Outs => {
  const x = need(ins, "in");
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};
export const sameFloat = (_p: P, ins: Ins): Outs => {
  const x = need(ins, "in");
  float(x, "in");
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};
export const norm = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  float(x, "in");
  lastDim(x, p.dim, "in", env, "dim");
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};
export function broadcast(a: TensorType, b: TensorType, env: SymbolEnv): TensorType {
  let sa = env.resolveShape(a.shape);
  let sb = env.resolveShape(b.shape);
  const n = Math.max(sa.length, sb.length);
  sa = [...Array(n - sa.length).fill(1), ...sa];
  sb = [...Array(n - sb.length).fill(1), ...sb];
  const out = sa.map((x, i) => {
    const y = sb[i];
    if (x === 1) return y;
    if (y === 1) return x;
    if (env.unify(x, y)) return env.resolve(x);
    throw new ShapeError(`cannot broadcast ${fmtShape(sa)} with ${fmtShape(sb)}`, "b");
  });
  if (a.dtype !== b.dtype) throw new ShapeError(`dtype mismatch ${a.dtype} vs ${b.dtype}`, "b");
  return { shape: out, dtype: a.dtype };
}
export const binary = (_p: P, ins: Ins, env: SymbolEnv): Outs => ({ out: broadcast(need(ins, "a"), need(ins, "b"), env) });

export function rank(x: TensorType, n: number, port: string, env: SymbolEnv, what: string) {
  if (x.shape.length !== n) throw new ShapeError(`expects ${what}, got ${fmtShape(env.resolveShape(x.shape))}`, port);
}

export function channels(x: TensorType, c: any, env: SymbolEnv, pname = "in_channels") {
  if (!env.unify(x.shape[1], c)) throw new ShapeError(`channels ${env.resolve(x.shape[1])} ≠ ${pname}=${c}`, "in");
}

export const bias = (p: P, key = "bias") => p[key] ?? true;

export function halve(x: TensorType, dim: number, env: SymbolEnv): TensorType["shape"] {
  const s = env.resolveShape(x.shape);
  const d = mod(dim, s.length);
  try {
    s[d] = dimDiv(s[d], 2);
  } catch {
    throw new ShapeError(`dim ${d} has odd size ${s[d]}`, "in");
  }
  return s;
}

export const last = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  float(x, "in");
  lastDim(x, p.dim, "in", env, "dim");
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};

export const seq = (x: TensorType, dim: number, env: SymbolEnv, port = "in") => {
  float(x, port);
  rank(x, 3, port, env, "B×T×D");
  lastDim(x, dim, port, env, "dim");
};
