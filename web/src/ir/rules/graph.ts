// Mirror of src/weightsmith/core/nodes/graph.py.

import { float, lastDim, need, rank, type Ins, type P, type Rules } from "./kit";
import { ShapeError, SymbolEnv, fmtShape, type TensorType } from "../shapes";

const graphIns = (p: P, ins: Ins, env: SymbolEnv): TensorType => {
  const x = need(ins, "x");
  const a = need(ins, "adj");
  float(x, "x");
  rank(x, 3, "x", env, "B×N×F");
  lastDim(x, p.in, "x", env, "in");
  rank(a, 3, "adj", env, "B×N×N");
  const n = x.shape[1];
  if (!env.unify(a.shape[0], x.shape[0]) || !env.unify(a.shape[1], n) || !env.unify(a.shape[2], n))
    throw new ShapeError(`adj must be B×N×N for x ${fmtShape(env.resolveShape(x.shape))}, got ${fmtShape(env.resolveShape(a.shape))}`, "adj");
  return x;
};

export const rules: Record<string, Rules> = {
  GraphConv: {
    infer: (p, ins, env) => {
      const x = need(ins, "x");
      const a = need(ins, "adj");
      float(x, "x");
      rank(x, 3, "x", env, "B×N×F");
      lastDim(x, p.in, "x", env, "in");
      rank(a, 3, "adj", env, "B×N×N");
      const n = x.shape[1];
      if (!env.unify(a.shape[0], x.shape[0]) || !env.unify(a.shape[1], n) || !env.unify(a.shape[2], n))
        throw new ShapeError(`adj must be B×N×N for x ${fmtShape(env.resolveShape(x.shape))}, got ${fmtShape(env.resolveShape(a.shape))}`, "adj");
      return { out: { shape: [x.shape[0], n, p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ "lin.weight": p.in * p.out, ...(p.bias ? { "lin.bias": p.out } : {}) }),
    linearTargets: (p) => ({ lin: [p.in, p.out] }),
    outFeatures: (p) => p.out,
  },
  GraphPool: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      rank(x, 3, "in", env, "B×N×F");
      return { out: { shape: [x.shape[0], x.shape[2]], dtype: x.dtype } };
    },
  },
  GAT: {
    infer: (p, ins, env) => {
      const x = graphIns(p, ins, env);
      return { out: { shape: [x.shape[0], x.shape[1], p.concat ? p.heads * p.out : p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ "lin.weight": p.in * p.heads * p.out, att_src: p.heads * p.out, att_dst: p.heads * p.out, bias: p.concat ? p.heads * p.out : p.out }),
  },
  GIN: {
    infer: (p, ins, env) => {
      const x = graphIns(p, ins, env);
      return { out: { shape: [x.shape[0], x.shape[1], p.out], dtype: x.dtype } };
    },
    weights: (p) => {
      const h = p.hidden || p.out;
      return { "fc1.weight": p.in * h, "fc1.bias": h, "fc2.weight": h * p.out, "fc2.bias": p.out, eps: 1 };
    },
  },
};
