// Mirror of src/weightsmith/core/nodes/memory.py.

import { float, lastDim, need, rankAtLeast, seq, type P, type Rules } from "./kit";
import { INT_DTYPES, ShapeError } from "../shapes";

const orders = (p: P): number[] => {
  const o = p.orders;
  if (!(Array.isArray(o) && o.length && o.every((n) => Number.isInteger(n) && n >= 1)))
    throw new ShapeError("orders must be a list of n-gram lengths, e.g. [2, 3]", "ids");
  return o;
};

export const rules: Record<string, Rules> = {
  NGramMemory: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const ids = need(ins, "ids");
      seq(x, p.dim, env);
      if (!INT_DTYPES.includes(ids.dtype)) throw new ShapeError(`ids must be token ids (i64), got ${ids.dtype}`, "ids");
      env.unifyShapes(ids.shape, x.shape.slice(0, 2), "ids", "ids vs in[:2] ");
      orders(p);
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const n = orders(p).length * p.heads;
      return { "tables.weight": n * p.table * p.mem_dim, "k_proj.weight": n * p.mem_dim * p.dim, "v_proj.weight": n * p.mem_dim * p.dim };
    },
    outFeatures: (p) => p.dim,
  },
  ProductKeyMemory: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 2, "in", env);
      lastDim(x, p.dim, "in", env, "dim");
      if (p.key_dim % 2) throw new ShapeError("key_dim must be even (it splits into two sub-keys)", "in");
      if (!(p.topk >= 1 && p.topk <= p.keys)) throw new ShapeError(`topk=${p.topk} must be in 1..keys=${p.keys}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "query.weight": p.dim * p.heads * p.key_dim, keys: p.heads * p.keys * p.key_dim, "values.weight": p.keys ** 2 * p.dim }),
    linearTargets: (p) => ({ query: [p.dim, p.heads * p.key_dim] }),
    outFeatures: (p) => p.dim,
  },
};
