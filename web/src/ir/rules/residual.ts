// Mirror of src/weightsmith/core/nodes/residual.py.

import { float, last, lastDim, need, rankAtLeast, type P, type Rules } from "./kit";
import { ShapeError, SymbolEnv, fmtShape, type TensorType } from "../shapes";

const stream = (s: TensorType, p: P, env: SymbolEnv, port: string) => {
  float(s, port);
  rankAtLeast(s, 3, port, env);
  lastDim(s, p.dim, port, env, "dim");
  if (!env.unify(s.shape[s.shape.length - 2], p.streams))
    throw new ShapeError(`expects …×streams×dim with streams=${p.streams}, got ${fmtShape(env.resolveShape(s.shape))}`, port);
};

export const rules: Record<string, Rules> = {
  Subgraph: {},
  LayerScale: { infer: last, weights: (p) => ({ gamma: p.dim }) },
  HyperExpand: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rankAtLeast(x, 2, "in", env);
      return { out: { shape: [...x.shape.slice(0, -1), p.streams, x.shape[x.shape.length - 1]], dtype: x.dtype } };
    },
  },
  HyperRead: {
    infer: (p, ins, env) => {
      const s = need(ins, "in");
      stream(s, p, env, "in");
      return { out: { shape: [...s.shape.slice(0, -2), s.shape[s.shape.length - 1]], dtype: s.dtype } };
    },
    weights: (p) => ({ "proj.weight": p.streams * p.dim * p.streams, bias: p.streams, alpha: 1 }),
  },
  HyperWrite: {
    infer: (p, ins, env) => {
      const s = need(ins, "stream");
      const b = need(ins, "branch");
      stream(s, p, env, "stream");
      env.unifyShapes(b.shape, [...s.shape.slice(0, -2), s.shape[s.shape.length - 1]], "branch", "branch vs stream without its streams dim ");
      return { out: { shape: [...s.shape], dtype: s.dtype } };
    },
    weights: (p) => ({
      "res_proj.weight": p.streams * p.dim * p.streams ** 2, res_bias: p.streams ** 2, "post_proj.weight": p.streams * p.dim * p.streams,
      post_bias: p.streams, alpha_res: 1, alpha_post: 1,
    }),
  },
};
