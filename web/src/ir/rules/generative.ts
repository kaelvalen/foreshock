// Mirror of src/weightsmith/core/nodes/generative.py.

import { float, lastDim, need, rankAtLeast, type Rules } from "./kit";
import { ShapeError } from "../shapes";

export const rules: Record<string, Rules> = {
  Reparameterize: {
    infer: (_p, ins, env) => {
      const mu = need(ins, "mu");
      const lv = need(ins, "logvar");
      env.unifyShapes(mu.shape, lv.shape, "logvar", "logvar vs mu ");
      return { out: { shape: [...mu.shape], dtype: mu.dtype } };
    },
  },
  VectorQuantizer: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.dim, "in", env, "dim");
      return { out: { shape: [...x.shape], dtype: x.dtype }, indices: { shape: x.shape.slice(0, -1), dtype: "i64" }, commit: { shape: [], dtype: "f32" } };
    },
    weights: (p) => ({ "codebook.weight": p.codes * p.dim }),
  },
  DiffusionForward: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 2, "in", env);
      return { noisy: { shape: [...x.shape], dtype: x.dtype }, t: { shape: [x.shape[0]], dtype: "i64" }, noise: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  FlowMatching: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 2, "in", env);
      return { noisy: { shape: [...x.shape], dtype: x.dtype }, t: { shape: [x.shape[0]], dtype: x.dtype }, velocity: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  FSQ: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      const l = p.levels;
      if (!(Array.isArray(l) && l.length && l.every((n) => Number.isInteger(n) && n >= 2)))
        throw new ShapeError("levels must be a list of integers of at least 2, e.g. [8, 5, 5, 5]", "in");
      lastDim(x, l.length, "in", env, "len(levels)");
      return { out: { shape: [...x.shape], dtype: x.dtype }, indices: { shape: x.shape.slice(0, -1), dtype: "i64" } };
    },
  },
};
