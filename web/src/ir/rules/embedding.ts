// Mirror of src/weightsmith/core/nodes/embedding.py.

import { channels, float, lastDim, need, rank, rankAtLeast, type P, type Rules } from "./kit";
import { INT_DTYPES, ShapeError, convOut, dimAdd, dimMul, fmtShape } from "../shapes";

const tsHidden = (p: P) => p.hidden || 4 * p.dim;

export const rules: Record<string, Rules> = {
  Embedding: {
    infer: (p, ins) => {
      const x = need(ins, "in");
      if (!INT_DTYPES.includes(x.dtype)) throw new ShapeError(`expects integer token ids, got ${x.dtype}`, "in");
      return { out: { shape: [...x.shape, p.dim], dtype: "f32" } };
    },
    weights: (p) => ({ weight: p.num * p.dim }),
    outFeatures: (p) => p.dim,
  },
  PositionalEmbedding: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      if (x.shape.length !== 3) throw new ShapeError(`expects B×T×D, got ${fmtShape(env.resolveShape(x.shape))}`, "in");
      lastDim(x, p.dim, "in", env, "dim");
      const t = env.resolve(x.shape[1]);
      if (typeof t === "number" && t + (p.offset ?? 0) > p.max_len) throw new ShapeError(`sequence length ${t} + offset ${p.offset ?? 0} > max_len=${p.max_len}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.max_len * p.dim }),
    outFeatures: (p) => p.dim,
  },
  SinusoidalPositional: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      lastDim(x, p.dim, "in", env, "dim");
      if (p.dim % 2) throw new ShapeError("dim must be even", "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  ClassToken: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      lastDim(x, p.dim, "in", env, "dim");
      return { out: { shape: [x.shape[0], dimAdd(env.resolve(x.shape[1]), 1), x.shape[2]], dtype: x.dtype } };
    },
    weights: (p) => ({ token: p.dim }),
  },
  PatchEmbed: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.in_channels, env);
      const h = convOut(env.resolve(x.shape[2]), p.patch, p.patch, 0);
      const w = convOut(env.resolve(x.shape[3]), p.patch, p.patch, 0);
      return { out: { shape: [x.shape[0], dimMul([h, w]), p.dim], dtype: x.dtype } };
    },
    weights: (p) => ({ "proj.weight": p.dim * p.in_channels * p.patch ** 2, "proj.bias": p.dim }),
    linearTargets: (p) => ({ proj: [p.in_channels * p.patch ** 2, p.dim] }),
    outFeatures: (p) => p.dim,
  },
  RelativePositionBias: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rankAtLeast(x, 2, "in", env);
      const t = env.resolve(x.shape[1]);
      return { out: { shape: [p.heads, t, t], dtype: "f32" } };
    },
    weights: (p) => ({ "table.weight": p.buckets * p.heads }),
  },
  TimestepEmbedding: {
    infer: (p, ins, env) => {
      const t = need(ins, "in");
      if (t.shape.length !== 1) throw new ShapeError(`expects one timestep per sample (B), got ${fmtShape(env.resolveShape(t.shape))}`, "in");
      if (p.dim % 2) throw new ShapeError("dim must be even", "in");
      return { out: { shape: [t.shape[0], p.dim], dtype: "f32" } };
    },
    weights: (p) => ({ "fc1.weight": p.dim * tsHidden(p), "fc1.bias": tsHidden(p), "fc2.weight": tsHidden(p) * p.dim, "fc2.bias": p.dim }),
  },
  FourierFeatures: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.in, "in", env, "in");
      if (p.out % 2) throw new ShapeError(`out=${p.out} must be even (half sine, half cosine)`, "in");
      return { out: { shape: [...x.shape.slice(0, -1), p.out], dtype: x.dtype } };
    },
  },
};
