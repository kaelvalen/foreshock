// Mirror of src/weightsmith/core/nodes/norm.py.

import { channels, float, last, lastDim, need, norm, rank, rankAtLeast, sameFloat, type Rules } from "./kit";
import { ShapeError, fmtShape } from "../shapes";

function bn(nd: number): Rules {
  return {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      const ok = nd === 1 ? [2, 3].includes(x.shape.length) : x.shape.length === 4;
      if (!ok) throw new ShapeError(`expects ${nd === 1 ? "B×C or B×C×L" : "B×C×H×W"}, got ${fmtShape(env.resolveShape(x.shape))}`, "in");
      channels(x, p.features, env, "features");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.features, bias: p.features }),
  };
}

export const rules: Record<string, Rules> = {
  LayerNorm: { infer: norm, weights: (p) => ({ weight: p.dim, bias: p.dim }), outFeatures: (p) => p.dim },
  RMSNorm: { infer: norm, weights: (p) => ({ weight: p.dim }), outFeatures: (p) => p.dim },
  BatchNorm1d: bn(1),
  BatchNorm2d: bn(2),
  GroupNorm: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 2, "in", env);
      channels(x, p.channels, env, "channels");
      if (p.channels % p.groups) throw new ShapeError(`groups=${p.groups} must divide channels=${p.channels}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.channels, bias: p.channels }),
  },
  InstanceNorm2d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.features, env, "features");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p): Record<string, number> => (p.affine ? { weight: p.features, bias: p.features } : {}),
  },
  L2Normalize: { infer: sameFloat },
  BatchNorm3d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 5, "in", env, "B×C×D×H×W");
      channels(x, p.features, env, "features");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.features, bias: p.features }),
  },
  DyT: { infer: last, weights: (p) => ({ alpha: 1, weight: p.dim, bias: p.dim }) },
  AdaLN: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const c = need(ins, "cond");
      float(x, "in");
      float(c, "cond");
      rankAtLeast(x, 2, "in", env);
      rank(c, 2, "cond", env, "B×C");
      lastDim(x, p.dim, "in", env, "dim");
      lastDim(c, p.cond_dim, "cond", env, "cond_dim");
      if (!env.unify(x.shape[0], c.shape[0])) throw new ShapeError("batch of cond differs from input", "cond");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "proj.weight": 2 * p.dim * p.cond_dim, "proj.bias": 2 * p.dim }),
  },
  LayerNorm2d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.channels, env, "channels");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.channels, bias: p.channels }),
  },
  FiLM: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const c = need(ins, "cond");
      float(x, "in");
      float(c, "cond");
      rank(c, 2, "cond", env, "B×C");
      lastDim(c, p.cond_dim, "cond", env, "cond_dim");
      if (p.axis === "last") {
        rankAtLeast(x, 2, "in", env);
        lastDim(x, p.dim, "in", env, "dim");
      } else {
        rankAtLeast(x, 3, "in", env);
        channels(x, p.dim, env, "dim");
      }
      if (!env.unify(x.shape[0], c.shape[0])) throw new ShapeError("batch of cond differs from input", "cond");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "proj.weight": p.cond_dim * 2 * p.dim, "proj.bias": 2 * p.dim }),
  },
  GRN: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.channels, env, "channels");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ gamma: p.channels, beta: p.channels }),
  },
};
