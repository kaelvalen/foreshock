// Mirror of src/weightsmith/core/nodes/layers.py.

import { channels, float, lastDim, need, rank, rankAtLeast, type P, type Rules } from "./kit";
import { ShapeError } from "../shapes";

const seHidden = (p: P) => Math.max(1, Math.floor(p.channels / p.reduction));

export const rules: Record<string, Rules> = {
  Linear: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.in, "in", env, "in");
      return { out: { shape: [...x.shape.slice(0, -1), p.out], dtype: x.dtype } };
    },
    weights: (p): Record<string, number> => {
      const weight = p.tie_to ? 0 : p.in * p.out; // a tied weight is counted on its owner
      return p.bias ?? true ? { weight, bias: p.out } : { weight };
    },
    linearTargets: (p) => ({ weight: [p.in, p.out] }),
    outFeatures: (p) => p.out,
  },
  MLP: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.dim, "in", env, "dim");
      return { out: { shape: [...x.shape.slice(0, -1), p.out || p.dim], dtype: x.dtype } };
    },
    weights: (p) => {
      const o = p.out || p.dim;
      return { "fc1.weight": p.dim * p.hidden, "fc1.bias": p.hidden, "fc2.weight": p.hidden * o, "fc2.bias": o };
    },
    linearTargets: (p) => ({ fc1: [p.dim, p.hidden], fc2: [p.hidden, p.out || p.dim] }),
    outFeatures: (p) => p.out || p.dim,
  },
  GatedMLP: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.dim, "in", env, "dim");
      return { out: { shape: [...x.shape.slice(0, -1), p.out || p.dim], dtype: x.dtype } };
    },
    weights: (p) => {
      const o = p.out || p.dim;
      const w: Record<string, number> = { "gate_proj.weight": p.dim * p.hidden, "up_proj.weight": p.dim * p.hidden, "down_proj.weight": p.hidden * o };
      if (p.bias) Object.assign(w, { "gate_proj.bias": p.hidden, "up_proj.bias": p.hidden, "down_proj.bias": o });
      return w;
    },
    linearTargets: (p) => ({ gate_proj: [p.dim, p.hidden], up_proj: [p.dim, p.hidden], down_proj: [p.hidden, p.out || p.dim] }),
    outFeatures: (p) => p.out || p.dim,
  },
  MoE: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.dim, "in", env, "dim");
      if (!(p.top_k >= 1 && p.top_k <= p.num_experts)) throw new ShapeError(`top_k=${p.top_k} must be in 1..num_experts=${p.num_experts}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [d, h, e] = [p.dim, p.hidden, p.num_experts];
      const w: Record<string, number> = { "router.weight": d * e, "experts.gate_up_proj": e * d * 2 * h, "experts.down_proj": e * h * d };
      if (p.shared_hidden) {
        const s = p.shared_hidden;
        Object.assign(w, { "shared_expert.gate_proj.weight": d * s, "shared_expert.up_proj.weight": d * s, "shared_expert.down_proj.weight": s * d });
      }
      return w;
    },
    linearTargets: (p) => ({ router: [p.dim, p.num_experts] }),
    outFeatures: (p) => p.dim,
  },
  SqueezeExcite: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 3, "in", env);
      channels(x, p.channels, env, "channels");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "fc1.weight": p.channels * seHidden(p), "fc1.bias": seHidden(p), "fc2.weight": seHidden(p) * p.channels, "fc2.bias": p.channels }),
  },
  BitLinear: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.in, "in", env, "in");
      return { out: { shape: [...x.shape.slice(0, -1), p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.in * p.out, ...(p.bias ? { bias: p.out } : {}) }),
    outFeatures: (p) => p.out,
  },
  KANLinear: {
    infer: (p, ins, env) => {
      if (p.grid < 2) throw new ShapeError("grid needs at least 2 basis functions", "in");
      const x = need(ins, "in");
      float(x, "in");
      lastDim(x, p.in, "in", env, "in");
      return { out: { shape: [...x.shape.slice(0, -1), p.out], dtype: x.dtype } };
    },
    weights: (p) => ({ base: p.in * p.out, coef: p.in * p.out * p.grid }),
    outFeatures: (p) => p.out,
  },
  ECA: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      if (p.kernel % 2 === 0) throw new ShapeError(`kernel=${p.kernel} must be odd`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ "conv.weight": p.kernel }),
  },
};
