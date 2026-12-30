// Mirror of src/weightsmith/core/nodes/pooling.py.

import { float, need, rank, seq, type Rules } from "./kit";
import { ShapeError, convOut, dimDiv, dimMul, fmtShape } from "../shapes";

function pool(nd: number): Rules {
  return {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rank(x, nd + 2, "in", env, nd === 1 ? "B×C×L" : "B×C×H×W");
      const k = p.kernel_size;
      const s = p.stride || k;
      const sp = x.shape.slice(2).map((d) => convOut(env.resolve(d), k, s, p.padding));
      return { out: { shape: [x.shape[0], x.shape[1], ...sp], dtype: x.dtype } };
    },
  };
}

function adaptive(nd: number): Rules {
  return {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rank(x, nd + 2, "in", env, nd === 1 ? "B×C×L" : "B×C×H×W");
      return { out: { shape: [x.shape[0], x.shape[1], ...Array(nd).fill(p.output_size)], dtype: x.dtype } };
    },
  };
}

const amax = (nd: number): Rules => ({
  infer: (p, ins, env) => {
    const x = need(ins, "in");
    rank(x, nd + 2, "in", env, nd === 1 ? "B×C×L" : "B×C×H×W");
    return { out: { shape: [x.shape[0], x.shape[1], ...Array(nd).fill(p.output_size)], dtype: x.dtype } };
  },
});

const pool3: Rules = {
  infer: (p, ins, env) => {
    const x = need(ins, "in");
    rank(x, 5, "in", env, "B×C×D×H×W");
    const k = p.kernel_size;
    const s = p.stride || k;
    return { out: { shape: [x.shape[0], x.shape[1], ...x.shape.slice(2).map((d) => convOut(env.resolve(d), k, s, p.padding))], dtype: x.dtype } };
  },
};

export const rules: Record<string, Rules> = {
  MaxPool1d: pool(1),
  MaxPool2d: pool(2),
  AvgPool1d: pool(1),
  AvgPool2d: pool(2),
  AdaptiveAvgPool1d: adaptive(1),
  AdaptiveAvgPool2d: adaptive(2),
  Upsample: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      const s = p.scale_factor;
      return { out: { shape: [x.shape[0], x.shape[1], dimMul([s, env.resolve(x.shape[2])]), dimMul([s, env.resolve(x.shape[3])])], dtype: x.dtype } };
    },
  },
  PixelShuffle: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      const r = p.upscale_factor;
      let c;
      try {
        c = dimDiv(env.resolve(x.shape[1]), r * r);
      } catch {
        throw new ShapeError(`channels ${env.resolve(x.shape[1])} not divisible by upscale_factor²=${r * r}`, "in");
      }
      return { out: { shape: [x.shape[0], c, dimMul([r, env.resolve(x.shape[2])]), dimMul([r, env.resolve(x.shape[3])])], dtype: x.dtype } };
    },
  },
  MaxPool3d: pool3,
  AvgPool3d: pool3,
  AdaptiveMaxPool1d: amax(1),
  AdaptiveMaxPool2d: amax(2),
  Interpolate: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      const s = env.resolveShape(x.shape);
      if (s.length < 3) throw new ShapeError(`expects B×C×spatial…, got ${fmtShape(s)}`, "in");
      const size: number[] = [...p.size];
      if (size.length !== s.length - 2) throw new ShapeError(`size ${size} needs one entry per spatial dim (${s.length - 2})`, "in");
      return { out: { shape: [...s.slice(0, 2), ...size], dtype: x.dtype } };
    },
  },
  AttentionPool: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
      if (ins.mask) env.unifyShapes(ins.mask.shape, x.shape.slice(0, 2), "mask", "mask vs B×T ");
      return { out: { shape: [x.shape[0], x.shape[2]], dtype: x.dtype } };
    },
    weights: (p) => ({ query: p.dim, "kv.weight": 2 * p.dim ** 2, "kv.bias": 2 * p.dim, "proj.weight": p.dim ** 2, "proj.bias": p.dim }),
    outFeatures: (p) => p.dim,
  },
  GeM: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      return { out: { shape: x.shape.slice(0, 2), dtype: x.dtype } };
    },
    weights: () => ({ p: 1 }),
  },
  BlurPool: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      return { out: { shape: [...x.shape.slice(0, 2), ...x.shape.slice(2).map((d) => convOut(env.resolve(d), 3, p.stride, 1))], dtype: x.dtype } };
    },
  },
};
