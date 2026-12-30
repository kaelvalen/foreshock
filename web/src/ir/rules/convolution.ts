// Mirror of src/weightsmith/core/nodes/convolution.py.

import { bias, channels, float, need, rank, type Rules } from "./kit";
import { ShapeError, convOut, convTransposeOut } from "../shapes";

function conv(nd: number): Rules {
  const layout = ["", "B×C×L", "B×C×H×W", "B×C×D×H×W"][nd];
  return {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, nd + 2, "in", env, layout);
      channels(x, p.in_channels, env);
      const g = p.groups;
      if (p.in_channels % g || p.out_channels % g) throw new ShapeError(`groups=${g} must divide in_channels and out_channels`, "in");
      const sp = x.shape.slice(2).map((d) => convOut(env.resolve(d), p.kernel_size, p.stride, p.padding, p.dilation));
      return { out: { shape: [x.shape[0], p.out_channels, ...sp], dtype: x.dtype } };
    },
    weights: (p) => {
      const w: Record<string, number> = { weight: p.out_channels * (p.in_channels / p.groups) * p.kernel_size ** nd };
      if (bias(p)) w.bias = p.out_channels;
      return w;
    },
  };
}

const convT = (nd: number): Rules => ({
  infer: (p, ins, env) => {
    const x = need(ins, "in");
    float(x, "in");
    rank(x, nd + 2, "in", env, nd === 1 ? "B×C×L" : "B×C×D×H×W");
    channels(x, p.in_channels, env);
    const sp = x.shape.slice(2).map((d) => convTransposeOut(env.resolve(d), p.kernel_size, p.stride, p.padding, p.output_padding));
    return { out: { shape: [x.shape[0], p.out_channels, ...sp], dtype: x.dtype } };
  },
  weights: (p) => ({ weight: p.in_channels * p.out_channels * p.kernel_size ** nd, ...((p.bias ?? true) ? { bias: p.out_channels } : {}) }),
});

export const rules: Record<string, Rules> = {
  Conv1d: conv(1),
  Conv2d: conv(2),
  Conv3d: conv(3),
  ConvTranspose2d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.in_channels, env);
      const sp = x.shape.slice(2).map((d) => convTransposeOut(env.resolve(d), p.kernel_size, p.stride, p.padding, p.output_padding));
      return { out: { shape: [x.shape[0], p.out_channels, ...sp], dtype: x.dtype } };
    },
    weights: (p): Record<string, number> => ({ weight: p.in_channels * p.out_channels * p.kernel_size ** 2, ...(bias(p) ? { bias: p.out_channels } : {}) }),
  },
  ConvTranspose1d: convT(1),
  ConvTranspose3d: convT(3),
  SpectralConv2d: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×C×H×W");
      channels(x, p.in_channels, env);
      const [h, w] = [env.resolve(x.shape[2]), env.resolve(x.shape[3])];
      const m = p.modes;
      if ((typeof h === "number" && 2 * m > h) || (typeof w === "number" && m > Math.floor(w / 2) + 1))
        throw new ShapeError(`modes=${m} is too many for a ${h}×${w} map (at most H/2 and W/2 + 1)`, "in");
      return { out: { shape: [x.shape[0], p.out_channels, ...x.shape.slice(2)], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: 4 * p.in_channels * p.out_channels * p.modes ** 2 }),
  },
};
