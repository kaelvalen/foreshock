// Mirror of src/weightsmith/core/nodes/activation.py.

import { channels, float, halve, last, need, rankAtLeast, sameFloat, type Rules } from "./kit";
import { ShapeError } from "../shapes";

export const rules: Record<string, Rules> = {
  ReLU: { infer: sameFloat },
  SiLU: { infer: sameFloat },
  Tanh: { infer: sameFloat },
  Sigmoid: { infer: sameFloat },
  Softmax: { infer: sameFloat },
  GELU: { infer: sameFloat },
  LeakyReLU: { infer: sameFloat },
  ELU: { infer: sameFloat },
  SELU: { infer: sameFloat },
  Mish: { infer: sameFloat },
  Softplus: { infer: sameFloat },
  Hardswish: { infer: sameFloat },
  LogSoftmax: { infer: sameFloat },
  GLU: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      return { out: { shape: halve(x, p.dim, env), dtype: x.dtype } };
    },
  },
  ReLU6: { infer: sameFloat },
  HardTanh: { infer: sameFloat },
  Hardsigmoid: { infer: sameFloat },
  Softsign: { infer: sameFloat },
  Swish: { infer: last, weights: (p) => ({ beta: p.dim }) },
  PReLU: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      if (p.channels !== 1) {
        rankAtLeast(x, 2, "in", env);
        channels(x, p.channels, env, "channels");
      }
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({ weight: p.channels }),
  },
  GumbelSoftmax: { infer: sameFloat },
  KeepTopK: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rankAtLeast(x, 1, "in", env);
      const last = env.resolve(x.shape[x.shape.length - 1]);
      if (p.k < 1 || (typeof last === "number" && p.k > last)) throw new ShapeError(`k=${p.k} must be in 1..${last}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  SquaredReLU: { infer: sameFloat },
};
