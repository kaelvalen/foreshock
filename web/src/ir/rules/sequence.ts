// Mirror of src/weightsmith/core/nodes/sequence.py.

import { bias, float, lastDim, need, rank, seq, type Ins, type Outs, type P, type Rules } from "./kit";
import { ShapeError, SymbolEnv } from "../shapes";

const mambaDims = (p: P): [number, number, number] => [p.expand * p.dim, p.dt_rank || Math.ceil(p.dim / 16), p.d_state];

function rnn(gates: number): Rules {
  return {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×F");
      lastDim(x, p.input, "in", env, "input");
      const h = p.hidden * (p.bidirectional ? 2 : 1);
      return { out: { shape: [x.shape[0], x.shape[1], h], dtype: x.dtype }, last: { shape: [x.shape[0], h], dtype: x.dtype } };
    },
    weights: (p) => {
      const h = p.hidden;
      const dirs = p.bidirectional ? 2 : 1;
      const w: Record<string, number> = {};
      for (let layer = 0; layer < p.layers; layer++) {
        const fin = layer === 0 ? p.input : h * dirs;
        for (let d = 0; d < dirs; d++) {
          const sfx = `l${layer}${d ? "_reverse" : ""}`;
          w[`rnn.weight_ih_${sfx}`] = gates * h * fin;
          w[`rnn.weight_hh_${sfx}`] = gates * h * h;
          if (bias(p)) {
            w[`rnn.bias_ih_${sfx}`] = gates * h;
            w[`rnn.bias_hh_${sfx}`] = gates * h;
          }
        }
      }
      return w;
    },
    outFeatures: (p) => p.hidden * (p.bidirectional ? 2 : 1),
  };
}

const evenHeadDim = (p: P): number => {
  if (p.head_dim) return p.head_dim;
  if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
  return p.dim / p.heads;
};

const sameSeq = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  seq(x, p.dim, env);
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};

export const rules: Record<string, Rules> = {
  LSTM: rnn(4),
  GRU: rnn(3),
  RNN: rnn(1),
  Mamba: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      lastDim(x, p.dim, "in", env, "dim");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [e, r, n] = mambaDims(p);
      const d = p.dim;
      return {
        "in_proj.weight": d * 2 * e,
        "conv1d.weight": e * p.d_conv,
        "conv1d.bias": e,
        "x_proj.weight": e * (r + 2 * n),
        "dt_proj.weight": r * e,
        "dt_proj.bias": e,
        A_log: e * n,
        D: e,
        "out_proj.weight": e * d,
      };
    },
    linearTargets: (p) => ({ in_proj: [p.dim, 2 * mambaDims(p)[0]], out_proj: [mambaDims(p)[0], p.dim] }),
    outFeatures: (p) => p.dim,
  },
  ShortConv: { infer: sameSeq, weights: (p) => ({ weight: p.dim * p.kernel, ...(p.bias ? { bias: p.dim } : {}) }) },
  GatedDeltaNet: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      evenHeadDim(p);
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [d, h, hd] = [p.dim, p.heads, evenHeadDim(p)];
      const a = (p.decay ?? "head") === "head" ? h : h * hd;
      return {
        "q_proj.weight": d * h * hd, "k_proj.weight": d * h * hd, "v_proj.weight": d * h * hd, "a_proj.weight": d * a, "b_proj.weight": d * h,
        "g_proj.weight": d * h * hd, "o_proj.weight": h * hd * d, A_log: h, dt_bias: a, "conv.weight": 3 * h * hd * p.conv, "o_norm.weight": hd,
      };
    },
    linearTargets: (p) => ({
      q_proj: [p.dim, p.heads * evenHeadDim(p)], k_proj: [p.dim, p.heads * evenHeadDim(p)], v_proj: [p.dim, p.heads * evenHeadDim(p)],
      o_proj: [p.heads * evenHeadDim(p), p.dim],
    }),
    outFeatures: (p) => p.dim,
  },
  RGLRU: {
    infer: sameSeq,
    weights: (p) => ({ decay: p.dim, "gate_a.weight": p.dim ** 2, "gate_a.bias": p.dim, "gate_x.weight": p.dim ** 2, "gate_x.bias": p.dim }),
    outFeatures: (p) => p.dim,
  },
  TokenShift: { infer: sameSeq, weights: (p) => ({ mix: p.dim }), outFeatures: (p) => p.dim },
  FourierMix: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
};
