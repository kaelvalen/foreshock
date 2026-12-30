// Mirror of src/weightsmith/core/nodes/attention.py.

import { bias, float, lastDim, need, rank, rankAtLeast, seq, type Ins, type Outs, type P, type Rules } from "./kit";
import { ShapeError, SymbolEnv, fmtShape } from "../shapes";

const headDim = (p: P) => p.head_dim || p.dim / p.heads;

const qDim = (p: P) => p.heads * headDim(p);

const kvDim = (p: P) => (p.kv_heads || p.heads) * headDim(p);

const seqBias = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  rankAtLeast(x, 2, "in", env);
  const t = env.resolve(x.shape[1]);
  return { out: { shape: [p.heads, t, t], dtype: "f32" } };
};

export const rules: Record<string, Rules> = {
  Attention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      lastDim(x, p.dim, "in", env, "dim");
      let hd = p.head_dim;
      if (hd == null) {
        if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
        hd = p.dim / p.heads;
      } else if (hd <= 0) {
        throw new ShapeError(`head_dim=${hd} must be positive`, "in");
      }
      const kv = p.kv_heads || p.heads;
      if (p.heads % kv) throw new ShapeError(`heads=${p.heads} is not divisible by kv_heads=${kv}`, "in");
      if (p.rope && hd % 2) throw new ShapeError("RoPE needs an even head dimension", "in");
      const rd = p.rotary_dim;
      if (rd != null && (rd <= 0 || rd % 2 || rd > hd)) throw new ShapeError(`rotary_dim=${rd} must be even and in 2..head_dim=${hd}`, "in");
      const kvShape = [x.shape[0], 2, kv, x.shape[1], hd];
      for (const port of ["shared_kv", "v_first"]) {
        const s = ins[port];
        if (s) {
          float(s, port);
          env.unifyShapes(s.shape, kvShape, port, `${port} vs B×2×kv_heads×T×head_dim `);
        }
      }
      if (!(p.own_kv ?? true) && !ins.shared_kv) throw new ShapeError("own_kv=false: connect shared_kv (another Attention's kv output)", "shared_kv");
      const m = ins.mask;
      if (m && (m.shape.length !== 2 || !env.unify(m.shape[0], x.shape[0]) || !env.unify(m.shape[1], x.shape[1])))
        throw new ShapeError(`mask must be B×T, got ${fmtShape(env.resolveShape(m.shape))}`, "mask");
      const b = ins.bias;
      if (b) {
        const t = env.resolve(x.shape[1]);
        const bs = env.resolveShape(b.shape);
        const n = bs.length;
        if (![3, 4].includes(n) || !env.unify(bs[n - 1], t) || !env.unify(bs[n - 2], t) || !env.unify(bs[n - 3], p.heads))
          throw new ShapeError(`bias must be heads×T×T (${p.heads}×${t}×${t}), got ${fmtShape(bs)}`, "bias");
      }
      return { out: { shape: [...x.shape], dtype: x.dtype }, kv: { shape: kvShape, dtype: x.dtype } };
    },
    weights: (p) => {
      const d = p.dim;
      const qd = qDim(p);
      const kvd = kvDim(p);
      const hd = headDim(p);
      const own = p.own_kv ?? true;
      const w: Record<string, number> = {};
      for (const [k, fin, fout] of [["q_proj", d, qd], ["k_proj", d, kvd], ["v_proj", d, kvd], ["o_proj", qd, d]] as [string, number, number][]) {
        if (!own && (k === "k_proj" || k === "v_proj")) continue;
        w[`${k}.weight`] = fin * fout;
        if (k === "o_proj" ? (p.o_bias ?? true) : bias(p)) w[`${k}.bias`] = fout;
      }
      if (p.qk_norm === "rms") {
        w["q_norm.weight"] = hd;
        if (own) w["k_norm.weight"] = hd;
      }
      if ((p.gate ?? "none") !== "none") w["g_proj.weight"] = d * (p.gate === "head" ? p.heads : qd);
      if (p.sinks) w["sinks"] = p.heads;
      return w;
    },
    linearTargets: (p) => {
      const t: Record<string, [number, number]> = { q_proj: [p.dim, qDim(p)], k_proj: [p.dim, kvDim(p)], v_proj: [p.dim, kvDim(p)], o_proj: [qDim(p), p.dim] };
      if (!(p.own_kv ?? true)) {
        delete t.k_proj;
        delete t.v_proj;
      }
      return t;
    },
    outFeatures: (p) => p.dim,
  },
  CrossAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const c = need(ins, "context");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      rank(c, 3, "context", env, "B×S×Dc");
      lastDim(x, p.dim, "in", env, "dim");
      lastDim(c, p.context_dim || p.dim, "context", env, "context_dim");
      if (!env.unify(x.shape[0], c.shape[0])) throw new ShapeError("batch of context differs from input", "context");
      if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const d = p.dim;
      const c = p.context_dim || p.dim;
      const w: Record<string, number> = { "q_proj.weight": d * d, "k_proj.weight": c * d, "v_proj.weight": c * d, "o_proj.weight": d * d };
      if (bias(p)) Object.assign(w, { "q_proj.bias": d, "k_proj.bias": d, "v_proj.bias": d, "o_proj.bias": d });
      return w;
    },
    linearTargets: (p) => ({ q_proj: [p.dim, p.dim], k_proj: [p.context_dim || p.dim, p.dim], v_proj: [p.context_dim || p.dim, p.dim], o_proj: [p.dim, p.dim] }),
    outFeatures: (p) => p.dim,
  },
  ALiBi: { infer: seqBias },
  SlidingWindowBias: { infer: seqBias },
  LinearAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 3, "in", env, "B×T×D");
      lastDim(x, p.dim, "in", env, "dim");
      if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const w: Record<string, number> = {};
      for (const k of ["q_proj", "k_proj", "v_proj", "o_proj"]) {
        w[`${k}.weight`] = p.dim * p.dim;
        w[`${k}.bias`] = p.dim;
      }
      return w;
    },
    linearTargets: (p) => Object.fromEntries(["q_proj", "k_proj", "v_proj", "o_proj"].map((k) => [k, [p.dim, p.dim] as [number, number]])),
    outFeatures: (p) => p.dim,
  },
  MLAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      if (p.qk_rope_dim % 2 || p.qk_rope_dim <= 0) throw new ShapeError("qk_rope_dim must be even and positive", "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const [d, h, qr, kvr] = [p.dim, p.heads, p.q_lora_rank, p.kv_lora_rank];
      const qk = p.qk_nope_dim + p.qk_rope_dim;
      const q: Record<string, number> = qr ? { "q_a_proj.weight": d * qr, "q_a_layernorm.weight": qr, "q_b_proj.weight": qr * h * qk } : { "q_proj.weight": d * h * qk };
      return {
        ...q, "kv_a_proj_with_mqa.weight": d * (kvr + p.qk_rope_dim), "kv_a_layernorm.weight": kvr,
        "kv_b_proj.weight": kvr * h * (p.qk_nope_dim + p.v_head_dim), "o_proj.weight": h * p.v_head_dim * d,
      };
    },
    outFeatures: (p) => p.dim,
  },
  DiffAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      seq(x, p.dim, env);
      if (p.dim % (2 * p.heads)) throw new ShapeError(`dim=${p.dim} must be divisible by 2·heads=${2 * p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => {
      const hd = p.dim / p.heads;
      const w: Record<string, number> = {};
      for (const k of ["q_proj", "k_proj", "v_proj", "o_proj"]) w[`${k}.weight`] = p.dim * p.dim;
      for (const k of ["lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"]) w[k] = hd / 2;
      w["subln.weight"] = hd;
      return w;
    },
    linearTargets: (p) => Object.fromEntries(["q_proj", "k_proj", "v_proj", "o_proj"].map((k) => [k, [p.dim, p.dim] as [number, number]])),
    outFeatures: (p) => p.dim,
  },
  WindowAttention: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      float(x, "in");
      rank(x, 4, "in", env, "B×H×W×C (channels last)");
      lastDim(x, p.dim, "in", env, "dim");
      for (const d of env.resolveShape(x.shape.slice(1, 3)))
        if (typeof d === "number" && d % p.window) throw new ShapeError(`spatial size ${d} is not divisible by window=${p.window}`, "in");
      if (!(p.shift >= 0 && p.shift < p.window)) throw new ShapeError(`shift=${p.shift} must be in 0..window-1`, "in");
      if (p.dim % p.heads) throw new ShapeError(`dim=${p.dim} is not divisible by heads=${p.heads}`, "in");
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
    weights: (p) => ({
      "qkv.weight": 3 * p.dim ** 2, "qkv.bias": 3 * p.dim, "proj.weight": p.dim ** 2, "proj.bias": p.dim,
      relative_position_bias_table: (2 * p.window - 1) ** 2 * p.heads,
    }),
    linearTargets: (p) => ({ qkv: [p.dim, 3 * p.dim], proj: [p.dim, p.dim] }),
    outFeatures: (p) => p.dim,
  },
};
