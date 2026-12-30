// Mirror of src/weightsmith/core/nodes/math.py.

import { binary, broadcast, float, mod, need, rankAtLeast, same, sameFloat, type Ins, type Outs, type P, type Rules } from "./kit";
import { ShapeError, SymbolEnv, fmtShape } from "../shapes";

const reduce = (p: P, ins: Ins, env: SymbolEnv): Outs => {
  const x = need(ins, "in");
  const s = env.resolveShape(x.shape);
  if (s.length < 1) throw new ShapeError("cannot reduce a scalar", "in");
  const d = mod(p.dim, s.length);
  const m = ins.mask;
  if (m) {
    if (m.shape.length > s.length || m.shape.length <= d)
      throw new ShapeError(`mask ${fmtShape(env.resolveShape(m.shape))} must cover the leading dims up to dim ${d}`, "mask");
    env.unifyShapes(m.shape, x.shape.slice(0, m.shape.length), "mask", "mask vs input ");
  }
  return { out: { shape: [...s.slice(0, d), ...(p.keepdim ? [1] : []), ...s.slice(d + 1)], dtype: x.dtype } };
};

export const rules: Record<string, Rules> = {
  Add: { infer: binary },
  Mul: { infer: binary },
  MeanPool: {
    infer: (p, ins) => {
      const x = need(ins, "in");
      float(x, "in");
      const d = mod(p.dim, Math.max(x.shape.length, 1));
      if (x.shape.length < 2) throw new ShapeError("expects rank ≥ 2", "in");
      return { out: { shape: x.shape.filter((_, i) => i !== d), dtype: x.dtype } };
    },
  },
  Sub: { infer: binary },
  Reduce: { infer: reduce },
  MatMul: {
    infer: (_p, ins, env) => {
      const a = need(ins, "a");
      const b = need(ins, "b");
      if (a.shape.length < 2 || b.shape.length < 2) throw new ShapeError("both operands need rank ≥ 2", "b");
      if (!env.unify(a.shape[a.shape.length - 1], b.shape[b.shape.length - 2]))
        throw new ShapeError(`inner dims differ: ${env.resolve(a.shape[a.shape.length - 1])} vs ${env.resolve(b.shape[b.shape.length - 2])}`, "b");
      const batch = broadcast({ shape: a.shape.slice(0, -2), dtype: a.dtype }, { shape: b.shape.slice(0, -2), dtype: a.dtype }, env).shape;
      return { out: { shape: [...batch, a.shape[a.shape.length - 2], b.shape[b.shape.length - 1]], dtype: a.dtype } };
    },
  },
  Scale: { infer: same },
  Math: { infer: sameFloat },
  Clamp: { infer: same },
  Pow: { infer: sameFloat },
  AddConst: { infer: same },
  Div: { infer: binary },
  Maximum: { infer: binary },
  Minimum: { infer: binary },
  Einsum: {
    infer: (p, ins, env) => {
      const eq = String(p.equation).replace(/ /g, "");
      const m = /^([a-zA-Z]+)(?:,([a-zA-Z]+))?->([a-zA-Z]*)$/.exec(eq);
      if (!m) throw new ShapeError(`equation '${p.equation}' must look like 'bij,bjk->bik' (letters only)`, "a");
      const sizes = new Map<string, any>();
      for (const [port, letters] of [["a", m[1]], ["b", m[2]]] as [string, string | undefined][]) {
        if (letters === undefined) {
          if (ins.b) throw new ShapeError("the equation names one operand, but b is connected", "b");
          continue;
        }
        const x = need(ins, port);
        if (x.shape.length !== letters.length) throw new ShapeError(`${port} has rank ${x.shape.length}, the equation gives it ${letters.length} (${letters})`, port);
        const s = env.resolveShape(x.shape);
        [...letters].forEach((ch, i) => {
          if (sizes.has(ch) && !env.unify(sizes.get(ch), s[i])) throw new ShapeError(`index ${ch}: ${env.resolve(sizes.get(ch))} ≠ ${s[i]}`, port);
          if (!sizes.has(ch)) sizes.set(ch, s[i]);
        });
      }
      const missing = [...m[3]].filter((c) => !sizes.has(c));
      if (missing.length) throw new ShapeError(`output index ${missing.join("")} appears in no input`, "a");
      return { out: { shape: [...m[3]].map((c) => env.resolve(sizes.get(c))), dtype: need(ins, "a").dtype } };
    },
  },
  Cumsum: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      rankAtLeast(x, 1, "in", env);
      return { out: { shape: [...x.shape], dtype: x.dtype } };
    },
  },
  Compare: {
    infer: (_p, ins, env) => {
      const a = need(ins, "a");
      return { out: { shape: ins.b ? broadcast(a, ins.b, env).shape : [...a.shape], dtype: "bool" } };
    },
  },
  Where: {
    infer: (_p, ins, env) => {
      const c = need(ins, "cond");
      if (c.dtype !== "bool") throw new ShapeError(`expects a bool mask (from Compare), got ${c.dtype}`, "cond");
      const ab = broadcast(need(ins, "a"), need(ins, "b"), env);
      return { out: broadcast(ab, { shape: c.shape, dtype: ab.dtype }, env) };
    },
  },
  VectorNorm: {
    infer: (p, ins, env) => {
      float(need(ins, "in"), "in");
      return reduce(p, ins, env);
    },
  },
};
