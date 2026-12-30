// Mirror of src/weightsmith/core/nodes/tensor.py.

import { halve, mod, need, rank, same, type Ins, type Outs, type P, type Rules } from "./kit";
import { INT_DTYPES, ShapeError, dimAdd, dimDiv, dimMul, fmtShape, numel } from "../shapes";

const prod = (xs: number[]) => xs.reduce((a, b) => a * b, 1);

const along = (p: P, ins: Ins): Outs => {
  const x = need(ins, "in");
  const n = x.shape.length;
  if (p.dim < -n || p.dim >= n) throw new ShapeError(`dim=${p.dim} is out of range for rank ${n}`, "in");
  return { out: { shape: [...x.shape], dtype: x.dtype } };
};

export const rules: Record<string, Rules> = {
  Concat: {
    infer: (p, ins, env) => {
      const a = need(ins, "a");
      const b = need(ins, "b");
      if (a.shape.length !== b.shape.length) throw new ShapeError(`rank mismatch ${fmtShape(a.shape)} vs ${fmtShape(b.shape)}`, "b");
      const d = mod(p.dim, a.shape.length);
      const out = a.shape.map((x, i) => {
        const y = b.shape[i];
        if (i === d) return dimAdd(env.resolve(x), env.resolve(y));
        if (env.unify(x, y)) return env.resolve(x);
        throw new ShapeError(`dim ${i} mismatch ${env.resolve(x)} vs ${env.resolve(y)}`, "b");
      });
      return { out: { shape: out, dtype: a.dtype } };
    },
  },
  Reshape: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const target = [...p.shape];
      if (target.filter((d) => d === -1).length > 1) throw new ShapeError("at most one -1 in reshape", "in");
      const a = numel(env.resolveShape(x.shape.slice(1)));
      const rest = target.slice(1).filter((d) => d !== -1);
      const b = numel(rest);
      const bad = () => new ShapeError(`cannot reshape ${fmtShape(env.resolveShape(x.shape))} into ${fmtShape(target)}`, "in");
      if (target.includes(-1)) {
        if (a !== null && b) {
          if (a % b) throw bad();
          target[target.indexOf(-1)] = a / b;
        } else target[target.indexOf(-1)] = dimMul(env.resolveShape(x.shape.slice(1)));
      } else if (a !== null && b !== null && a !== b) throw bad();
      if (target.length && !env.unify(x.shape[0], target[0])) throw new ShapeError("reshape must keep the batch dimension", "in");
      return { out: { shape: target, dtype: x.dtype } };
    },
  },
  Flatten: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const shape = env.resolveShape(x.shape);
      const n = shape.length;
      const s = n ? mod(p.start_dim, n) : 0;
      const e = n ? mod(p.end_dim, n) : 0;
      if (s > e) throw new ShapeError(`start_dim=${p.start_dim} is after end_dim=${p.end_dim} for ${fmtShape(shape)}`, "in");
      return { out: { shape: [...shape.slice(0, s), dimMul(shape.slice(s, e + 1)), ...shape.slice(e + 1)], dtype: x.dtype } };
    },
  },
  Unflatten: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const shape = env.resolveShape(x.shape);
      const d = mod(p.dim, shape.length);
      const sizes = [...p.sizes];
      if (sizes.filter((v: number) => v === -1).length > 1) throw new ShapeError("at most one -1 in sizes", "in");
      const known = sizes.filter((v: number) => v !== -1).reduce((a: number, b: number) => a * b, 1);
      if (sizes.includes(-1)) sizes[sizes.indexOf(-1)] = dimDiv(shape[d], known);
      else if (typeof shape[d] === "number" && shape[d] !== known) throw new ShapeError(`cannot split ${shape[d]} into ${sizes}`, "in");
      return { out: { shape: [...shape.slice(0, d), ...sizes, ...shape.slice(d + 1)], dtype: x.dtype } };
    },
  },
  Transpose: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const [a, b] = [mod(p.dim0, s.length), mod(p.dim1, s.length)];
      [s[a], s[b]] = [s[b], s[a]];
      return { out: { shape: s, dtype: x.dtype } };
    },
  },
  Permute: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const dims: number[] = [...p.dims];
      const sorted = dims.map((d) => mod(d, s.length)).sort((a, b) => a - b);
      if (sorted.length !== s.length || sorted.some((d, i) => d !== i)) throw new ShapeError(`dims ${dims} is not a permutation of ${s.length} dimensions`, "in");
      return { out: { shape: dims.map((d) => s[d < 0 ? d + s.length : d]), dtype: x.dtype } };
    },
  },
  Select: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const d = mod(p.dim, s.length);
      if (typeof s[d] === "number" && !(-s[d] <= p.index && p.index < s[d])) throw new ShapeError(`index ${p.index} out of range for size ${s[d]}`, "in");
      return { out: { shape: [...s.slice(0, d), ...s.slice(d + 1)], dtype: x.dtype } };
    },
  },
  Slice: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const d = mod(p.dim, s.length);
      const start = p.start;
      const end = p.end ?? null;
      const size = s[d];
      if (typeof size === "number") {
        const stop = end === null ? size : Math.min(end >= 0 ? end : size + end, size);
        s[d] = Math.max(0, stop - start);
      } else if (end !== null && end >= 0) s[d] = end - start;
      else s[d] = start ? `${size}-${start}` : size;
      return { out: { shape: s, dtype: x.dtype } };
    },
  },
  Unsqueeze: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const d = mod(p.dim, s.length + 1);
      return { out: { shape: [...s.slice(0, d), 1, ...s.slice(d)], dtype: x.dtype } };
    },
  },
  Chunk: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = halve(x, p.dim, env);
      return { a: { shape: [...s], dtype: x.dtype }, b: { shape: [...s], dtype: x.dtype } };
    },
  },
  Identity: { infer: same },
  Stack: {
    infer: (p, ins, env) => {
      const a = need(ins, "a");
      const b = need(ins, "b");
      env.unifyShapes(b.shape, a.shape, "b", "b vs a ");
      const s = env.resolveShape(a.shape);
      const d = mod(p.dim, s.length + 1);
      return { out: { shape: [...s.slice(0, d), 2, ...s.slice(d)], dtype: a.dtype } };
    },
  },
  Squeeze: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      if (!s.length) throw new ShapeError("cannot squeeze a scalar", "in");
      const d = mod(p.dim, s.length);
      if (s[d] !== 1 && typeof s[d] === "number") throw new ShapeError(`dim ${d} has size ${s[d]}, not 1`, "in");
      return { out: { shape: [...s.slice(0, d), ...s.slice(d + 1)], dtype: x.dtype } };
    },
  },
  Pad: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const pad: number[] = [...p.pad];
      if (pad.length % 2 || pad.length / 2 > s.length) throw new ShapeError(`pad ${pad} needs (left, right) pairs for at most ${s.length} trailing dims`, "in");
      for (let i = 0; i < pad.length / 2; i++) {
        const d = s.length - 1 - i;
        if (pad[2 * i] + pad[2 * i + 1]) s[d] = dimAdd(s[d], pad[2 * i] + pad[2 * i + 1]);
      }
      return { out: { shape: s, dtype: x.dtype } };
    },
  },
  Repeat: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      const reps: number[] = [...p.repeats];
      if (reps.length !== s.length) throw new ShapeError(`repeats ${reps} needs one entry per dim of ${fmtShape(s)}`, "in");
      return { out: { shape: s.map((d, i) => (reps[i] === 1 ? d : dimMul([reps[i], d]))), dtype: x.dtype } };
    },
  },
  TopK: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      if (!s.length) throw new ShapeError("cannot take top-k of a scalar", "in");
      const d = mod(p.dim, s.length);
      if (typeof s[d] === "number" && p.k > (s[d] as number)) throw new ShapeError(`k=${p.k} > size ${s[d]}`, "in");
      s[d] = p.k;
      return { values: { shape: [...s], dtype: x.dtype }, indices: { shape: [...s], dtype: "i64" } };
    },
  },
  ArgMax: {
    infer: (p, ins, env) => {
      const x = need(ins, "in");
      const s = env.resolveShape(x.shape);
      if (!s.length) throw new ShapeError("cannot argmax a scalar", "in");
      const d = mod(p.dim, s.length);
      return { out: { shape: [...s.slice(0, d), ...(p.keepdim ? [1] : []), ...s.slice(d + 1)], dtype: "i64" } };
    },
  },
  OneHot: {
    infer: (p, ins) => {
      const x = need(ins, "in");
      if (!INT_DTYPES.includes(x.dtype)) throw new ShapeError(`expects class ids (i64), got ${x.dtype}`, "in");
      return { out: { shape: [...x.shape, p.classes], dtype: "f32" } };
    },
  },
  Cast: {
    infer: (p, ins) => {
      const x = need(ins, "in");
      return { out: { shape: [...x.shape], dtype: p.dtype } };
    },
  },
  StopGradient: { infer: same },
  Parameter: {
    infer: (p) => {
      const shape: any[] = [...(p.shape ?? [])];
      if (!shape.length || !shape.every((d) => typeof d === "number" && Number.isInteger(d) && d > 0)) throw new ShapeError(`shape ${shape} must be positive integers`, null);
      return { out: { shape, dtype: "f32" } };
    },
    weights: (p) => ({ weight: prod(p.shape) }),
  },
  Gather: {
    infer: (_p, ins, env) => {
      const x = need(ins, "in");
      const i = need(ins, "index");
      rank(x, 3, "in", env, "B×T×D");
      rank(i, 2, "index", env, "B×K");
      if (i.dtype !== "i64") throw new ShapeError(`index must be i64, got ${i.dtype}`, "index");
      if (!env.unify(x.shape[0], i.shape[0])) throw new ShapeError("batch of index differs from input", "index");
      return { out: { shape: [x.shape[0], i.shape[1], x.shape[2]], dtype: x.dtype } };
    },
  },
  Roll: { infer: along },
  Flip: { infer: along },
};
