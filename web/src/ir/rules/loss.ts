// Mirror of src/weightsmith/core/nodes/loss.py.

import { float, need, rank, rankAtLeast, type Ins, type Outs, type P, type Rules } from "./kit";
import { INT_DTYPES, ShapeError, SymbolEnv } from "../shapes";

function predTarget(predPort: string, intTarget = false): Rules["infer"] {
  return (_p, ins, env) => {
    const pred = need(ins, predPort);
    float(pred, predPort);
    const t = ins.target;
    if (t) {
      if (intTarget) {
        if (!INT_DTYPES.includes(t.dtype)) throw new ShapeError(`target must be class ids (i64), got ${t.dtype}`, "target");
        env.unifyShapes(t.shape, pred.shape.slice(0, -1), "target", `target vs ${predPort}[:-1] `);
      } else env.unifyShapes(t.shape, pred.shape, "target", `target vs ${predPort} `);
    }
    return { loss: { shape: [], dtype: "f32" } };
  };
}

const scalarLoss = (): Outs => ({ loss: { shape: [], dtype: "f32" } });

const paired = (_p: P, ins: Ins, env: SymbolEnv): Outs => {
  const a = need(ins, "a");
  float(a, "a");
  rank(a, 2, "a", env, "B×D");
  env.unifyShapes(need(ins, "b").shape, a.shape, "b", "b vs a ");
  return scalarLoss();
};

export const rules: Record<string, Rules> = {
  CrossEntropy: {
    infer: (_p, ins, env) => {
      const logits = need(ins, "logits");
      float(logits, "logits");
      rankAtLeast(logits, 2, "logits", env);
      const target = ins.target;
      if (target) {
        if (!INT_DTYPES.includes(target.dtype)) throw new ShapeError(`target must be class ids (i64), got ${target.dtype}`, "target");
        env.unifyShapes(target.shape, logits.shape.slice(0, -1), "target", "target vs logits[:-1] ");
      }
      return { loss: { shape: [], dtype: "f32" } };
    },
  },
  MSE: {
    infer: (_p, ins, env) => {
      const pred = need(ins, "pred");
      float(pred, "pred");
      if (ins.target) env.unifyShapes(ins.target.shape, pred.shape, "target", "target vs pred ");
      return { loss: { shape: [], dtype: "f32" } };
    },
  },
  BCEWithLogits: { infer: predTarget("pred") },
  L1: { infer: predTarget("pred") },
  Huber: { infer: predTarget("pred") },
  NLL: { infer: predTarget("log_probs", true) },
  KLDiv: {
    infer: (_p: P, ins: Ins, env: SymbolEnv) => {
      env.unifyShapes(need(ins, "target_probs").shape, need(ins, "log_probs").shape, "target_probs", "target vs input ");
      return scalarLoss();
    },
  },
  Contrastive: {
    infer: (_p, ins, env) => {
      const a = need(ins, "a");
      const b = need(ins, "b");
      rank(a, 2, "a", env, "B×D");
      env.unifyShapes(b.shape, a.shape, "b", "b vs a ");
      const n = ins.negatives;
      if (n) {
        rank(n, 2, "negatives", env, "N×D");
        if (!env.unify(n.shape[1], a.shape[1]))
          throw new ShapeError(`negatives have dim ${env.resolve(n.shape[1])}, a has ${env.resolve(a.shape[1])}`, "negatives");
      }
      return scalarLoss();
    },
  },
  Triplet: {
    infer: (_p, ins, env) => {
      const a = need(ins, "anchor");
      for (const port of ["positive", "negative"]) env.unifyShapes(need(ins, port).shape, a.shape, port, `${port} vs anchor `);
      return scalarLoss();
    },
  },
  KLGaussian: {
    infer: (_p, ins, env) => {
      env.unifyShapes(need(ins, "logvar").shape, need(ins, "mu").shape, "logvar", "logvar vs mu ");
      return scalarLoss();
    },
  },
  AuxLoss: {
    infer: (_p, ins) => {
      float(need(ins, "in"), "in");
      return scalarLoss();
    },
  },
  Focal: { infer: predTarget("logits", true) },
  Dice: { infer: predTarget("pred") },
  GaussianNLL: {
    infer: (p, ins, env) => {
      const out = predTarget("mean")!(p, ins, env);
      env.unifyShapes(need(ins, "var").shape, need(ins, "mean").shape, "var", "var vs mean ");
      return out;
    },
  },
  CosineEmbedding: {
    infer: (_p, ins, env) => {
      env.unifyShapes(need(ins, "b").shape, need(ins, "a").shape, "b", "b vs a ");
      return scalarLoss();
    },
  },
  CTC: {
    infer: (_p, ins, env) => {
      const x = need(ins, "logits");
      float(x, "logits");
      rank(x, 3, "logits", env, "B×T×C");
      const t = ins.target;
      if (t) {
        if (!INT_DTYPES.includes(t.dtype)) throw new ShapeError(`target must be label ids (i64), got ${t.dtype}`, "target");
        rank(t, 2, "target", env, "B×S (padded)");
        if (!env.unify(t.shape[0], x.shape[0])) throw new ShapeError("batch of target differs from logits", "target");
      }
      return scalarLoss();
    },
  },
  PreferenceLoss: {
    infer: (_p, ins, env) => {
      const x = need(ins, "logits");
      float(x, "logits");
      rank(x, 4, "logits", env, "B×2×T×V (chosen, rejected)");
      if (!env.unify(x.shape[1], 2)) throw new ShapeError(`dim 1 must hold the pair (2), got ${env.resolve(x.shape[1])}`, "logits");
      const t = ins.target;
      if (t) {
        if (!INT_DTYPES.includes(t.dtype)) throw new ShapeError(`target must be token ids (i64), got ${t.dtype}`, "target");
        env.unifyShapes(t.shape, x.shape.slice(0, 3), "target", "target vs logits[:-1] ");
      }
      const r = ins.ref;
      if (r) env.unifyShapes(r.shape, x.shape.slice(0, 2), "ref", "ref vs B×2 ");
      return scalarLoss();
    },
  },
  Distillation: {
    infer: (_p, ins, env) => {
      const s = need(ins, "student");
      float(s, "student");
      rankAtLeast(s, 2, "student", env);
      env.unifyShapes(need(ins, "teacher").shape, s.shape, "teacher", "teacher vs student ");
      return scalarLoss();
    },
  },
  SigmoidContrastive: { infer: paired },
  VICReg: { infer: paired },
};
