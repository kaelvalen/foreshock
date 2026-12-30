"""Training losses."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, Port, register
from ..shapes import INT_DTYPES, ShapeError, SymbolEnv, TensorType
from ._checks import AB, IN, need, need_float, need_rank, need_rank_at_least

_LOSS = {"weight": Param(1.0, "float", doc="Weight in the summed total loss")}
_TARGET = {"target_field": Param("y", "str")}
_OPT_T = Port("target", optional=True, doc="Unconnected: dataset field y")


def _ce_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    logits = need(ins, "logits")
    need_float(logits, "logits")
    need_rank_at_least(logits, 2, "logits", env)
    target = ins.get("target")
    if target is not None:
        if target.dtype not in INT_DTYPES:
            raise ShapeError(f"target must be class ids (i64), got {target.dtype}", "target")
        env.unify_shapes(target.shape, logits.shape[:-1], "target", "target vs logits[:-1] ")
    return {"loss": TensorType([], "f32")}


def _mse_infer(params: Params, ins: Ins, env: SymbolEnv) -> Outs:
    pred = need(ins, "pred")
    need_float(pred, "pred")
    target = ins.get("target")
    if target is not None:
        env.unify_shapes(target.shape, pred.shape, "target", "target vs pred ")
    return {"loss": TensorType([], "f32")}


register(
    NodeType(
        "CrossEntropy",
        "loss",
        "Classification loss. target defaults to the dataset label field.",
        [Port("logits"), _OPT_T],
        [Port("loss")],
        {**_LOSS, "label_smoothing": Param(0.0, "float"),
         "shift": Param(0, "int", doc="Multi-token prediction: score logits at t against the target at t + shift (dim 1 is time)"),
         "z_loss": Param(0.0, "float", doc="PaLM z-loss: adds this × mean logsumexp(logits)² over the targets, keeping logits from drifting"),
         "ignore_index": Param(-100, "int", signed=True, doc="Target value that is skipped (padding, prompt tokens)"),
         "target_field": Param("y", "str")},
        _ce_infer,
        loss=True,
    )
)

register(
    NodeType(
        "MSE",
        "loss",
        "Mean squared error. target defaults to the dataset label field.",
        [Port("pred"), _OPT_T],
        [Port("loss")],
        {**_LOSS, "target_field": Param("y", "str")},
        _mse_infer,
        loss=True,
    )
)


def _pred_target(pred_port: str, int_target: bool = False):
    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        pred = need(ins, pred_port)
        need_float(pred, pred_port)
        t = ins.get("target")
        if t is not None:
            if int_target:
                if t.dtype not in INT_DTYPES:
                    raise ShapeError(f"target must be class ids (i64), got {t.dtype}", "target")
                env.unify_shapes(t.shape, pred.shape[:-1], "target", f"target vs {pred_port}[:-1] ")
            else:
                env.unify_shapes(t.shape, pred.shape, "target", f"target vs {pred_port} ")
        return {"loss": TensorType([], "f32")}

    return infer


register(NodeType("BCEWithLogits", "loss", "Binary / multi-label cross-entropy on logits.", [Port("pred"), _OPT_T], [Port("loss")], {**_LOSS, **_TARGET}, _pred_target("pred"), loss=True))
register(NodeType("L1", "loss", "Mean absolute error.", [Port("pred"), _OPT_T], [Port("loss")], {**_LOSS, **_TARGET}, _pred_target("pred"), loss=True))
register(NodeType("Huber", "loss", "Smooth L1: quadratic below delta, linear above.", [Port("pred"), _OPT_T], [Port("loss")], {**_LOSS, **_TARGET, "delta": Param(1.0, "float")}, _pred_target("pred"), loss=True))
register(NodeType("NLL", "loss", "Negative log-likelihood on log-probabilities (after LogSoftmax).", [Port("log_probs"), _OPT_T], [Port("loss")], {**_LOSS, **_TARGET}, _pred_target("log_probs", True), loss=True))


def _kldiv_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "log_probs"), need(ins, "target_probs")
    env.unify_shapes(b.shape, a.shape, "target_probs", "target vs input ")
    return {"loss": TensorType([], "f32")}


register(NodeType("KLDiv", "loss", "KL(target ‖ input) for distillation; input is log-probabilities.", [Port("log_probs"), Port("target_probs")], [Port("loss")], {**_LOSS}, _kldiv_infer, loss=True))


def _contrastive_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a, b = need(ins, "a"), need(ins, "b")
    need_rank(a, 2, "a", env, "B×D")
    env.unify_shapes(b.shape, a.shape, "b", "b vs a ")
    n = ins.get("negatives")
    if n is not None:
        need_rank(n, 2, "negatives", env, "N×D")
        if not env.unify(n.shape[1], a.shape[1]):
            raise ShapeError(f"negatives have dim {env.resolve(n.shape[1])}, a has {env.resolve(a.shape[1])}", "negatives")
    return {"loss": TensorType([], "f32")}


register(
    NodeType("Contrastive", "loss", "In-batch contrastive loss (InfoNCE / MNRL / CLIP): row i of a matches row i of b; "
             "every other row of b, and any hard negatives, are wrong answers.",
             [Port("a"), Port("b"), Port("negatives", optional=True, doc="Hard negatives, N×D, appended as extra wrong answers")],
             [Port("loss")], {**_LOSS, "scale": Param(20.0, "float", doc="1 / temperature"), "symmetric": Param(False, "bool")},
             _contrastive_infer, loss=True)
)


def _triplet_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a = need(ins, "anchor")
    for port in ("positive", "negative"):
        env.unify_shapes(need(ins, port).shape, a.shape, port, f"{port} vs anchor ")
    return {"loss": TensorType([], "f32")}


register(NodeType("Triplet", "loss", "max(d(a,p) − d(a,n) + margin, 0).", [Port("anchor"), Port("positive"), Port("negative")], [Port("loss")], {**_LOSS, "margin": Param(1.0, "float")}, _triplet_infer, loss=True))


def _klg_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    mu, lv = need(ins, "mu"), need(ins, "logvar")
    env.unify_shapes(lv.shape, mu.shape, "logvar", "logvar vs mu ")
    return {"loss": TensorType([], "f32")}


register(NodeType("KLGaussian", "loss", "VAE prior term: KL(N(μ, σ²) ‖ N(0, 1)), summed over latent dims.", [Port("mu"), Port("logvar")], [Port("loss")], {**_LOSS}, _klg_infer, loss=True))


def _aux_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    return {"loss": TensorType([], "f32")}


register(NodeType("AuxLoss", "loss", "Adds any tensor (its mean) to the total loss: VQ commitment, MoE balance, regularisers.", IN, [Port("loss")], {**_LOSS}, _aux_infer, loss=True))

register(NodeType("Focal", "loss", "Cross-entropy that down-weights easy examples: (1 − p)^γ · CE (detection, imbalance).", [Port("logits"), _OPT_T], [Port("loss")],
                  {**_LOSS, **_TARGET, "gamma": Param(2.0, "float")}, _pred_target("logits", True), loss=True))

register(NodeType("Dice", "loss", "1 − Dice overlap of sigmoid(pred) and a 0/1 target (segmentation).", [Port("pred"), _OPT_T], [Port("loss")],
                  {**_LOSS, **_TARGET, "smooth": Param(1.0, "float")}, _pred_target("pred"), loss=True))


def _gnll_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    out = _pred_target("mean")(p, ins, env)
    env.unify_shapes(need(ins, "var").shape, need(ins, "mean").shape, "var", "var vs mean ")
    return out


register(NodeType("GaussianNLL", "loss", "Negative log-likelihood of the target under N(mean, var): regression with learned uncertainty.",
                  [Port("mean"), Port("var", doc="Positive variance (e.g. after Softplus)"), _OPT_T], [Port("loss")], {**_LOSS, **_TARGET}, _gnll_infer, loss=True))

register(NodeType("CosineEmbedding", "loss", "1 − cos(a, b): pulls paired embeddings together (target-free).", AB, [Port("loss")], {**_LOSS},
                  lambda p, ins, env: (env.unify_shapes(need(ins, "b").shape, need(ins, "a").shape, "b", "b vs a "), {"loss": TensorType([], "f32")})[1], loss=True))


def _ctc_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "logits")
    need_float(x, "logits")
    need_rank(x, 3, "logits", env, "B×T×C")
    t = ins.get("target")
    if t is not None:
        if t.dtype not in INT_DTYPES:
            raise ShapeError(f"target must be label ids (i64), got {t.dtype}", "target")
        need_rank(t, 2, "target", env, "B×S (padded)")
        if not env.unify(t.shape[0], x.shape[0]):
            raise ShapeError("batch of target differs from logits", "target")
    return {"loss": TensorType([], "f32")}


register(NodeType("CTC", "loss", "Connectionist temporal classification (speech, handwriting): aligns a B×T×C frame sequence with a "
                  "shorter label sequence without per-frame labels. Labels are padded with pad; blank is a class of its own.",
                  [Port("logits"), _OPT_T], [Port("loss")],
                  {**_LOSS, **_TARGET, "blank": Param(0, "int"), "pad": Param(-100, "int", signed=True, doc="Padding value in target")}, _ctc_infer, loss=True))


def _pref_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "logits")
    need_float(x, "logits")
    need_rank(x, 4, "logits", env, "B×2×T×V (chosen, rejected)")
    if not env.unify(x.shape[1], 2):
        raise ShapeError(f"dim 1 must hold the pair (2), got {env.resolve(x.shape[1])}", "logits")
    t = ins.get("target")
    if t is not None:
        if t.dtype not in INT_DTYPES:
            raise ShapeError(f"target must be token ids (i64), got {t.dtype}", "target")
        env.unify_shapes(t.shape, x.shape[:3], "target", "target vs logits[:-1] ")
    r = ins.get("ref")
    if r is not None:
        env.unify_shapes(r.shape, x.shape[:2], "ref", "ref vs B×2 ")
    return {"loss": TensorType([], "f32")}


register(NodeType("PreferenceLoss", "loss", "Preference optimisation on (chosen, rejected) pairs: DPO (Rafailov et al. 2023), IPO, or "
                  "reference-free SimPO (length-normalised, margin γ). Positions with ignore_index (the prompt, padding) are not scored.",
                  [Port("logits", doc="B×2×T×V, chosen first"), _OPT_T,
                   Port("ref", optional=True, doc="Reference model log-probabilities of each sequence, B×2 (DPO, IPO; unconnected: reference-free)")], [Port("loss")],
                  {**_LOSS, **_TARGET, "method": Param("dpo", "choice", choices=["dpo", "ipo", "simpo"]),
                   "beta": Param(0.1, "float", doc="DPO ~0.1, SimPO ~2"), "gamma": Param(0.5, "float", doc="SimPO target margin"),
                   "ignore_index": Param(-100, "int", signed=True)}, _pref_infer, loss=True))


def _distil_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    s = need(ins, "student")
    need_float(s, "student")
    need_rank_at_least(s, 2, "student", env)
    env.unify_shapes(need(ins, "teacher").shape, s.shape, "teacher", "teacher vs student ")
    return {"loss": TensorType([], "f32")}


register(NodeType("Distillation", "loss", "Knowledge distillation (Hinton et al. 2015): T²·KL(teacher ‖ student) between softened logits, averaged over "
                  "positions. No gradient reaches the teacher.", [Port("student"), Port("teacher")], [Port("loss")],
                  {**_LOSS, "temperature": Param(2.0, "float")}, _distil_infer, loss=True))


def _paired_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    a = need(ins, "a")
    need_float(a, "a")
    need_rank(a, 2, "a", env, "B×D")
    env.unify_shapes(need(ins, "b").shape, a.shape, "b", "b vs a ")
    return {"loss": TensorType([], "f32")}


register(NodeType("SigmoidContrastive", "loss", "SigLIP (Zhai et al. 2023): every pair in the batch is a yes/no question, so there is no softmax over "
                  "the batch. Normalise a and b first.", AB, [Port("loss")],
                  {**_LOSS, "scale": Param(10.0, "float"), "bias": Param(-10.0, "float")}, _paired_infer, loss=True))
register(NodeType("VICReg", "loss", "Self-supervised loss on two views (Bardes et al. 2022): match the pairs, keep each dimension's deviation above 1, "
                  "decorrelate the dimensions. Needs no negatives.", AB, [Port("loss")],
                  {**_LOSS, "sim": Param(25.0, "float"), "std": Param(25.0, "float"), "cov": Param(1.0, "float")}, _paired_infer, loss=True))
