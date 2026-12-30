"""Convolutions and their transposes."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, register
from ..shapes import ShapeError, SymbolEnv, TensorType, conv_out, conv_transpose_out
from ._checks import IN, OUT, need, need_channels, need_float, need_rank

_CONV_PARAMS = {
    "in_channels": Param(None, "int", required=True, size_of="in[1]"),
    "out_channels": Param(None, "int", required=True),
    "kernel_size": Param(3, "int"),
    "stride": Param(1, "int"),
    "padding": Param(1, "int"),
    "dilation": Param(1, "int"),
    "groups": Param(1, "int", doc="groups = in_channels for a depthwise convolution"),
    "bias": Param(True, "bool"),
}


def _conv(nd: int):
    layout = {1: "B×C×L", 2: "B×C×H×W", 3: "B×C×D×H×W"}[nd]

    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_float(x, "in")
        need_rank(x, nd + 2, "in", env, layout)
        need_channels(x, p["in_channels"], env)
        g = p["groups"]
        if p["in_channels"] % g or p["out_channels"] % g:
            raise ShapeError(f"groups={g} must divide in_channels and out_channels", "in")
        sp = [conv_out(env.resolve(d), p["kernel_size"], p["stride"], p["padding"], p["dilation"]) for d in x.shape[2:]]
        return {"out": TensorType([x.shape[0], p["out_channels"], *sp], x.dtype)}

    def weights(p: Params) -> dict[str, int]:
        w = {"weight": p["out_channels"] * (p["in_channels"] // p["groups"]) * p["kernel_size"] ** nd}
        if p.get("bias", True):
            w["bias"] = p["out_channels"]
        return w

    return infer, weights


for _nd in (1, 2, 3):
    _inf, _w = _conv(_nd)
    register(NodeType(f"Conv{_nd}d", "convolution", f"{_nd}D convolution over {['', 'B×C×L', 'B×C×H×W', 'B×C×D×H×W'][_nd]}.", IN, OUT, dict(_CONV_PARAMS), _inf, _w))


def _convT_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["in_channels"], env)
    sp = [conv_transpose_out(env.resolve(d), p["kernel_size"], p["stride"], p["padding"], p["output_padding"]) for d in x.shape[2:]]
    return {"out": TensorType([x.shape[0], p["out_channels"], *sp], x.dtype)}


register(
    NodeType(
        "ConvTranspose2d",
        "convolution",
        "Transposed 2D convolution (learned upsampling).",
        IN,
        OUT,
        {
            "in_channels": Param(None, "int", required=True, size_of="in[1]"),
            "out_channels": Param(None, "int", required=True),
            "kernel_size": Param(2, "int"),
            "stride": Param(2, "int"),
            "padding": Param(0, "int"),
            "output_padding": Param(0, "int"),
            "bias": Param(True, "bool"),
        },
        _convT_infer,
        lambda p: {"weight": p["in_channels"] * p["out_channels"] * p["kernel_size"] ** 2, **({"bias": p["out_channels"]} if p.get("bias", True) else {})},
    )
)


def _convT(nd: int):
    layout = {1: "B×C×L", 3: "B×C×D×H×W"}[nd]

    def infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
        x = need(ins, "in")
        need_float(x, "in")
        need_rank(x, nd + 2, "in", env, layout)
        need_channels(x, p["in_channels"], env)
        sp = [conv_transpose_out(env.resolve(d), p["kernel_size"], p["stride"], p["padding"], p["output_padding"]) for d in x.shape[2:]]
        return {"out": TensorType([x.shape[0], p["out_channels"], *sp], x.dtype)}

    return infer


for _nd in (1, 3):
    register(NodeType(f"ConvTranspose{_nd}d", "convolution", f"Transposed {_nd}D convolution (learned upsampling).", IN, OUT,
                      {"in_channels": Param(None, "int", required=True, size_of="in[1]"), "out_channels": Param(None, "int", required=True),
                       "kernel_size": Param(2, "int"), "stride": Param(2, "int"), "padding": Param(0, "int"), "output_padding": Param(0, "int"),
                       "bias": Param(True, "bool")},
                      _convT(_nd),
                      lambda p, nd=_nd: {"weight": p["in_channels"] * p["out_channels"] * p["kernel_size"] ** nd,
                                         **({"bias": p["out_channels"]} if p.get("bias", True) else {})}))


def _spectral_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 4, "in", env, "B×C×H×W")
    need_channels(x, p["in_channels"], env)
    h, w = env.resolve(x.shape[2]), env.resolve(x.shape[3])
    m = p["modes"]
    if isinstance(h, int) and 2 * m > h or isinstance(w, int) and m > w // 2 + 1:
        raise ShapeError(f"modes={m} is too many for a {h}×{w} map (at most H/2 and W/2 + 1)", "in")
    return {"out": TensorType([x.shape[0], p["out_channels"], *x.shape[2:]], x.dtype)}


register(NodeType("SpectralConv2d", "convolution", "Fourier layer (FNO, Li et al. 2021): multiplies the lowest frequencies of a B×C×H×W map by "
                  "learned complex weights. Its receptive field is the whole map, and the weights do not depend on the resolution.", IN, OUT,
                  {"in_channels": Param(None, "int", required=True, size_of="in[1]"), "out_channels": Param(None, "int", required=True),
                   "modes": Param(12, "int", doc="Frequencies kept per axis")}, _spectral_infer,
                  lambda p: {"weight": 4 * p["in_channels"] * p["out_channels"] * p["modes"] ** 2}))
