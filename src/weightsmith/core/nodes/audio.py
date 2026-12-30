"""Audio front ends."""

from __future__ import annotations

from ..registry import Ins, NodeType, Outs, Param, Params, register
from ..shapes import SymbolEnv, TensorType
from ._checks import IN, OUT, need, need_float, need_rank


def _spec_infer(p: Params, ins: Ins, env: SymbolEnv) -> Outs:
    x = need(ins, "in")
    need_float(x, "in")
    need_rank(x, 2, "in", env, "B×L (waveform)")
    length = env.resolve(x.shape[1])
    frames = length // p["hop"] + 1 if isinstance(length, int) else f"{length}//{p['hop']}+1"
    feats = p["mels"] or p["n_fft"] // 2 + 1
    return {"out": TensorType([x.shape[0], feats, frames], x.dtype)}


register(NodeType("Spectrogram", "audio", "Waveform B×L → power spectrogram B×F×frames (STFT, Hann window, centred), on a mel scale "
                  "when mels > 0, log-compressed when log is on.", IN, OUT,
                  {"n_fft": Param(400, "int"), "hop": Param(160, "int"), "mels": Param(80, "int", doc="Mel bands (0 = linear frequencies, n_fft/2 + 1)"),
                   "sample_rate": Param(16000, "int"), "log": Param(True, "bool")},
                  _spec_infer))
