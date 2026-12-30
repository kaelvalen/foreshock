"""What each node type becomes in PyTorch: its constructor, its forward expression, its loss.

`emit.py` decides where these lines go. A node with a constructor and one `in` port needs no
forward case: it is called with its input.
"""

from __future__ import annotations

from typing import Any


def literal(v: Any) -> str:
    return repr(v)


class Sym:
    """A block parameter inside a parametric subgraph class: renders as its Python expression."""

    def __init__(self, expr: str):
        self.expr = expr

    def __repr__(self) -> str:
        return self.expr

    __str__ = __repr__


def _kw(p: dict[str, Any], key: str, default: Any, name: str | None = None) -> str:
    """", key=value" only when it differs from the constructor default (keeps the code short)."""
    v = p.get(key)
    return "" if v == default and not isinstance(v, Sym) else f", {name or key}={literal(v)}"


def module_ctor(t: str, p: dict[str, Any]) -> tuple[str | None, set[str]]:
    """(constructor expression, building blocks needed). None: stateless node."""
    match t:
        # layers
        case "Linear":
            return f"nn.Linear({p['in']}, {p['out']}{'' if p['bias'] else ', bias=False'})", set()
        case "MLP":
            out = p.get("out") or p["dim"]
            return f"MLP({p['dim']}, {p['hidden']}, {out}, act={literal(p['act'])}, dropout={literal(p['dropout'])})", {"MLP"}
        case "GatedMLP":
            out = p.get("out") or p["dim"]
            b = ", bias=True" if p.get("bias") else ""
            return f"GatedMLP({p['dim']}, {p['hidden']}, {out}, act={literal(p['act'])}{b})", {"GatedMLP"}
        case "MoE":
            extra = _kw(p, "router", "softmax") + _kw(p, "shared_hidden", 0) + _kw(p, "balance", "none")
            return f"MoE({p['dim']}, {p['hidden']}, num_experts={p['num_experts']}, top_k={p['top_k']}{extra})", {"MoE", "GatedMLP"}
        case "SqueezeExcite":
            return f"SqueezeExcite({p['channels']}{_kw(p, 'reduction', 4)})", {"SqueezeExcite"}
        case "BitLinear":
            return f"BitLinear({p['in']}, {p['out']}, bias={p['bias']})", {"BitLinear"}
        case "KANLinear":
            return f"KANLinear({p['in']}, {p['out']}{_kw(p, 'grid', 8)}{_kw(p, 'range', 2.0, 'span')})", {"KANLinear"}
        case "ECA":
            return f"ECA({_kw(p, 'kernel', 3).lstrip(', ')})", {"ECA"}
        # convolution
        case "Conv1d" | "Conv2d" | "Conv3d":
            extra = _kw(p, "stride", 1) + _kw(p, "padding", 0) + _kw(p, "dilation", 1) + _kw(p, "groups", 1) + _kw(p, "bias", True)
            return f"nn.{t}({p['in_channels']}, {p['out_channels']}, kernel_size={p['kernel_size']}{extra})", set()
        case "ConvTranspose1d" | "ConvTranspose2d" | "ConvTranspose3d":
            extra = _kw(p, "padding", 0) + _kw(p, "output_padding", 0) + _kw(p, "bias", True)
            return f"nn.{t}({p['in_channels']}, {p['out_channels']}, kernel_size={p['kernel_size']}, stride={p['stride']}{extra})", set()
        case "SpectralConv2d":
            return f"SpectralConv2d({p['in_channels']}, {p['out_channels']}{_kw(p, 'modes', 12)})", {"SpectralConv2d"}
        # pooling
        case "MaxPool1d" | "MaxPool2d" | "MaxPool3d" | "AvgPool1d" | "AvgPool2d" | "AvgPool3d":
            return f"nn.{t}({p['kernel_size']}, stride={p.get('stride') or p['kernel_size']}{_kw(p, 'padding', 0)})", set()
        case "AdaptiveAvgPool1d" | "AdaptiveAvgPool2d" | "AdaptiveMaxPool1d" | "AdaptiveMaxPool2d":
            return f"nn.{t}({p['output_size']})", set()
        case "Upsample":
            return f"nn.Upsample(scale_factor={p['scale_factor']}, mode={literal(p['mode'])})", set()
        case "PixelShuffle":
            return f"nn.PixelShuffle({p['upscale_factor']})", set()
        case "AttentionPool":
            return f"AttentionPool({p['dim']}{_kw(p, 'heads', 8)})", {"AttentionPool"}
        case "GeM":
            return f"GeM({_kw(p, 'p', 3.0).lstrip(', ')})", {"GeM"}
        case "BlurPool":
            return f"BlurPool({_kw(p, 'stride', 2).lstrip(', ')})", {"BlurPool"}
        # attention
        case "Attention":
            extra = ""
            if p.get("kv_heads") and p["kv_heads"] != p["heads"]:
                extra += f", kv_heads={p['kv_heads']}"
            if not p.get("o_bias", True):
                extra += ", o_bias=False"
            if p.get("rope"):
                extra += f", rope=True, rope_theta={literal(p['rope_theta'])}"
            extra += _kw(p, "rope_scaling", None) + _kw(p, "qk_norm", "none") + _kw(p, "chunk", 0) + _kw(p, "nope_temp", False) + _kw(p, "softcap", 0.0) + _kw(p, "head_dim", None)
            extra += _kw(p, "rotary_dim", None) + _kw(p, "gate", "none") + _kw(p, "sinks", False) + _kw(p, "own_kv", True)
            return (
                f"Attention({p['dim']}, heads={p['heads']}{extra}, causal={p['causal']}, dropout={literal(p['dropout'])}, bias={p['bias']})",
                {"Attention"},
            )
        case "CrossAttention":
            extra = _kw(p, "context_dim", None) + _kw(p, "dropout", 0.0) + _kw(p, "bias", True)
            return f"CrossAttention({p['dim']}, heads={p['heads']}{extra})", {"CrossAttention"}
        case "ALiBi":
            return f"ALiBi({p['heads']}{_kw(p, 'causal', True)})", {"ALiBi"}
        case "SlidingWindowBias":
            return f"SlidingWindowBias({p['heads']}, {p['window']}{_kw(p, 'causal', True)})", {"SlidingWindowBias"}
        case "LinearAttention":
            return f"LinearAttention({p['dim']}, heads={p['heads']}{_kw(p, 'causal', False)})", {"LinearAttention"}
        case "MLAttention":
            extra = "".join(_kw(p, k, d) for k, d in (("heads", 8), ("q_lora_rank", 0), ("kv_lora_rank", 64), ("qk_nope_dim", 32),
                                                      ("qk_rope_dim", 16), ("v_head_dim", 32), ("rope_theta", 10000.0), ("causal", False)))
            return f"MLAttention({p['dim']}{extra})", {"MLAttention"}
        case "DiffAttention":
            return f"DiffAttention({p['dim']}{_kw(p, 'heads', 4)}{_kw(p, 'causal', False)}{_kw(p, 'depth', 0)})", {"DiffAttention"}
        case "WindowAttention":
            return f"WindowAttention({p['dim']}{_kw(p, 'heads', 4)}{_kw(p, 'window', 7)}{_kw(p, 'shift', 0)})", {"WindowAttention"}
        # sequence
        case "LSTM" | "GRU" | "RNN":
            extra = _kw(p, "layers", 1) + _kw(p, "bidirectional", False) + _kw(p, "dropout", 0.0) + _kw(p, "bias", True)
            return f"Recurrent({t!r}, {p['input']}, {p['hidden']}{extra})", {"Recurrent"}
        case "Mamba":
            extra = _kw(p, "d_state", 16) + _kw(p, "d_conv", 4) + _kw(p, "expand", 2) + _kw(p, "dt_rank", None)
            return f"Mamba({p['dim']}{extra})", {"Mamba"}
        case "ShortConv":
            return f"ShortConv({p['dim']}{_kw(p, 'kernel', 4)}{_kw(p, 'act', 'none')}{_kw(p, 'bias', False)})", {"ShortConv"}
        case "GatedDeltaNet":
            extra = _kw(p, "heads", 4) + _kw(p, "head_dim", None) + _kw(p, "conv", 4) + _kw(p, "decay", "head")
            return f"GatedDeltaNet({p['dim']}{extra})", {"GatedDeltaNet"}
        case "RGLRU":
            return f"RGLRU({p['dim']})", {"RGLRU"}
        case "TokenShift":
            return f"TokenShift({p['dim']})", {"TokenShift"}
        # memory
        case "NGramMemory":
            extra = f", orders={list(p['orders'])!r}" + _kw(p, "heads", 4) + _kw(p, "table", 4096) + _kw(p, "mem_dim", 32)
            return f"NGramMemory({p['dim']}{extra})", {"NGramMemory"}
        case "ProductKeyMemory":
            extra = _kw(p, "keys", 64) + _kw(p, "key_dim", 64) + _kw(p, "topk", 8) + _kw(p, "heads", 1)
            return f"ProductKeyMemory({p['dim']}{extra})", {"ProductKeyMemory"}
        # embedding
        case "Embedding":
            return f"nn.Embedding({p['num']}, {p['dim']})", set()
        case "PositionalEmbedding":
            return f"PositionalEmbedding({p['max_len']}, {p['dim']}{_kw(p, 'offset', 0)})", {"PositionalEmbedding"}
        case "SinusoidalPositional":
            return f"SinusoidalPositional({p['dim']})", {"SinusoidalPositional"}
        case "ClassToken":
            return f"ClassToken({p['dim']})", {"ClassToken"}
        case "PatchEmbed":
            return f"PatchEmbed({p['in_channels']}, {p['dim']}, patch={p['patch']})", {"PatchEmbed"}
        case "RelativePositionBias":
            extra = _kw(p, "buckets", 32) + _kw(p, "max_distance", 128) + _kw(p, "bidirectional", True)
            return f"RelativePositionBias({p['heads']}{extra})", {"RelativePositionBias"}
        case "TimestepEmbedding":
            return f"TimestepEmbedding({p['dim']}{_kw(p, 'hidden', None)}{_kw(p, 'max_period', 10000.0)})", {"TimestepEmbedding"}
        case "FourierFeatures":
            return f"FourierFeatures({p['in']}{_kw(p, 'out', 256, 'dim_out')}{_kw(p, 'scale', 10.0)})", {"FourierFeatures"}
        # norm
        case "LayerNorm":
            return f"nn.LayerNorm({p['dim']}, eps={literal(p['eps'])})", set()
        case "RMSNorm":
            return f"nn.RMSNorm({p['dim']}, eps={literal(p['eps'])})", set()
        case "BatchNorm1d" | "BatchNorm2d":
            return f"nn.{t}({p['features']}{_kw(p, 'eps', 1e-5)}{_kw(p, 'momentum', 0.1)})", set()
        case "GroupNorm":
            return f"nn.GroupNorm({p['groups']}, {p['channels']}{_kw(p, 'eps', 1e-5)})", set()
        case "InstanceNorm2d":
            return f"nn.InstanceNorm2d({p['features']}{_kw(p, 'affine', False)}{_kw(p, 'eps', 1e-5)})", set()
        case "BatchNorm3d":
            return f"nn.BatchNorm3d({p['features']}{_kw(p, 'eps', 1e-5)}{_kw(p, 'momentum', 0.1)})", set()
        case "DyT":
            return f"DyT({p['dim']}{_kw(p, 'init_alpha', 0.5)})", {"DyT"}
        case "AdaLN":
            return f"AdaLN({p['dim']}, {p['cond_dim']}{_kw(p, 'eps', 1e-6)}{_kw(p, 'zero_init', True)})", {"AdaLN"}
        case "LayerNorm2d":
            return f"LayerNorm2d({p['channels']}, eps={literal(p['eps'])})", {"LayerNorm2d"}
        case "FiLM":
            return f"FiLM({p['dim']}, {p['cond_dim']}{_kw(p, 'axis', 'last')})", {"FiLM"}
        case "GRN":
            return f"GRN({p['channels']})", {"GRN"}
        # activation
        case "PReLU":
            return f"nn.PReLU({p['channels']}{_kw(p, 'init', 0.25)})", set()
        case "Swish":
            return f"Swish({p['dim']})", {"Swish"}
        # regularisation
        case "Dropout":
            return f"nn.Dropout({literal(p['p'])})", set()
        case "Dropout2d":
            return f"nn.Dropout2d({literal(p['p'])})", set()
        case "DropPath":
            return f"DropPath({literal(p['p'])})", {"DropPath"}
        # residual
        case "LayerScale":
            return f"LayerScale({p['dim']}{_kw(p, 'init', 1e-5)})", {"LayerScale"}
        case "HyperRead" | "HyperWrite":
            return f"{t}({p['dim']}{_kw(p, 'streams', 4)})", {"Hyper"}
        # tensor
        case "Parameter":
            extra = _kw(p, "init", "normal") + _kw(p, "std", 0.02)
            return f"LearnedTensor({tuple(p['shape'])!r}{extra})", {"LearnedTensor"}
        # graph
        case "GraphConv":
            return f"GraphConv({p['in']}, {p['out']}{_kw(p, 'bias', True)})", {"GraphConv"}
        case "GAT":
            return f"GAT({p['in']}, {p['out']}{_kw(p, 'heads', 4)}{_kw(p, 'concat', True)})", {"GAT"}
        case "GIN":
            return f"GIN({p['in']}, {p['out']}{_kw(p, 'hidden', None)})", {"GIN"}
        # audio
        case "Spectrogram":
            extra = _kw(p, "n_fft", 400) + _kw(p, "hop", 160) + _kw(p, "mels", 80) + _kw(p, "sample_rate", 16000) + _kw(p, "log", True)
            return f"Spectrogram({extra.lstrip(', ')})", {"Spectrogram"}
        # generative
        case "VectorQuantizer":
            return f"VectorQuantizer({p['codes']}, {p['dim']}{_kw(p, 'beta', 0.25)})", {"VectorQuantizer"}
        case "DiffusionForward":
            extra = _kw(p, "steps", 1000) + _kw(p, "schedule", "linear") + _kw(p, "beta_start", 1e-4) + _kw(p, "beta_end", 0.02)
            return f"DiffusionForward({extra.lstrip(', ')})", {"DiffusionForward"}
        case "FlowMatching":
            return f"FlowMatching({(_kw(p, 'time', 'logit_normal') + _kw(p, 't_scale', 1000.0)).lstrip(', ')})", {"FlowMatching"}
        case "FSQ":
            return f"FSQ({p['levels']})", {"FSQ"}
    return None, set()


def forward_expr(t: str, p: dict[str, Any], mod: str, a: dict[str, str], rank: int | None = None, mask_rank: int | None = None,
          outs: list[str] | None = None) -> str:
    """Forward expression. ``a`` maps input port name → variable."""
    x = a.get("in")
    match t:
        # pooling
        case "AttentionPool":
            return f"{mod}({x}{', ' + a['mask'] if a.get('mask') else ''})"
        # regularisation
        case "GaussianNoise":
            return f"{x} + {literal(p['std'])} * torch.randn_like({x}) if self.training else {x}"
        # sequence
        case "FourierMix":
            return f"torch.fft.fft2({x}.float()).real.type_as({x})  # over T and D"
        # pooling
        case "Interpolate":
            align = ", align_corners=False" if p["mode"] in ("linear", "bilinear", "bicubic", "trilinear") else ""
            return f"F.interpolate({x}, size={tuple(p['size'])!r}, mode={p['mode']!r}{align})"
        # attention
        case "Attention":
            extra = "".join(f", {k}={a[k]}" for k in ("bias", "mask", "shared_kv", "v_first") if a.get(k))
            return f"{mod}({x}{extra}{', return_kv=True' if outs and 'kv' in outs else ''})"
        case "CrossAttention":
            return f"{mod}({x}, {a['context']})"
        # memory
        case "NGramMemory":
            return f"{mod}({x}, {a['ids']})"
        # norm
        case "AdaLN":
            return f"{mod}({x}, {a['cond']})"
        case "L2Normalize":
            return f"F.normalize({x}, dim={p['dim']})"
        case "FiLM":
            return f"{mod}({x}, {a['cond']})"
        # activation
        case "GELU":
            return f"F.gelu({x}, approximate='tanh')" if p.get("approximate") == "tanh" else f"F.gelu({x})"
        case "ReLU":
            return f"F.relu({x})"
        case "LeakyReLU":
            return f"F.leaky_relu({x}, {literal(p['negative_slope'])})"
        case "ELU":
            return f"F.elu({x}, alpha={literal(p['alpha'])})"
        case "SELU":
            return f"F.selu({x})"
        case "SiLU":
            return f"F.silu({x})"
        case "Mish":
            return f"F.mish({x})"
        case "Softplus":
            return f"F.softplus({x}, beta={literal(p['beta'])})"
        case "Hardswish":
            return f"F.hardswish({x})"
        case "Tanh":
            return f"torch.tanh({x})"
        case "Sigmoid":
            return f"torch.sigmoid({x})"
        case "Softmax":
            return f"F.softmax({x}, dim={p['dim']})"
        case "LogSoftmax":
            return f"F.log_softmax({x}, dim={p['dim']})"
        case "GLU":
            return f"F.glu({x}, dim={p['dim']})"
        case "KeepTopK":
            return f"{x} * ({x} >= {x}.topk({p['k']}, dim=-1).values[..., -1:])"
        case "ReLU6":
            return f"F.relu6({x})"
        case "HardTanh":
            return f"F.hardtanh({x}, {literal(p['min'])}, {literal(p['max'])})"
        case "Hardsigmoid":
            return f"F.hardsigmoid({x})"
        case "Softsign":
            return f"F.softsign({x})"
        case "GumbelSoftmax":
            return f"F.gumbel_softmax({x}, tau={literal(p['tau'])}, hard={p['hard']}) if self.training else F.one_hot({x}.argmax(-1), {x}.shape[-1]).to({x}.dtype)" if p["hard"] else f"F.gumbel_softmax({x}, tau={literal(p['tau'])}) if self.training else F.softmax({x} / {literal(p['tau'])}, dim=-1)"
        case "SquaredReLU":
            return f"F.relu({x}).square()"
        # residual
        case "HyperWrite":
            return f"{mod}({a['stream']}, {a['branch']})"
        case "HyperExpand":
            return f"torch.stack([{x}] * {p['streams']}, dim=-2)"
        # math
        case "Add":
            return f"{a['a']} + {a['b']}"
        case "Sub":
            return f"{a['a']} - {a['b']}"
        case "Mul":
            return f"{a['a']} * {a['b']}"
        case "MatMul":
            return f"{a['a']} @ {a['b']}"
        case "Scale":
            return f"{x} * {literal(p['factor'])}"
        case "Reduce":
            kd = ", keepdim=True" if p["keepdim"] else ""
            if a.get("mask"):
                m = a["mask"]
                # mask covers the leading dims; broadcast it over the rest
                extra = max(0, (rank or 0) - (mask_rank or 0))
                mm = f"{m}[{', '.join(['...'] + ['None'] * extra)}].to({x}.dtype)" if extra else f"{m}.to({x}.dtype)"
                if p["op"] == "max":
                    return f"{x}.masked_fill({mm} == 0, float('-inf')).amax(dim={p['dim']}{kd})"
                if p["op"] == "sum":
                    return f"({x} * {mm}).sum(dim={p['dim']}{kd})"
                return f"({x} * {mm}).sum(dim={p['dim']}{kd}) / {mm}.sum(dim={p['dim']}{kd}).clamp(min=1)"
            op = {"mean": "mean", "sum": "sum", "max": "amax"}[p["op"]]
            return f"{x}.{op}(dim={p['dim']}{kd})"
        case "MeanPool":
            return f"{x}.mean(dim={p['dim']})"
        case "Math":
            op = p["op"]
            if op == "square":
                return f"{x}.square()"
            if op == "neg":
                return f"-{x}"
            return f"torch.{op}({x})"
        case "Clamp":
            return f"{x}.clamp({'' if p.get('min') is None else 'min=' + literal(p['min'])}{', ' if p.get('min') is not None and p.get('max') is not None else ''}{'' if p.get('max') is None else 'max=' + literal(p['max'])})"
        case "Pow":
            return f"{x}.pow({literal(p['exponent'])})"
        case "AddConst":
            return f"{x} + {literal(p['value'])}"
        case "Div":
            return f"{a['a']} / {a['b']}"
        case "Maximum":
            return f"torch.maximum({a['a']}, {a['b']})"
        case "Minimum":
            return f"torch.minimum({a['a']}, {a['b']})"
        case "Einsum":
            ops = ", ".join(a[k] for k in ("a", "b") if a.get(k))
            return f"torch.einsum({p['equation']!r}, {ops})"
        case "Cumsum":
            return f"{x}.cumsum({p['dim']})"
        case "Compare":
            return f"torch.{p['op']}({a['a']}, {a.get('b') or literal(p['value'])})"
        case "Where":
            return f"torch.where({a['cond']}, {a['a']}, {a['b']})"
        case "VectorNorm":
            return f"torch.linalg.vector_norm({x}, ord={literal(p['ord'])}, dim={p['dim']}{', keepdim=True' if p['keepdim'] else ''})"
        # tensor
        case "Identity":
            return f"{x}"
        case "Concat":
            return f"torch.cat([{a['a']}, {a['b']}], dim={p['dim']})"
        case "Flatten":
            return f"{x}.flatten({p['start_dim']}{'' if p['end_dim'] == -1 else ', ' + str(p['end_dim'])})"
        case "Unflatten":
            return f"{x}.unflatten({p['dim']}, {tuple(p['sizes'])!r})"
        case "Reshape":
            dims = ", ".join(f"{x}.shape[0]" if i == 0 else str(d) for i, d in enumerate(p["shape"]))
            return f"{x}.reshape({dims})"
        case "Transpose":
            return f"{x}.transpose({p['dim0']}, {p['dim1']})"
        case "Permute":
            return f"{x}.permute({', '.join(str(d) for d in p['dims'])})"
        case "Select":
            return f"{x}.select({p['dim']}, {p['index']})"
        case "Slice":
            d = p["dim"] % rank if rank and isinstance(p["dim"], int) else p["dim"]
            end = "" if p.get("end") is None else p["end"]
            if isinstance(d, int):
                start = p["start"] or ""
                index = ", ".join([":"] * d + [f"{start}:{end}"])
                return f"{x}[{index}]"
            return f"{x}.narrow({d}, {p['start']}, {x}.shape[{d}] - {p['start']})"
        case "Unsqueeze":
            return f"{x}.unsqueeze({p['dim']})"
        case "Chunk":
            return f"{x}.chunk(2, dim={p['dim']})"
        case "Parameter":
            return f"{mod}()"
        case "Stack":
            return f"torch.stack([{a['a']}, {a['b']}], dim={p['dim']})"
        case "Squeeze":
            return f"{x}.squeeze({p['dim']})"
        case "Pad":
            extra = (f", mode={p['mode']!r}" if p["mode"] != "constant" else "") + (f", value={literal(p['value'])}" if p["mode"] == "constant" and p["value"] else "")
            return f"F.pad({x}, {tuple(p['pad'])!r}{extra})"
        case "Repeat":
            return f"{x}.repeat({', '.join(str(r) for r in p['repeats'])})"
        case "TopK":
            return f"torch.topk({x}, {p['k']}, dim={p['dim']})"
        case "ArgMax":
            return f"{x}.argmax(dim={p['dim']}{', keepdim=True' if p['keepdim'] else ''})"
        case "OneHot":
            return f"F.one_hot({x}.long(), {p['classes']}).float()"
        case "Cast":
            dt = {"f32": "torch.float32", "f16": "torch.float16", "bf16": "torch.bfloat16", "i64": "torch.long", "i32": "torch.int32"}[p["dtype"]]
            return f"{x}.to({dt})"
        case "StopGradient":
            return f"{x}.detach()"
        case "Gather":
            return f"{x}.gather(1, {a['index']}[..., None].expand(-1, -1, {x}.shape[-1]))"
        case "Roll":
            return f"{x}.roll({p['shift']}, dims={p['dim']})"
        case "Flip":
            return f"{x}.flip({p['dim']})"
        # graph
        case "GraphConv" | "GAT" | "GIN":
            return f"{mod}({a['x']}, {a['adj']})"
        case "GraphPool":
            return f"{x}.amax(dim=1)" if p["op"] == "max" else f"{x}.{p['op']}(dim=1)"
        # generative
        case "Reparameterize":
            return f"({a['mu']} + torch.randn_like({a['mu']}) * torch.exp(0.5 * {a['logvar']})) if self.training else {a['mu']}"
    if x and module_ctor(t, p)[0]:
        return f"{mod}({x})"
    raise NotImplementedError(t)


# losses too long for one line call a generated function
LOSS_BLOCKS = {"PreferenceLoss": "preference_loss", "VICReg": "vicreg_loss"}


def loss_expr(t: str, p: dict[str, Any], a: dict[str, str]) -> str:
    match t:
        case "CrossEntropy":
            ls = f", label_smoothing={literal(p['label_smoothing'])}" if p["label_smoothing"] else ""
            ls += f", ignore_index={p['ignore_index']}" if p.get("ignore_index", -100) != -100 else ""
            k = p.get("shift", 0)  # multi-token prediction: logits at t predict the target at t + k
            lg = f"{a['logits']}[:, :-{k}]" if k else a["logits"]
            tg = f"{a['target']}[:, {k}:]" if k else a["target"]
            ce = f"F.cross_entropy({lg}.flatten(0, -2).float(), {tg}.flatten(){ls})"
            if not p.get("z_loss"):
                return ce
            # z-loss on the positions that have a target, like the cross-entropy itself
            keep = f"{tg}.flatten() != {p.get('ignore_index', -100)}"
            return f"{ce} + {literal(p['z_loss'])} * {lg}.flatten(0, -2).float().logsumexp(-1)[{keep}].pow(2).mean()"
        case "CTC":
            lg, tg = a["logits"], a["target"]
            lens = f"torch.full(({lg}.shape[0],), {lg}.shape[1], dtype=torch.long, device={lg}.device)"
            return (f"F.ctc_loss({lg}.float().log_softmax(-1).transpose(0, 1), {tg}.clamp(min=0), {lens}, ({tg} != {p['pad']}).sum(1), "
                    f"blank={p['blank']}, zero_infinity=True)")
        case "PreferenceLoss":
            ref = f", {a['ref']}" if a.get("ref") else ""
            return (f"preference_loss({a['logits']}, {a['target']}{ref}, method={p['method']!r}, beta={literal(p['beta'])}, "
                    f"gamma={literal(p['gamma'])}, ignore_index={p['ignore_index']})")
        case "MSE":
            return f"F.mse_loss({a['pred']}.float(), {a['target']}.float())"
        case "BCEWithLogits":
            return f"F.binary_cross_entropy_with_logits({a['pred']}.float(), {a['target']}.float())"
        case "L1":
            return f"F.l1_loss({a['pred']}.float(), {a['target']}.float())"
        case "Huber":
            return f"F.huber_loss({a['pred']}.float(), {a['target']}.float(), delta={literal(p['delta'])})"
        case "NLL":
            return f"F.nll_loss({a['log_probs']}.flatten(0, -2).float(), {a['target']}.flatten())"
        case "KLDiv":
            return f"F.kl_div({a['log_probs']}.float(), {a['target_probs']}.float(), reduction='batchmean')"
        case "Contrastive":
            cands = f"torch.cat([{a['b']}, {a['negatives']}]).float()" if a.get("negatives") else f"{a['b']}.float()"
            logits = f"{literal(p['scale'])} * {a['a']}.float() @ {cands}.T"
            labels = f"torch.arange({a['a']}.shape[0], device={a['a']}.device)"
            if p["symmetric"]:
                return f"(F.cross_entropy({logits}, {labels}) + F.cross_entropy(({logits}).T, {labels})) / 2"
            return f"F.cross_entropy({logits}, {labels})"
        case "Triplet":
            return f"F.triplet_margin_loss({a['anchor']}.float(), {a['positive']}.float(), {a['negative']}.float(), margin={literal(p['margin'])})"
        case "KLGaussian":
            return f"(-0.5 * (1 + {a['logvar']} - {a['mu']}.pow(2) - {a['logvar']}.exp()).sum(-1)).mean()"
        case "AuxLoss":
            return f"{a['in']}.float().mean()"
        case "Focal":
            ce = f"F.cross_entropy({a['logits']}.flatten(0, -2).float(), {a['target']}.flatten(), reduction='none')"
            return f"((1 - torch.exp(-{ce})) ** {literal(p['gamma'])} * {ce}).mean()"
        case "Dice":
            pr, tg, sm = f"torch.sigmoid({a['pred']}.float()).flatten(1)", f"{a['target']}.float().flatten(1)", literal(p["smooth"])
            return f"(1 - (2 * ({pr} * {tg}).sum(1) + {sm}) / ({pr}.sum(1) + {tg}.sum(1) + {sm})).mean()"
        case "GaussianNLL":
            return f"F.gaussian_nll_loss({a['mean']}.float(), {a['target']}.float(), {a['var']}.float())"
        case "CosineEmbedding":
            return f"(1 - F.cosine_similarity({a['a']}.float(), {a['b']}.float(), dim=-1)).mean()"
        case "Distillation":
            T = literal(p["temperature"])
            soft = [f"{a[k]}.flatten(0, -2).float() / {T}" for k in ("student", "teacher")]
            return f"{T} ** 2 * F.kl_div(F.log_softmax({soft[0]}, -1), F.softmax({soft[1]}, -1).detach(), reduction='batchmean')"
        case "SigmoidContrastive":
            logits = f"({literal(p['scale'])} * {a['a']}.float() @ {a['b']}.float().T + {literal(p['bias'])})"
            return f"-F.logsigmoid((2 * torch.eye({a['a']}.shape[0], device={a['a']}.device) - 1) * {logits}).sum(-1).mean()"
        case "VICReg":
            return f"vicreg_loss({a['a']}, {a['b']}, sim={literal(p['sim'])}, std={literal(p['std'])}, cov={literal(p['cov'])})"
    raise NotImplementedError(t)
