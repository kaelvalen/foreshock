"""Generated classes: layers."""

MOE = '''
class MoE(nn.Module):
    """SwiGLU experts behind a learned router.

    softmax: weights = softmax over the top-k logits, applied to the experts' outputs (Mixtral).
    sigmoid: weight = sigmoid(logit), applied to the expert's input (Llama 4).
    shared_hidden > 0 adds an always-on shared expert.
    balance="bias": auxiliary-loss-free balancing (DeepSeek-V3); a per-expert bias, a buffer, shifts
    which experts are picked (not their weights) and moves by 0.001 toward even load every training step.
    """

    def __init__(self, dim: int, hidden: int, num_experts: int, top_k: int = 2, router: str = "softmax", shared_hidden: int = 0,
                 balance: str = "none"):
        super().__init__()
        self.num_experts, self.top_k, self.mode = num_experts, top_k, router
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = Experts(num_experts, dim, hidden)
        self.shared_expert = GatedMLP(dim, shared_hidden, dim) if shared_hidden else None
        self.register_buffer("balance_bias", torch.zeros(num_experts) if balance == "bias" else None)

    def forward(self, x):
        shape = x.shape
        h = x.reshape(-1, shape[-1])
        logits = self.router(h)
        if self.balance_bias is None:
            top_val, top_idx = logits.topk(self.top_k, dim=-1)
        else:
            top_idx = (logits + self.balance_bias).topk(self.top_k, dim=-1).indices
            top_val = logits.gather(1, top_idx)
            if self.training and not h.is_meta:
                with torch.no_grad():
                    load = torch.bincount(top_idx.flatten(), minlength=self.num_experts).float()
                    self.balance_bias += 0.001 * torch.sign(load.mean() - load)
        if self.mode == "softmax":
            w = torch.softmax(top_val.float(), dim=-1).to(h.dtype)
        else:
            w = torch.sigmoid(top_val.float()).to(h.dtype)
        gates = torch.zeros_like(logits, dtype=w.dtype).scatter(1, top_idx, w).t()  # E × N (router logits are bf16 under autocast)
        out = self.shared_expert(h) if self.shared_expert is not None else torch.zeros_like(h)
        if h.is_meta:  # shape-only run: every expert on every token
            if self.mode == "softmax":
                y = (self.experts.all(h.expand(self.num_experts, -1, -1)) * gates.unsqueeze(-1)).sum(0)
            else:
                y = self.experts.all(h.unsqueeze(0) * gates.unsqueeze(-1)).sum(0)
            return (out + y).view(shape)
        for e in range(self.num_experts):  # each expert runs only on its own tokens
            idx = torch.nonzero(gates[e] > 0, as_tuple=True)[0]
            if not idx.numel():
                continue
            g = gates[e, idx, None]
            y = self.experts.one(e, h[idx] * g) if self.mode == "sigmoid" else self.experts.one(e, h[idx]) * g
            out = out.index_add(0, idx, y.to(out.dtype))
        return out.view(shape)


class Experts(nn.Module):
    """All experts' SwiGLU weights stacked: gate_up_proj E×D×2H, down_proj E×H×D."""

    def __init__(self, num_experts: int, dim: int, hidden: int):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, dim, 2 * hidden) * dim**-0.5)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, dim) * hidden**-0.5)

    def one(self, e: int, x):
        gate, up = (x @ self.gate_up_proj[e]).chunk(2, dim=-1)
        return (F.silu(gate) * up) @ self.down_proj[e]

    def all(self, x):  # x: E × N × D
        gate, up = torch.bmm(x, self.gate_up_proj).chunk(2, dim=-1)
        return torch.bmm(F.silu(gate) * up, self.down_proj)
'''

MLP = '''
class MLP(nn.Module):
    """fc2(act(fc1(x)))."""

    def __init__(self, dim: int, hidden: int, out: int, act: str = "gelu", dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = {"gelu": nn.GELU(), "gelu_tanh": nn.GELU(approximate="tanh"), "relu": nn.ReLU(), "silu": nn.SiLU(), "tanh": nn.Tanh()}[act]
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, out)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))
'''

GATED_MLP = '''
class GatedMLP(nn.Module):
    """down(act(gate(x)) · up(x)) — SwiGLU with act=silu."""

    def __init__(self, dim: int, hidden: int, out: int, act: str = "silu", bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=bias)
        self.up_proj = nn.Linear(dim, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, out, bias=bias)
        self.act = {"silu": F.silu, "gelu": F.gelu}[act]

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
'''

SQUEEZE_EXCITE = '''
class SqueezeExcite(nn.Module):
    """Channel gate: average over the spatial dims, bottleneck MLP, sigmoid, rescale channels."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        s = x.mean(dim=tuple(range(2, x.ndim)))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s.view(*s.shape, *([1] * (x.ndim - 2)))
'''

BIT_LINEAR = '''
class BitLinear(nn.Linear):
    """BitNet b1.58: weights rounded to {−1, 0, +1} times their mean magnitude, activations to int8 per
    token, both through a straight-through estimator so the full-precision weights still train."""

    def forward(self, x):
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-5)
        wq = w + ((w / scale).round().clamp(-1, 1) * scale - w).detach()
        xs = 127 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
        xq = x + ((x * xs).round().clamp(-128, 127) / xs - x).detach()
        return F.linear(xq, wq, self.bias)
'''

KANLINEAR = '''
class KANLinear(nn.Module):
    """Kolmogorov-Arnold layer: a learned 1-D function per input-output pair, w·silu(x) + Σ c_g·exp(-((x - center_g) / h)²)."""

    def __init__(self, dim_in: int, dim_out: int, grid: int = 8, span: float = 2.0):
        super().__init__()
        self.base = nn.Parameter(torch.empty(dim_out, dim_in))
        self.coef = nn.Parameter(torch.randn(dim_in, grid, dim_out) * 0.1 / math.sqrt(dim_in))
        nn.init.kaiming_uniform_(self.base, a=math.sqrt(5))
        self.width = 2 * span / (grid - 1)
        self.register_buffer("centers", torch.linspace(-span, span, grid), persistent=False)

    def forward(self, x):
        bumps = torch.exp(-(((x[..., None] - self.centers) / self.width) ** 2))
        return F.linear(F.silu(x), self.base) + torch.einsum("...ig,igo->...o", bumps, self.coef.to(bumps.dtype))
'''

ECA = '''
class ECA(nn.Module):
    """Efficient channel attention: a sigmoid gate per channel from a 1-D convolution over the channel means."""

    def __init__(self, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, x):
        gate = torch.sigmoid(self.conv(x.mean((2, 3))[:, None])[:, 0])
        return x * gate[..., None, None]
'''

BLOCKS = {
    "MoE": MOE,
    "MLP": MLP,
    "GatedMLP": GATED_MLP,
    "SqueezeExcite": SQUEEZE_EXCITE,
    "BitLinear": BIT_LINEAR,
    "KANLinear": KANLINEAR,
    "ECA": ECA,
}
