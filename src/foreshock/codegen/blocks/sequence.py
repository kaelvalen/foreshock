"""Generated classes: sequence."""

MAMBA = '''
class Mamba(nn.Module):
    """Selective state-space mixer (Mamba-1), with a plain sequential scan."""

    def __init__(self, dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank: int | None = None):
        super().__init__()
        e = expand * dim
        self.dt_rank = dt_rank or math.ceil(dim / 16)
        self.d_state = d_state
        self.in_proj = nn.Linear(dim, 2 * e, bias=False)
        self.conv1d = nn.Conv1d(e, e, d_conv, groups=e, padding=d_conv - 1)
        self.x_proj = nn.Linear(e, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, e)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(e, 1))
        self.D = nn.Parameter(torch.ones(e))
        self.out_proj = nn.Linear(e, dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # B × T × E
        A = -torch.exp(self.A_log.float())  # E × N
        y = self._scan(dt.float(), A, Bm.float(), Cm.float(), u.float()).to(x.dtype) + u * self.D
        return self.out_proj(y * F.silu(z))

    @staticmethod
    def _scan(dt, A, Bm, Cm, u, chunk: int = 64):
        """h_t = exp(dt_t·A)·h_{t-1} + dt_t·B_t·u_t,  y_t = C_t·h_t.

        The exponentials and products are computed for a chunk of steps at once; only the
        recurrence itself runs step by step (a fused CUDA kernel would remove that loop too).
        """
        B, T, E = u.shape
        h = torch.zeros(B, E, A.shape[1], device=u.device, dtype=u.dtype)
        ys = []
        for c0 in range(0, T, chunk):
            sl = slice(c0, min(T, c0 + chunk))
            dA = torch.exp(dt[:, sl, :, None] * A)  # B × L × E × N
            dBu = dt[:, sl, :, None] * Bm[:, sl, None, :] * u[:, sl, :, None]
            hs = []
            for t in range(dA.shape[1]):
                h = dA[:, t] * h + dBu[:, t]
                hs.append(h)
            ys.append((torch.stack(hs, 1) * Cm[:, sl, None, :]).sum(-1))
        return torch.cat(ys, dim=1)
'''

RECURRENT = '''
class Recurrent(nn.Module):
    """LSTM / GRU / RNN, batch-first. Returns (every step, final step of the last layer)."""

    def __init__(self, kind: str, input: int, hidden: int, layers: int = 1, bidirectional: bool = False,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        cls = {"LSTM": nn.LSTM, "GRU": nn.GRU, "RNN": nn.RNN}[kind]
        self.dirs = 2 if bidirectional else 1
        self.rnn = cls(input, hidden, layers, bias=bias, batch_first=True, dropout=dropout, bidirectional=bidirectional)

    def forward(self, x):
        out, h = self.rnn(x)
        h = h[0] if isinstance(h, tuple) else h  # LSTM returns (h, c)
        last = h[-self.dirs:].transpose(0, 1).reshape(x.shape[0], -1)
        return out, last
'''

SHORT_CONV = '''
class ShortConv(nn.Conv1d):
    """Causal depthwise convolution over time on B×T×D: each channel sees itself and the kernel - 1 tokens before."""

    def __init__(self, dim: int, kernel: int = 4, act: str = "none", bias: bool = False):
        super().__init__(dim, dim, kernel, groups=dim, padding=kernel - 1, bias=bias)
        self.act = act

    def forward(self, x):
        y = super().forward(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        return F.silu(y) if self.act == "silu" else y
'''

GATED_DELTANET = '''
class GatedDeltaNet(nn.Module):
    """Gated delta rule (Yang et al. 2025), per head a hd×hd state S read by the query:

        S_t = α_t ⊙ S_{t-1} + β_t · k_t (v_t − α_t ⊙ S_{t-1} · k_t)ᵀ,   o_t = S_tᵀ q_t

    α_t forgets (one per head, or per key channel for Kimi Delta Attention), β_t sets how far the
    stored value for k_t moves toward v_t. q and k are L2-normalised; the output is RMS-normed and
    gated by silu(x·W_g). Causal.

    kv_cache, when set: stores (S, conv_state) per (id(self), step_key) slot for exact incremental
    decoding. Uses fla.ops.gated_delta_rule.chunk_gated_delta_rule on CUDA when installed.
    """

    kv_cache = None
    _fla_warned = False

    def __init__(self, dim: int, heads: int = 4, head_dim: int | None = None, conv: int = 4, decay: str = "head"):
        super().__init__()
        self.heads, self.head_dim, self.conv_k, self.decay_mode = heads, head_dim or dim // heads, conv, decay
        inner = heads * self.head_dim
        n_decay = heads if decay == "head" else inner
        self.q_proj = nn.Linear(dim, inner, bias=False)
        self.k_proj = nn.Linear(dim, inner, bias=False)
        self.v_proj = nn.Linear(dim, inner, bias=False)
        self.a_proj = nn.Linear(dim, n_decay, bias=False)
        self.b_proj = nn.Linear(dim, heads, bias=False)
        self.g_proj = nn.Linear(dim, inner, bias=False)
        self.o_proj = nn.Linear(inner, dim, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(n_decay).uniform_(1e-3, 0.1))))  # softplus⁻¹
        self.conv = nn.Conv1d(3 * inner, 3 * inner, conv, groups=3 * inner, padding=conv - 1, bias=False)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

    @staticmethod
    def _scan_chunk(S, q, k, v, decay, beta):
        out = []
        for t in range(q.shape[1]):
            S = S * decay[:, t]
            kt = k[:, t]
            err = v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S)
            S = S + torch.einsum("bhk,bhv->bhkv", kt, beta[:, t, :, None] * err)
            out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
        return torch.stack(out, 1), S

    def forward(self, x):
        B, T, _ = x.shape
        H, hd = self.heads, self.head_dim
        cache = self.kv_cache
        state = cache.setdefault("state", {}) if cache is not None else None
        slot = (id(self), cache.get("step_key")) if cache is not None else None
        prev_S, prev_conv = state.get(slot, (None, None)) if state is not None else (None, None)

        qkv_raw = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], -1)
        if self.conv_k > 1 and prev_conv is not None:
            pad_len = (self.conv_k - 1) - prev_conv.shape[1]
            parts = ([qkv_raw.new_zeros(B, pad_len, qkv_raw.shape[-1])] if pad_len > 0 else []) + [prev_conv, qkv_raw]
            qkv_in = torch.cat(parts, 1)
            qkv_conv = F.conv1d(qkv_in.transpose(1, 2), self.conv.weight, self.conv.bias, groups=self.conv.groups).transpose(1, 2)
            next_conv = qkv_in[:, -(self.conv_k - 1) :].detach()
        else:
            qkv_conv = self.conv(qkv_raw.transpose(1, 2))[..., :T].transpose(1, 2)
            next_conv = qkv_raw[:, -(self.conv_k - 1) :].detach() if self.conv_k > 1 else None
        qkv = F.silu(qkv_conv)
        q, k, v = (t.reshape(B, T, H, hd).float() for t in qkv.chunk(3, -1))
        q, k = F.normalize(q, dim=-1) * hd**-0.5, F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.b_proj(x)).float()
        a = (self.a_proj(x) + self.dt_bias).float()  # B×T×H, or B×T×H·hd per key channel
        log_decay = -self.A_log.exp().repeat_interleave(a.shape[-1] // H) * F.softplus(a)

        y = None
        if x.is_cuda and cache is None and T > 1 and self.decay_mode == "head":
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule

                dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                y, _ = chunk_gated_delta_rule(q.to(dt), k.to(dt), v.to(dt), g=log_decay, beta=beta, scale=1.0, output_final_state=False)
            except Exception as e:
                if not type(self)._fla_warned:
                    import warnings

                    type(self)._fla_warned = True
                    warnings.warn(
                        f"GatedDeltaNet: fla fast path unavailable ({type(e).__name__}: {e}); falling back to PyTorch scan",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                y = None

        if y is None:
            decay = log_decay.exp().view(B, T, H, -1, 1)  # broadcasts over hd keys (or is one per key)
            S = prev_S if prev_S is not None else x.new_zeros(B, H, hd, hd, dtype=torch.float32)
            chunk = 16
            if self.training and torch.is_grad_enabled() and not x.is_meta and T > chunk:
                from torch.utils.checkpoint import checkpoint

                ys = []
                for c0 in range(0, T, chunk):
                    sl = slice(c0, min(T, c0 + chunk))
                    yc, S = checkpoint(self._scan_chunk, S, q[:, sl], k[:, sl], v[:, sl], decay[:, sl], beta[:, sl], use_reentrant=False)
                    ys.append(yc)
                y = torch.cat(ys, 1)
            else:
                y, S = self._scan_chunk(S, q, k, v, decay, beta)
            if state is not None:
                state[slot] = (S.detach(), next_conv)

        o = self.o_norm(y.to(x.dtype)) * F.silu(self.g_proj(x)).view(B, T, H, hd)
        return self.o_proj(o.reshape(B, T, H * hd))
'''

RGLRU = '''
class RGLRU(nn.Module):
    """Real-gated linear recurrent unit (Griffin): h_t = a_t·h_{t-1} + sqrt(1 - a_t²)·g_t·x_t, per channel, 0 < a_t < 1."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate_a = nn.Linear(dim, dim)
        self.gate_x = nn.Linear(dim, dim)
        # with the gate open, a starts between 0.9 and 0.999: memories of 10 to 1000 tokens
        a = torch.empty(dim).uniform_(0.9**2, 0.999**2).sqrt()
        self.decay = nn.Parameter(torch.log(torch.expm1(-a.log() / 8)))

    def forward(self, x):
        log_a = -8 * F.softplus(self.decay) * torch.sigmoid(self.gate_a(x)).float()
        u = torch.sigmoid(self.gate_x(x)) * x * torch.sqrt(-torch.expm1(2 * log_a))
        a, h, out = log_a.exp(), torch.zeros_like(u[:, 0]), []
        # shortcut: a step per token, O(T) Python iterations; use an associative scan for long sequences
        for t in range(x.shape[1]):
            h = a[:, t] * h + u[:, t]
            out.append(h)
        return torch.stack(out, 1).type_as(x)
'''

TOKEN_SHIFT = '''
class TokenShift(nn.Module):
    """Each channel is a learned mix of this token and the one before it (zero before the first)."""

    def __init__(self, dim: int):
        super().__init__()
        self.mix = nn.Parameter(torch.linspace(0, 1, dim))

    def forward(self, x):
        before = F.pad(x, (0, 0, 1, -1))
        return before + self.mix.to(x.dtype) * (x - before)
'''

BLOCKS = {
    "Mamba": MAMBA,
    "Recurrent": RECURRENT,
    "ShortConv": SHORT_CONV,
    "GatedDeltaNet": GATED_DELTANET,
    "RGLRU": RGLRU,
    "TokenShift": TOKEN_SHIFT,
}
