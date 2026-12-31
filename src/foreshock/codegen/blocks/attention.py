"""Generated classes: attention."""

CROSS_ATTENTION = '''
class CrossAttention(nn.Module):
    """Queries from x (B×T×D), keys and values from context (B×S×Dc)."""

    def __init__(self, dim: int, heads: int, context_dim: int | None = None, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        cdim = context_dim or dim
        self.heads, self.dropout = heads, dropout
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(cdim, dim, bias=bias)
        self.v_proj = nn.Linear(cdim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x, context):
        B, T, D = x.shape
        S = context.shape[1]
        q = self.q_proj(x).view(B, T, self.heads, -1).transpose(1, 2)
        k = self.k_proj(context).view(B, S, self.heads, -1).transpose(1, 2)
        v = self.v_proj(context).view(B, S, self.heads, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, D))
'''

ATTENTION = '''
class Attention(nn.Module):
    """Multi-head self-attention over B×T×D.

    Grouped-query when kv_heads < heads; RoPE (rotate-half, optionally on the first rotary_dim
    dims only) or none; per-head QK-norm ("rms" learned, "l2" plain); chunked local attention;
    optional additive bias heads×T×T; a sigmoid output gate (Qiu et al. 2025); learned sinks.

    shared_kv: keys and values from another layer (cross-layer KV sharing, own_kv=False skips the
    projections). v_first: an earlier layer's kv whose values are averaged in (value residual).
    return_kv: also return the keys and values used, B×2×kv_heads×T×head_dim.

    kv_cache, when set (Try it sets it): {"state": {}, "pos": 0} shared by every cached module.
    Each call appends its keys and values under slot (id(self), cache.get("step_key")); tied loops
    set step_key per repeat so slots stay aligned; pos is how many tokens came before x.
    """

    kv_cache = None

    def __init__(self, dim: int, heads: int, kv_heads: int | None = None, causal: bool = False, dropout: float = 0.0,
                 bias: bool = True, o_bias: bool = True, rope: bool = False, rope_theta: float = 10000.0,
                 rope_scaling: dict | None = None, qk_norm: str = "none", chunk: int = 0, nope_temp: bool = False,
                 softcap: float = 0.0, head_dim: int | None = None, rotary_dim: int | None = None, gate: str = "none",
                 sinks: bool = False, own_kv: bool = True):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads or heads
        self.head_dim = head_dim or (dim // heads)
        self.rotary_dim = rotary_dim or self.head_dim
        self.causal, self.dropout, self.rope, self.qk_norm = causal, dropout, rope, qk_norm
        self.chunk, self.nope_temp, self.softcap, self.gate = chunk, nope_temp, softcap, gate
        self.q_proj = nn.Linear(dim, self.heads * self.head_dim, bias=bias)
        if own_kv:
            self.k_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
            self.v_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, dim, bias=o_bias)
        if qk_norm == "rms":
            self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
            if own_kv:
                self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        if gate != "none":
            self.g_proj = nn.Linear(dim, self.heads * (1 if gate == "head" else self.head_dim), bias=False)
        self.sinks = nn.Parameter(torch.zeros(self.heads)) if sinks else None
        if rope:
            rd = self.rotary_dim
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
            self.register_buffer("inv_freq", self._scaled(inv_freq, rope_scaling or {}), persistent=False)

    @staticmethod
    def _scaled(inv_freq, cfg: dict):
        """RoPE frequency scaling: "linear" divides all frequencies, "llama3" only the low ones (smoothly)."""
        kind = cfg.get("type") or cfg.get("rope_type")
        if kind == "linear":
            return inv_freq / cfg["factor"]
        if kind != "llama3":
            return inv_freq
        factor, low, high = cfg["factor"], cfg.get("low_freq_factor", 1.0), cfg.get("high_freq_factor", 4.0)
        old = cfg.get("original_max_position_embeddings", 8192)
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > old / low, inv_freq / factor, inv_freq)
        smooth = (old / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= old / high) & (wavelen <= old / low)
        return torch.where(medium, smoothed, scaled)

    def _rotate(self, x, cos, sin):
        r = self.rotary_dim
        x, rest = x[..., :r], x[..., r:]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x * cos + torch.cat([-x2, x1], dim=-1) * sin, rest], dim=-1)

    def forward(self, x, bias=None, mask=None, shared_kv=None, v_first=None, return_kv=False):
        B, T, _ = x.shape
        own = shared_kv is None
        q = self.q_proj(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if own:
            k = self.k_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        else:  # another layer's keys and values, already normalised and rotated
            k, v = shared_kv.unbind(1)
        if self.qk_norm == "rms":
            q = self.q_norm(q)
            k = self.k_norm(k) if own else k
        cache = self.kv_cache
        past = cache["pos"] if cache is not None else 0
        if self.rope:
            angles = torch.outer(torch.arange(past, past + T, device=x.device, dtype=torch.float32), self.inv_freq)
            angles = torch.cat([angles, angles], dim=-1)
            cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
            q = self._rotate(q, cos, sin)
            k = self._rotate(k, cos, sin) if own else k
        if self.qk_norm == "l2":
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) if own else k
        if self.nope_temp and not self.rope:  # Llama 4: sharpen attention far into long contexts
            pos = torch.arange(past, past + T, device=x.device, dtype=torch.float32)
            q = q * (torch.log(torch.floor((pos + 1) / 8192) + 1) * 0.1 + 1).view(1, 1, T, 1).to(q.dtype)
        if cache is not None and own:
            state = cache.setdefault("state", {})
            slot = (id(self), cache.get("step_key"))
            prev = state.get(slot)
            if prev is not None:
                k, v = torch.cat([prev[0], k], 2), torch.cat([prev[1], v], 2)
            state[slot] = (k, v)
        if v_first is not None:  # value residual: half this layer's values, half the first layer's
            v = 0.5 * (v + v_first[:, 1])
        kv = torch.stack([k, v], 1) if return_kv else None
        if self.kv_heads != self.heads:
            k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
            v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        S = k.shape[2]
        attn_mask = None
        if bias is not None or mask is not None or (self.chunk and S > self.chunk):
            q_pos = past + torch.arange(T, device=x.device)
            k_pos = torch.arange(S, device=x.device)
            allowed = torch.ones(T, S, dtype=torch.bool, device=x.device)
            if self.causal:
                allowed &= q_pos[:, None] >= k_pos[None, :]
            if self.chunk:
                allowed &= (q_pos[:, None] // self.chunk) == (k_pos[None, :] // self.chunk)
            attn_mask = torch.zeros(T, S, dtype=q.dtype, device=x.device).masked_fill(~allowed, float("-inf"))
            if bias is not None:
                attn_mask = attn_mask + bias.to(q.dtype)
            if mask is not None:  # padding keys are never attended to
                attn_mask = attn_mask + torch.zeros(B, 1, 1, S, dtype=q.dtype, device=x.device).masked_fill(mask[:, None, None, :] == 0, float("-inf"))
        causal = self.causal and attn_mask is None
        if causal and past:  # new queries after cached keys: query t sees keys up to past + t
            causal = False
            if T > 1:
                later = torch.arange(S, device=x.device)[None, :] > (past + torch.arange(T, device=x.device))[:, None]
                attn_mask = torch.zeros(T, S, dtype=q.dtype, device=x.device).masked_fill(later, float("-inf"))
        if self.sinks is not None:  # a zero key and value up front whose logit is the learned sink
            if attn_mask is None:
                attn_mask = torch.zeros(T, S, dtype=q.dtype, device=x.device)
                if causal:
                    attn_mask = attn_mask.masked_fill(torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1), float("-inf"))
                causal = False
            attn_mask = torch.cat([self.sinks.to(q.dtype).view(1, -1, 1, 1).expand(B, -1, T, 1), attn_mask.expand(B, self.heads, T, S)], -1)
            k, v = F.pad(k, (0, 0, 1, 0)), F.pad(v, (0, 0, 1, 0))
        if self.softcap:  # capped logits: SDPA cannot apply tanh, so attention is written out
            s = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
            s = self.softcap * torch.tanh(s / self.softcap)
            if attn_mask is not None:
                s = s + attn_mask
            elif causal:
                s = s.masked_fill(torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1), float("-inf"))
            y = F.dropout(s.softmax(-1), self.dropout, self.training) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal,
                                               dropout_p=self.dropout if self.training else 0.0)
        if self.gate != "none":  # sigmoid gate per head (or per channel) on the attention output
            y = y * torch.sigmoid(self.g_proj(x)).view(B, T, self.heads, -1).transpose(1, 2)
        out = self.o_proj(y.transpose(1, 2).reshape(B, T, self.heads * self.head_dim))
        return (out, kv) if return_kv else out
'''

ALIBI = '''
class ALiBi(nn.Module):
    """Attention with linear biases (Press et al.): −slope_h · |i − j| per head, → heads×T×T."""

    def __init__(self, heads: int, causal: bool = True):
        super().__init__()
        self.causal = causal
        n = 2 ** math.floor(math.log2(heads))
        slopes = [2 ** (-8 * (i + 1) / n) for i in range(n)]
        if n < heads:  # non-power-of-two: interleave the next power's slopes
            extra = [2 ** (-4 * (2 * i + 1) / n) for i in range(heads - n)]
            slopes += extra
        self.register_buffer("slopes", torch.tensor(slopes).view(heads, 1, 1), persistent=False)

    def forward(self, x):
        T = x.shape[1]
        i = torch.arange(T, device=x.device)
        dist = (i[None, :] - i[:, None]).abs().float()
        bias = -self.slopes * dist
        if self.causal:
            bias = bias.masked_fill(i[None, :] > i[:, None], float("-inf"))
        return bias
'''

SLIDING_WINDOW = '''
class SlidingWindowBias(nn.Module):
    """0 inside the window, −inf outside: each query sees at most `window` keys around it."""

    def __init__(self, heads: int, window: int, causal: bool = True):
        super().__init__()
        self.heads, self.window, self.causal = heads, window, causal

    def forward(self, x):
        T = x.shape[1]
        i = torch.arange(T, device=x.device)
        d = i[:, None] - i[None, :]
        allowed = (d < self.window) & ((d >= 0) if self.causal else (d > -self.window))
        bias = torch.zeros(T, T, device=x.device).masked_fill(~allowed, float("-inf"))
        return bias.expand(self.heads, T, T)
'''

LINEAR_ATTENTION = '''
class LinearAttention(nn.Module):
    """Kernelised attention (Katharopoulos et al.): φ(q)·(φ(k)ᵀv) with φ = elu + 1, linear in T."""

    def __init__(self, dim: int, heads: int = 8, causal: bool = False):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, D = x.shape
        h = lambda t: t.view(B, T, self.heads, D // self.heads).transpose(1, 2)  # noqa: E731
        q, k, v = F.elu(h(self.q_proj(x))) + 1, F.elu(h(self.k_proj(x))) + 1, h(self.v_proj(x))
        if self.causal:
            kv = torch.einsum("bhtd,bhte->bhtde", k, v).cumsum(2)
            num = torch.einsum("bhtd,bhtde->bhte", q, kv)
            den = torch.einsum("bhtd,bhtd->bht", q, k.cumsum(2)).unsqueeze(-1)
        else:
            num = q @ (k.transpose(-2, -1) @ v)
            den = (q @ k.sum(2, keepdim=True).transpose(-2, -1))
        y = num / (den + 1e-6)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, D))
'''

MLA = '''
class MLAttention(nn.Module):
    """Multi-head latent attention (DeepSeek-V2). Keys and values are decompressed from a latent of
    kv_lora_rank per token; position goes through a separate RoPE part shared by all heads.
    Names follow the Hugging Face DeepSeek checkpoints (RoPE here is rotate-half)."""

    def __init__(self, dim: int, heads: int = 8, q_lora_rank: int = 0, kv_lora_rank: int = 64, qk_nope_dim: int = 32,
                 qk_rope_dim: int = 16, v_head_dim: int = 32, rope_theta: float = 10000.0, causal: bool = False):
        super().__init__()
        self.heads, self.nope, self.rope, self.v_dim, self.kv_rank, self.causal = heads, qk_nope_dim, qk_rope_dim, v_head_dim, kv_lora_rank, causal
        qk = qk_nope_dim + qk_rope_dim
        if q_lora_rank:
            self.q_a_proj = nn.Linear(dim, q_lora_rank, bias=False)
            self.q_a_layernorm = nn.RMSNorm(q_lora_rank, eps=1e-6)
            self.q_b_proj = nn.Linear(q_lora_rank, heads * qk, bias=False)
        else:
            self.q_proj = nn.Linear(dim, heads * qk, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(dim, kv_lora_rank + qk_rope_dim, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(kv_lora_rank, eps=1e-6)
        self.kv_b_proj = nn.Linear(kv_lora_rank, heads * (qk_nope_dim + v_head_dim), bias=False)
        self.o_proj = nn.Linear(heads * v_head_dim, dim, bias=False)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, qk_rope_dim, 2, dtype=torch.float32) / qk_rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate(self, x, T):
        angles = torch.outer(torch.arange(T, device=x.device, dtype=torch.float32), self.inv_freq)
        angles = torch.cat([angles, angles], -1)
        x1, x2 = x.chunk(2, -1)
        return x * angles.cos().to(x.dtype) + torch.cat([-x2, x1], -1) * angles.sin().to(x.dtype)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))) if hasattr(self, "q_a_proj") else self.q_proj(x)
        q_nope, q_pe = q.view(B, T, self.heads, -1).transpose(1, 2).split([self.nope, self.rope], -1)
        latent, k_pe = self.kv_a_proj_with_mqa(x).split([self.kv_rank, self.rope], -1)
        kv = self.kv_b_proj(self.kv_a_layernorm(latent)).view(B, T, self.heads, -1).transpose(1, 2)
        k_nope, v = kv.split([self.nope, self.v_dim], -1)
        k_pe = self._rotate(k_pe.unsqueeze(1), T).expand(-1, self.heads, -1, -1)
        q = torch.cat([q_nope, self._rotate(q_pe, T)], -1)
        k = torch.cat([k_nope, k_pe], -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, self.heads * self.v_dim))
'''

DIFF_ATTENTION = '''
class DiffAttention(nn.Module):
    """Differential attention (Ye et al. 2025): softmax(Q₁K₁ᵀ) − λ·softmax(Q₂K₂ᵀ), per head, then a
    per-head RMSNorm scaled by 1 − λ_init."""

    def __init__(self, dim: int, heads: int = 4, causal: bool = False, depth: int = 0):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.head_dim = dim // heads  # two half-width query/key pairs per head
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * depth)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        half = self.head_dim // 2
        self.lambda_q1, self.lambda_k1, self.lambda_q2, self.lambda_k2 = (nn.Parameter(torch.randn(half) * 0.1) for _ in range(4))
        self.subln = nn.RMSNorm(self.head_dim, eps=1e-5)

    def forward(self, x):
        B, T, D = x.shape
        H, hd = self.heads, self.head_dim
        q = self.q_proj(x).view(B, T, 2 * H, hd // 2).transpose(1, 2)
        k = self.k_proj(x).view(B, T, 2 * H, hd // 2).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, hd).transpose(1, 2)
        s = q @ k.transpose(-2, -1) * (hd // 2) ** -0.5
        if self.causal:
            s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        a = s.softmax(-1).view(B, H, 2, T, T)
        lam = torch.exp((self.lambda_q1 * self.lambda_k1).sum()) - torch.exp((self.lambda_q2 * self.lambda_k2).sum()) + self.lambda_init
        y = self.subln((a[:, :, 0] - lam * a[:, :, 1]) @ v) * (1 - self.lambda_init)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, D))
'''

WINDOW_ATTENTION = '''
class WindowAttention(nn.Module):
    """Swin attention on B×H×W×C: self-attention inside window×window patches with a learned relative
    position bias. shift > 0 rolls the map first and masks pairs that the roll brought together."""

    def __init__(self, dim: int, heads: int = 4, window: int = 7, shift: int = 0):
        super().__init__()
        self.heads, self.window, self.shift = heads, window, shift
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(torch.randn((2 * window - 1) ** 2, heads) * 0.02)
        c = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0) + window - 1
        self.register_buffer("rel_index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)

    def _windows(self, x):
        B, H, W, C = x.shape
        w = self.window
        return x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, -1, w * w, C)

    def forward(self, x):
        B, H, W, C = x.shape
        w, s = self.window, self.shift
        if s:
            x = torch.roll(x, (-s, -s), (1, 2))
        win = self._windows(x)  # B × windows × w² × C
        n = win.shape[1]
        q, k, v = self.qkv(win).view(B, n, w * w, 3, self.heads, C // self.heads).permute(3, 0, 1, 4, 2, 5)
        mask = self.relative_position_bias_table[self.rel_index].permute(2, 0, 1).to(x.dtype)  # heads × w² × w²
        if s:  # label the regions the roll stitched together; attention stays within a region
            region = torch.zeros(1, H, W, 1, device=x.device)
            for i, hs in enumerate((slice(0, -w), slice(-w, -s), slice(-s, None))):
                for j, ws in enumerate((slice(0, -w), slice(-w, -s), slice(-s, None))):
                    region[:, hs, ws] = 3 * i + j
            r = self._windows(region).squeeze(-1)[0]  # windows × w²
            mask = mask + torch.zeros(n, 1, w * w, w * w, dtype=x.dtype, device=x.device).masked_fill((r[:, None, :, None] != r[:, None, None, :]), -100.0)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(2, 3).reshape(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
        y = self.proj(y)
        return torch.roll(y, (s, s), (1, 2)) if s else y
'''

BLOCKS = {
    "CrossAttention": CROSS_ATTENTION,
    "Attention": ATTENTION,
    "ALiBi": ALIBI,
    "SlidingWindowBias": SLIDING_WINDOW,
    "LinearAttention": LINEAR_ATTENTION,
    "MLAttention": MLA,
    "DiffAttention": DIFF_ATTENTION,
    "WindowAttention": WINDOW_ATTENTION,
}
