"""Generated classes: embedding & position."""

SINUSOIDAL = '''
class SinusoidalPositional(nn.Module):
    """x + fixed sine/cosine position encodings (Vaswani et al.)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.dim, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / self.dim))
        pe = torch.zeros(T, self.dim, device=x.device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return x + pe.to(x.dtype)
'''

CLASS_TOKEN = '''
class ClassToken(nn.Module):
    """Prepends a learned [CLS] token."""

    def __init__(self, dim: int):
        super().__init__()
        self.token = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        return torch.cat([self.token.expand(x.shape[0], -1, -1), x], dim=1)
'''

PATCH_EMBED = '''
class PatchEmbed(nn.Module):
    """B×C×H×W → B×(H/p·W/p)×D with one strided convolution."""

    def __init__(self, in_channels: int, dim: int, patch: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, patch, stride=patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)
'''

RELATIVE_BIAS = '''
class RelativePositionBias(nn.Module):
    """Bucketed relative position bias (T5 / MPNet): one table, heads×T×T, shared by all layers."""

    def __init__(self, heads: int, buckets: int = 32, max_distance: int = 128, bidirectional: bool = True):
        super().__init__()
        self.buckets, self.max_distance, self.bidirectional = buckets, max_distance, bidirectional
        self.table = nn.Embedding(buckets, heads)

    def _bucket(self, rel):
        n, out = self.buckets, torch.zeros_like(rel)
        if self.bidirectional:
            n //= 2
            out += (rel > 0).long() * n
            rel = rel.abs()
        else:
            rel = -torch.clamp(rel, max=0)
        exact = n // 2
        large = exact + (torch.log(rel.float().clamp(min=1) / exact) / math.log(self.max_distance / exact) * (n - exact)).long()
        return out + torch.where(rel < exact, rel, large.clamp(max=n - 1))

    def forward(self, x):
        T = x.shape[1]
        i = torch.arange(T, device=x.device)
        return self.table(self._bucket(i[None, :] - i[:, None])).permute(2, 0, 1)
'''

POSITIONAL_EMBEDDING = '''
class PositionalEmbedding(nn.Module):
    """x + a learned vector per position."""

    kv_cache = None  # Try it's cache: x then holds the tokens after the first kv_cache["pos"]

    def __init__(self, max_len: int, dim: int, offset: int = 0):
        super().__init__()
        self.offset = offset
        self.weight = nn.Parameter(torch.zeros(max_len, dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        start = self.offset + (self.kv_cache["pos"] if self.kv_cache is not None else 0)
        return x + self.weight[start : start + x.shape[1]]
'''

TIMESTEP_EMBEDDING = '''
class TimestepEmbedding(nn.Module):
    """Diffusion timestep → sinusoidal features → MLP (DDPM / DiT)."""

    def __init__(self, dim: int, hidden: int | None = None, max_period: float = 10000.0):
        super().__init__()
        hidden = hidden or 4 * dim
        self.dim, self.max_period = dim, max_period
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(self.max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        return self.fc2(F.silu(self.fc1(emb.to(self.fc1.weight.dtype))))
'''

FOURIER_FEATURES = '''
class FourierFeatures(nn.Module):
    """sin and cos of 2π·x·W for a fixed Gaussian W, saved with the model."""

    def __init__(self, dim_in: int, dim_out: int = 256, scale: float = 10.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(dim_in, dim_out // 2) * scale)

    def forward(self, x):
        a = 2 * math.pi * x.float() @ self.freqs.float()
        return torch.cat([a.sin(), a.cos()], -1).type_as(x)
'''

BLOCKS = {
    "SinusoidalPositional": SINUSOIDAL,
    "ClassToken": CLASS_TOKEN,
    "PatchEmbed": PATCH_EMBED,
    "RelativePositionBias": RELATIVE_BIAS,
    "PositionalEmbedding": POSITIONAL_EMBEDDING,
    "TimestepEmbedding": TIMESTEP_EMBEDDING,
    "FourierFeatures": FOURIER_FEATURES,
}
