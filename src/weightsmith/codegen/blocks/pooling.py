"""Generated classes: pooling & resampling."""

ATTENTION_POOL = '''
class AttentionPool(nn.Module):
    """One learned query attends over the sequence: B×T×D → B×D."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        k, v = self.kv(x).view(B, T, 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        q = self.query.view(1, self.heads, 1, -1).expand(B, -1, -1, -1).to(k.dtype)
        keep = None if mask is None else (mask != 0)[:, None, None]
        return self.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=keep).reshape(B, D))
'''

GE_M = '''
class GeM(nn.Module):
    """Generalised mean over H×W with a learned exponent."""

    def __init__(self, p: float = 3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor([p]))

    def forward(self, x):
        return x.float().clamp(min=1e-6).pow(self.p).mean((2, 3)).pow(1 / self.p).type_as(x)
'''

BLUR_POOL = '''
class BlurPool(nn.Module):
    """A fixed 3×3 binomial blur, then the stride."""

    def __init__(self, stride: int = 2):
        super().__init__()
        self.stride = stride
        k = torch.tensor([1.0, 2.0, 1.0]) / 4
        self.register_buffer("kernel", k[:, None] * k, persistent=False)

    def forward(self, x):
        C = x.shape[1]
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.kernel.expand(C, 1, 3, 3).type_as(x), stride=self.stride, groups=C)
'''

BLOCKS = {
    "AttentionPool": ATTENTION_POOL,
    "GeM": GE_M,
    "BlurPool": BLUR_POOL,
}
