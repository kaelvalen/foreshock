"""Generated classes: normalisation."""

DYT = '''
class DyT(nn.Module):
    """Dynamic Tanh: γ · tanh(α·x) + β over the last dim, a normalisation-free stand-in for LayerNorm."""

    def __init__(self, dim: int, init_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), init_alpha))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias
'''

ADALN = '''
class AdaLN(nn.Module):
    """LN(x) · (1 + scale) + shift, with scale and shift projected from a condition vector B×C (DiT, FiLM)."""

    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6, zero_init: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, 2 * dim)
        if zero_init:  # adaLN-Zero: starts as a plain LayerNorm
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        shift, scale = self.proj(cond).chunk(2, dim=-1)
        view = (cond.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],)  # broadcast over every middle dim
        return self.norm(x) * (1 + scale.view(view)) + shift.view(view)
'''

LAYER_NORM_2D = '''
class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of B×C×H×W, at every position (ConvNeXt)."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
'''

FILM = '''
class FiLM(nn.Module):
    """x · (1 + γ) + β, γ and β projected from a condition B×C; zero-initialised, so it starts as identity."""

    def __init__(self, dim: int, cond_dim: int, axis: str = "last"):
        super().__init__()
        self.axis = axis
        self.proj = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, -1)
        if self.axis == "last":
            view = (cond.shape[0],) + (1,) * (x.dim() - 2) + (x.shape[-1],)
        else:  # channels at dim 1
            view = (cond.shape[0], x.shape[1]) + (1,) * (x.dim() - 2)
        return x * (1 + gamma.view(view)) + beta.view(view)
'''

GRN = '''
class GRN(nn.Module):
    """Global response normalisation: x + γ·x·N + β, N the channel's norm over H×W relative to the mean channel."""

    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        g = x.float().norm(dim=(2, 3), keepdim=True)
        n = (g / (g.mean(1, keepdim=True) + 1e-6)).type_as(x)
        return x + self.gamma[:, None, None] * x * n + self.beta[:, None, None]
'''

BLOCKS = {
    "DyT": DYT,
    "AdaLN": ADALN,
    "LayerNorm2d": LAYER_NORM_2D,
    "FiLM": FILM,
    "GRN": GRN,
}
