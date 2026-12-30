"""Generated classes: generative."""

VECTOR_QUANTIZER = '''
class VectorQuantizer(nn.Module):
    """VQ-VAE codebook (van den Oord et al.): nearest code, straight-through gradient.

    Returns (quantised, code indices, codebook + β·commitment loss).
    """

    def __init__(self, codes: int, dim: int, beta: float = 0.25):
        super().__init__()
        self.beta = beta
        self.codebook = nn.Embedding(codes, dim)
        nn.init.uniform_(self.codebook.weight, -1 / codes, 1 / codes)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        w = self.codebook.weight
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ w.T + w.pow(2).sum(1)[None]
        idx = dist.argmin(1)
        q = self.codebook(idx).view_as(x)
        loss = F.mse_loss(q, x.detach()) + self.beta * F.mse_loss(x, q.detach())
        return x + (q - x).detach(), idx.view(x.shape[:-1]), loss
'''

DIFFUSION_FORWARD = '''
class DiffusionForward(nn.Module):
    """DDPM forward (noising) process with a fixed schedule; returns (x_t, t, ε)."""

    def __init__(self, steps: int = 1000, schedule: str = "linear", beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        if schedule == "cosine":  # Nichol & Dhariwal 2021
            s = torch.arange(steps + 1, dtype=torch.float64) / steps
            f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
            betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        else:
            betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)
        self.steps = steps
        self.register_buffer("alphas_cumprod", torch.cumprod(1 - betas, 0).float(), persistent=False)

    def forward(self, x):
        t = torch.randint(0, self.steps, (x.shape[0],), device=x.device)
        noise = torch.randn_like(x)
        a = self.alphas_cumprod[t].view(-1, *([1] * (x.ndim - 1))).to(x.dtype)
        return a.sqrt() * x + (1 - a).sqrt() * noise, t, noise
'''

FLOW_MATCHING = '''
class FlowMatching(nn.Module):
    """Rectified flow: returns (x_t, t·t_scale, ε - x) on the straight path x_t = (1 - t)·x + t·ε."""

    def __init__(self, time: str = "logit_normal", t_scale: float = 1000.0):
        super().__init__()
        self.time, self.t_scale = time, t_scale

    def forward(self, x):
        t = torch.rand(x.shape[0], device=x.device) if self.time == "uniform" else torch.randn(x.shape[0], device=x.device).sigmoid()
        t = t.to(x.dtype)
        noise, tt = torch.randn_like(x), t.view(-1, *([1] * (x.ndim - 1)))
        return (1 - tt) * x + tt * noise, t * self.t_scale, noise - x
'''

FSQ = '''
class FSQ(nn.Module):
    """Finite scalar quantisation: channel i takes one of levels[i] values in [-1, 1]; returns (quantised, code index)."""

    def __init__(self, levels: list[int]):
        super().__init__()
        n = torch.tensor(levels)
        self.register_buffer("levels", n, persistent=False)
        self.register_buffer("basis", torch.cumprod(torch.cat([n.new_ones(1), n[:-1]]), 0), persistent=False)

    def forward(self, x):
        half = (self.levels - 1) * 1.001 / 2
        offset = 0.5 * (self.levels % 2 == 0)  # an even number of levels has no middle one
        z = torch.tanh(x.float() + torch.atanh(offset / half)) * half - offset
        z = z + (z.round() - z).detach()
        width = self.levels // 2
        return (z / width).type_as(x), ((z.detach().round() + width) * self.basis).sum(-1).long()
'''

BLOCKS = {
    "VectorQuantizer": VECTOR_QUANTIZER,
    "DiffusionForward": DIFFUSION_FORWARD,
    "FlowMatching": FLOW_MATCHING,
    "FSQ": FSQ,
}
