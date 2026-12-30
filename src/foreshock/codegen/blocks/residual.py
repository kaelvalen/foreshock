"""Generated classes: blocks & residual streams."""

LAYER_SCALE = '''
class LayerScale(nn.Module):
    """x · γ, γ per channel (last dim), initialised small so a new branch starts near identity."""

    def __init__(self, dim: int, init: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init))

    def forward(self, x):
        return x * self.gamma
'''

HYPER = '''
class HyperRead(nn.Module):
    """Hyper-connections, read side (mHC): a layer's input is a weighted sum of the n streams, the
    weights sigmoid(α·norm(streams)·W + b), starting at the mean."""

    def __init__(self, dim: int, streams: int = 4):
        super().__init__()
        self.proj = nn.Linear(streams * dim, streams, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.bias = nn.Parameter(torch.full((streams,), -math.log(streams - 1) if streams > 1 else 10.0))
        self.alpha = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, s):
        flat = F.rms_norm(s.flatten(-2), (s.shape[-2] * s.shape[-1],))
        w = torch.sigmoid(self.alpha * self.proj(flat) + self.bias)
        return (w[..., None] * s).sum(-2)


class HyperWrite(nn.Module):
    """Hyper-connections, write side (mHC): streams mix through a doubly stochastic n×n matrix (Sinkhorn
    on exp of the logits, so mixing preserves the signal's scale through depth), then each stream adds
    the layer output times a weight in (0, 2). Starts as n plain residual streams."""

    def __init__(self, dim: int, streams: int = 4, sinkhorn: int = 20):
        super().__init__()
        self.n, self.iters = streams, sinkhorn
        self.res_proj = nn.Linear(streams * dim, streams * streams, bias=False)
        self.post_proj = nn.Linear(streams * dim, streams, bias=False)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.post_proj.weight)
        self.res_bias = nn.Parameter((torch.eye(streams) * 8.0 - 8.0).flatten())  # ≈ identity after Sinkhorn
        self.post_bias = nn.Parameter(torch.zeros(streams))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))

    def forward(self, s, branch):
        flat = F.rms_norm(s.flatten(-2), (s.shape[-2] * s.shape[-1],))
        logits = (self.alpha_res * self.res_proj(flat) + self.res_bias).float().view(*s.shape[:-2], self.n, self.n)
        m = (logits - logits.amax((-2, -1), keepdim=True)).exp()
        for _ in range(self.iters):
            m = m / m.sum(-1, keepdim=True)
            m = m / m.sum(-2, keepdim=True)
        post = 2 * torch.sigmoid(self.alpha_post * self.post_proj(flat) + self.post_bias)
        return m.to(s.dtype) @ s + post[..., None] * branch.unsqueeze(-2)
'''

ROUTE_TOKENS = '''
def route_tokens(router, block, x, capacity: float):
    """Mixture-of-Depths (Raposo et al. 2024): the capacity share of tokens with the highest router score
    go through the block, in their original order; the rest pass by unchanged. The score, squashed by a
    sigmoid, weighs the block's update, so the router learns from the loss.

    shortcut: top-k over the whole sequence looks at later tokens; sampling causally needs a small
    predictor of the router's choice (Raposo et al. §3.5), not generated here.
    """
    B, T, D = x.shape
    score = router(x).squeeze(-1)
    idx = score.topk(max(1, int(T * capacity)), dim=1).indices.sort(dim=1).values
    at = idx[..., None].expand(-1, -1, D)
    xs = x.gather(1, at)
    w = torch.sigmoid(score.gather(1, idx))[..., None].to(x.dtype)
    return x.scatter(1, at, xs + w * (block(xs) - xs))
'''

BLOCKS = {
    "LayerScale": LAYER_SCALE,
    "Hyper": HYPER,
    "route_tokens": ROUTE_TOKENS,
}
