"""Generated classes: dropout & stochastic depth."""

DROP_PATH = '''
class DropPath(nn.Module):
    """Stochastic depth: zero the whole branch for a random subset of samples."""

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or not self.p:
            return x
        keep = torch.rand(x.shape[0], *([1] * (x.ndim - 1)), device=x.device) >= self.p
        return x * keep / (1 - self.p)
'''

BLOCKS = {
    "DropPath": DROP_PATH,
}
