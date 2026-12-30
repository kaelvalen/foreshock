"""Generated classes: activation."""

SWISH = '''
class Swish(nn.Module):
    """x · sigmoid(β·x), β learned per channel (starts at 1 = SiLU)."""

    def __init__(self, dim: int):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)
'''

BLOCKS = {
    "Swish": SWISH,
}
