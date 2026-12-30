"""Generated classes: tensor ops."""

LEARNED_TENSOR = '''
class LearnedTensor(nn.Module):
    """A free learned tensor (queries, prompts, latents)."""

    def __init__(self, shape: tuple, init: str = "normal", std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(shape))
        if init == "normal":
            nn.init.normal_(self.weight, std=std)
        elif init == "ones":
            nn.init.ones_(self.weight)

    def forward(self):
        return self.weight
'''

BLOCKS = {
    "LearnedTensor": LEARNED_TENSOR,
}
