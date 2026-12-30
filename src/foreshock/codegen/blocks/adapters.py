"""LoRA and bottleneck adapters, wrapped around another node's layer."""

LORA_LINEAR = '''
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) · B A x.  B starts at zero, so training starts from the base model."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0, freeze: bool = True, init: str = "zeros_b"):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.init = init
        self.reset_adapter()
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.enabled = True  # False: behave exactly like the base layer
        if freeze:
            self.base.requires_grad_(False)

    @torch.no_grad()
    def reset_adapter(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if self.init == "gaussian":
            nn.init.normal_(self.lora_B, std=1e-3)
        else:
            self.lora_B.zero_()

    def forward(self, x):
        if not self.enabled:
            return self.base(x)
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scale

    def merged(self) -> nn.Linear:
        """A plain Linear with the low-rank update folded into its weight."""
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + (self.lora_B @ self.lora_A) * self.scale)
            if self.base.bias is not None:
                out.bias.copy_(self.base.bias)
        return out
'''

BOTTLENECK_ADAPTER = '''
class BottleneckAdapter(nn.Module):
    """y = base(x);  y + up(gelu(down(y))).  up starts at zero."""

    def __init__(self, base: nn.Module, features: int, bottleneck: int, freeze: bool = True):
        super().__init__()
        self.base = base
        self.down = nn.Linear(features, bottleneck)
        self.up = nn.Linear(bottleneck, features)
        self.reset_adapter()
        self.enabled = True
        if freeze:
            self.base.requires_grad_(False)

    @torch.no_grad()
    def reset_adapter(self):
        self.down.reset_parameters()
        self.up.weight.zero_()
        self.up.bias.zero_()

    def forward(self, *args, **kwargs):
        y = self.base(*args, **kwargs)
        return y + self.up(F.gelu(self.down(y))) if self.enabled else y
'''

BLOCKS = {
    "LoRALinear": LORA_LINEAR,
    "BottleneckAdapter": BOTTLENECK_ADAPTER,
}
