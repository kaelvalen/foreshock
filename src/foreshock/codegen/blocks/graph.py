"""Generated classes: graph neural nets."""

GRAPH_CONV = '''
class GraphConv(nn.Module):
    """Kipf & Welling GCN layer: D^-½ (A + I) D^-½ X W."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x, adj):
        a = adj + torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype)
        d = a.sum(-1).clamp(min=1e-6).rsqrt()
        a = d[..., :, None] * a * d[..., None, :]
        return a.to(x.dtype) @ self.lin(x)
'''

GAT = '''
class GAT(nn.Module):
    """Graph attention: e_ij = LeakyReLU(a_dst·h_i + a_src·h_j) over neighbours j of i (self included),
    softmax over j, out_i = Σ α_ij h_j per head."""

    def __init__(self, in_features: int, out_features: int, heads: int = 4, concat: bool = True):
        super().__init__()
        self.heads, self.out, self.concat = heads, out_features, concat
        self.lin = nn.Linear(in_features, heads * out_features, bias=False)
        self.att_src = nn.Parameter(torch.randn(heads, out_features) * out_features**-0.5)
        self.att_dst = nn.Parameter(torch.randn(heads, out_features) * out_features**-0.5)
        self.bias = nn.Parameter(torch.zeros(heads * out_features if concat else out_features))

    def forward(self, x, adj):
        B, N, _ = x.shape
        h = self.lin(x).view(B, N, self.heads, self.out)
        e = (h * self.att_dst).sum(-1)[:, :, None] + (h * self.att_src).sum(-1)[:, None]  # B × i × j × heads
        linked = (adj + torch.eye(N, device=adj.device, dtype=adj.dtype)) > 0
        e = F.leaky_relu(e, 0.2).masked_fill(~linked[..., None], float("-inf"))
        y = torch.einsum("bijh,bjho->biho", e.softmax(2), h)
        return (y.reshape(B, N, -1) if self.concat else y.mean(2)) + self.bias
'''

GIN = '''
class GIN(nn.Module):
    """GIN layer: MLP((1 + ε)·x_i + Σ_{j ∈ N(i)} x_j), ε learned."""

    def __init__(self, in_features: int, out_features: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or out_features
        self.eps = nn.Parameter(torch.zeros(1))
        self.fc1 = nn.Linear(in_features, hidden)
        self.fc2 = nn.Linear(hidden, out_features)

    def forward(self, x, adj):
        return self.fc2(F.relu(self.fc1((1 + self.eps) * x + adj.to(x.dtype) @ x)))
'''

BLOCKS = {
    "GraphConv": GRAPH_CONV,
    "GAT": GAT,
    "GIN": GIN,
}
