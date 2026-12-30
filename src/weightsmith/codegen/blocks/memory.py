"""Generated classes: memory."""

NGRAM_MEMORY = '''
class NGramMemory(nn.Module):
    """Hashed n-gram memory (DeepSeek Engram). For every order n and hash head, the ids of the last n
    tokens are hashed (multiply-XOR) into a row of an embedding table; the rows are concatenated,
    projected to keys and values, and a gate from the hidden state decides how much value to let in.

    shortcut: no tokenizer-level id canonicalisation and no table offloading; add them for vocabularies
    where many ids spell the same word, or tables larger than GPU memory.
    """

    def __init__(self, dim: int, orders: list = (2, 3), heads: int = 4, table: int = 4096, mem_dim: int = 32):
        super().__init__()
        self.orders, self.heads, self.table = list(orders), heads, table
        n = len(self.orders) * heads
        self.tables = nn.Embedding(n * table, mem_dim)
        self.k_proj = nn.Linear(n * mem_dim, dim, bias=False)
        self.v_proj = nn.Linear(n * mem_dim, dim, bias=False)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("mult", torch.randint(1, 2**30, (n, max(self.orders)), generator=g) * 2 + 1, persistent=False)

    def forward(self, x, ids):
        T = ids.shape[1]
        rows, j = [], 0
        for n in self.orders:
            back = [F.pad(ids, (i, 0))[:, :T] for i in range(n)]  # the token i steps back (0 before the start)
            for _ in range(self.heads):
                key = torch.zeros_like(ids)
                for i, tok in enumerate(back):
                    key = key ^ (tok * self.mult[j, i])
                rows.append(self.tables(key % self.table + j * self.table))
                j += 1
        e = torch.cat(rows, -1).to(x.dtype)
        k, v = self.k_proj(e), self.v_proj(e)
        d = x.shape[-1]
        gate = torch.sigmoid((F.rms_norm(x, (d,)) * F.rms_norm(k, (d,))).sum(-1, keepdim=True) / d**0.5)
        return gate * v
'''

PRODUCT_KEY_MEMORY = '''
class ProductKeyMemory(nn.Module):
    """Product-key memory (Lample et al. 2019): the query splits in two halves, each scored against its
    own `keys` sub-keys; the top-k of each combine into k² candidate slots out of keys², and the best
    k slots' values are mixed by a softmax over their scores. Heads add up."""

    def __init__(self, dim: int, keys: int = 64, key_dim: int = 64, topk: int = 8, heads: int = 1):
        super().__init__()
        self.n, self.topk, self.heads, self.key_dim = keys, topk, heads, key_dim
        self.query = nn.Linear(dim, heads * key_dim, bias=False)
        self.keys = nn.Parameter(torch.randn(heads, 2, keys, key_dim // 2) * key_dim**-0.5)
        self.values = nn.EmbeddingBag(keys * keys, dim, mode="sum")
        nn.init.normal_(self.values.weight, std=dim**-0.5)

    def forward(self, x):
        shape = x.shape
        q = self.query(x.reshape(-1, shape[-1])).view(-1, self.heads, 2, self.key_dim // 2)
        s1 = torch.einsum("nhd,hkd->nhk", q[:, :, 0], self.keys[:, 0])
        s2 = torch.einsum("nhd,hkd->nhk", q[:, :, 1], self.keys[:, 1])
        v1, i1 = s1.topk(self.topk, -1)
        v2, i2 = s2.topk(self.topk, -1)
        scores = (v1[..., :, None] + v2[..., None, :]).flatten(-2)
        slots = (i1[..., :, None] * self.n + i2[..., None, :]).flatten(-2)
        best, pick = scores.topk(self.topk, -1)
        slots = slots.gather(-1, pick)
        w = best.softmax(-1).to(self.values.weight.dtype)
        out = self.values(slots.reshape(-1, self.topk), per_sample_weights=w.reshape(-1, self.topk))
        return out.view(-1, self.heads, shape[-1]).sum(1).view(shape).to(x.dtype)
'''

BLOCKS = {
    "NGramMemory": NGRAM_MEMORY,
    "ProductKeyMemory": PRODUCT_KEY_MEMORY,
}
