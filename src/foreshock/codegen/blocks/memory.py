"""Generated classes: memory."""

NGRAM_MEMORY = '''
class NGramMemory(nn.Module):
    """Hashed n-gram memory (DeepSeek Engram). For every order n and hash head, the ids of the last n
    tokens are hashed (multiply-XOR + high-bit mix) into a prime-sized embedding table; the rows are
    concatenated, projected to keys and values, and a gate from the hidden state decides how much
    value to let in.

    kv_cache, when set: keeps the last max(orders) - 1 token ids per (id(self), step_key) slot so
    token-by-token decoding matches a full-sequence forward pass.
    """

    kv_cache = None

    @staticmethod
    def _primes(limit: int, count: int) -> list[int]:
        def is_prime(v: int) -> bool:
            if v < 2:
                return False
            if v % 2 == 0:
                return v == 2
            d = 3
            while d * d <= v:
                if v % d == 0:
                    return False
                d += 2
            return True

        out = []
        cand = limit - 1
        while len(out) < count and cand >= 2:
            if is_prime(cand):
                out.append(cand)
            cand -= 1
        cand = max(limit, 2)
        while len(out) < count:
            if is_prime(cand):
                out.append(cand)
            cand += 1
        return out

    def __init__(self, dim: int, orders: list = (2, 3), heads: int = 4, table: int = 4096, mem_dim: int = 32):
        super().__init__()
        self.orders, self.heads, self.table = list(orders), heads, table
        n = len(self.orders) * heads
        primes = self._primes(table, n)
        offsets, total = [], 0
        for pr in primes:
            offsets.append(total)
            total += pr
        self.tables = nn.Embedding(total, mem_dim)
        nn.init.normal_(self.tables.weight, std=0.02)
        self.k_proj = nn.Linear(n * mem_dim, dim, bias=False)
        self.v_proj = nn.Linear(n * mem_dim, dim, bias=False)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("mult", torch.randint(1, 2**30, (n, max(self.orders)), generator=g) * 2 + 1, persistent=False)
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.long), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long), persistent=False)

    def forward(self, x, ids):
        T = ids.shape[1]
        cache = self.kv_cache
        max_ctx = max(self.orders) - 1
        if cache is not None:
            state = cache.setdefault("state", {})
            slot = (id(self), cache.get("step_key"))
            prev = state.get(slot)
            ids_in = torch.cat([prev, ids], 1) if prev is not None else ids
            if max_ctx > 0:
                state[slot] = ids_in[:, -max_ctx:].detach()
        else:
            ids_in = ids
        S = ids_in.shape[1]
        ids_s = ids_in.long() + 1  # reserve 0 for start-of-sequence padding; real token ids become 1..V
        rows, j = [], 0
        for n in self.orders:
            back = [F.pad(ids_s, (i, 0), value=0)[:, S - T : S] for i in range(n)]
            for _ in range(self.heads):
                key = torch.zeros(ids.shape[0], T, dtype=torch.long, device=ids.device)
                for i, tok in enumerate(back):
                    key = key ^ (tok * self.mult[j, i])
                key = key ^ (key >> 16) ^ (key >> 32)
                rows.append(self.tables(torch.remainder(key, self.primes[j]) + self.offsets[j]))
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
