"""Generated classes: loss."""

PREFERENCE_LOSS = '''
def preference_loss(logits, target, ref=None, method: str = "dpo", beta: float = 0.1, gamma: float = 0.5, ignore_index: int = -100):
    """DPO / IPO / SimPO on B×2×T×V logits for (chosen, rejected). Sequence log-probability = sum of the
    target tokens' log-probs (SimPO: their mean); ref holds the reference model's, B×2 (zero if None)."""
    keep = target != ignore_index
    lp = logits.float().log_softmax(-1).gather(-1, target.clamp(min=0)[..., None]).squeeze(-1)
    seq = (lp * keep).sum(-1)  # B × 2
    if method == "simpo":
        avg = seq / keep.sum(-1).clamp(min=1)
        return -F.logsigmoid(beta * (avg[:, 0] - avg[:, 1]) - gamma).mean()
    if ref is not None:
        seq = seq - ref.float()
    margin = seq[:, 0] - seq[:, 1]
    if method == "ipo":
        return ((margin - 1 / (2 * beta)) ** 2).mean()
    return -F.logsigmoid(beta * margin).mean()
'''

VICREG_LOSS = '''
def vicreg_loss(a, b, sim: float = 25.0, std: float = 25.0, cov: float = 1.0):
    """VICReg: the two views agree, every dimension keeps a deviation of at least 1, dimensions are decorrelated."""
    a, b = a.float(), b.float()
    loss = sim * F.mse_loss(a, b)
    for z in (a, b):
        z = z - z.mean(0)
        c = z.T @ z / max(z.shape[0] - 1, 1)
        var = c.diagonal()
        loss = loss + std * F.relu(1 - (var + 1e-4).sqrt()).mean() / 2 + cov * (c.pow(2).sum() - var.pow(2).sum()) / z.shape[1]
    return loss
'''

BLOCKS = {
    "preference_loss": PREFERENCE_LOSS,
    "vicreg_loss": VICREG_LOSS,
}
