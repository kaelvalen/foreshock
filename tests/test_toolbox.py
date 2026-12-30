"""The maths of the general-purpose nodes, against their definitions. test_nodes.py covers shapes and parameter counts."""

import math

import pytest
import torch
import torch.nn.functional as F
from node_cases import cases

from weightsmith.codegen.blocks import BLOCKS
from weightsmith.codegen.node_code import forward_expr, loss_expr
from weightsmith.core.registry import REGISTRY, expand_defaults
from weightsmith.core.validate import analyze


def make(block, *args, **kw):
    ns = {"torch": torch, "nn": torch.nn, "F": F, "math": math}
    exec(BLOCKS[block], ns)
    torch.manual_seed(0)
    return ns[block](*args, **kw)


def loss(name, params=None, **tensors):
    ns = {"torch": torch, "F": F, **tensors}
    if name == "VICReg":
        exec(BLOCKS["vicreg_loss"], ns)
    return eval(loss_expr(name, expand_defaults(name, params or {}), {k: k for k in tensors}), ns)


def test_size_parameters_name_the_dimension_they_follow():
    """`size_of` drives automatic sizing on the canvas: in every valid case it must point at the matching dimension."""
    checked = set()
    for _, g in cases():
        a = analyze(g)
        fed = {dst: a.ports[src] for src, dst in g["edges"] if src in a.ports}
        for n in g["nodes"]:
            for k, p in REGISTRY[n["type"]].params.items():
                port, _, dim = (p.size_of or "").rstrip("]").partition("[")
                value = expand_defaults(n["type"], n.get("params", {})).get(k)
                if port and value is not None and f"{n['id']}.{port}" in fed and not (n["type"] == "PReLU" and value == 1):
                    assert fed[f"{n['id']}.{port}"].shape[int(dim)] == value, (n["type"], k)
                    checked.add(n["type"])
    assert len(checked) > 50


@pytest.mark.parametrize("block", ["RGLRU", "TokenShift"])
def test_recurrent_layers_are_causal(block):
    m, x = make(block, 8), torch.randn(2, 6, 8)
    y = x.clone()
    y[:, 4:] = 0
    assert torch.equal(m(x)[:, :4], m(y)[:, :4]) and not torch.equal(m(x)[:, 4:], m(y)[:, 4:])


def test_rglru_starts_with_long_memories():
    m = make("RGLRU", 512)
    a = torch.exp(-8 * F.softplus(m.decay))
    assert 0.9 <= a.min() and a.max() <= 0.9991 and a.max() - a.min() > 0.08


def test_token_shift_ends_are_the_previous_and_the_current_token():
    x = torch.randn(1, 5, 4)
    out = make("TokenShift", 4)(x)
    assert torch.allclose(out[0, 1:, 0], x[0, :-1, 0]) and torch.allclose(out[..., -1], x[..., -1])


def test_fsq_uses_every_code_once():
    levels = [8, 5, 2]
    m = make("FSQ", levels)
    grid = torch.cartesian_prod(*[torch.linspace(-8, 8, 400) for _ in range(2)])
    z = torch.cat([torch.cat([grid, torch.full((len(grid), 1), s)], 1) for s in (-8.0, 8.0)])
    q, idx = m(z)
    assert sorted(idx.unique().tolist()) == list(range(math.prod(levels)))
    assert len(q.unique(dim=0)) == math.prod(levels) and q.abs().max() <= 1
    z = torch.zeros(4, 3, requires_grad=True)
    m(z)[0].sum().backward()
    assert (z.grad > 0).all()  # straight-through


def test_flow_matching_velocity_points_from_data_to_noise():
    x = torch.randn(16, 3, 4)
    for time in ("uniform", "logit_normal"):
        noisy, t, v = make("FlowMatching", time)(x)
        t = t[:, None, None] / 1000
        assert torch.allclose(noisy - t * v, x, atol=1e-5) and 0 <= t.min() and t.max() <= 1


def test_spectral_convolution_is_the_same_operator_at_any_resolution():
    m = make("SpectralConv2d", 1, 1, 3)

    def wave(n):
        r = torch.arange(n) / n * 2 * math.pi
        return (torch.sin(r)[:, None] + torch.cos(2 * r)[None])[None, None]

    assert torch.allclose(m(wave(32))[..., ::2, ::2], m(wave(16)), atol=1e-5)


def test_attention_pool_ignores_masked_tokens():
    m, x = make("AttentionPool", 8, 2), torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 2)
    y = x.clone()
    y[:, 3:] = 100.0
    assert torch.allclose(m(x, mask), m(y, mask)) and torch.allclose(m(x, mask), m(x[:, :3]), atol=1e-6)


def test_pools():
    x = torch.rand(2, 3, 8, 8) + 0.1
    assert torch.allclose(make("GeM", 1.0)(x), x.mean((2, 3)))
    assert torch.allclose(make("GeM", 200.0)(x), x.amax((2, 3)), rtol=0.05)
    assert torch.allclose(make("BlurPool")(torch.ones(1, 2, 8, 8)), torch.ones(1, 2, 4, 4))


def test_kan_layer_fits_a_function_a_linear_layer_cannot():
    x = torch.linspace(-2, 2, 200)[:, None]
    y = torch.sin(3 * x)
    m = make("KANLinear", 1, 1, grid=12)
    opt = torch.optim.Adam(m.parameters(), 0.05)
    for _ in range(400):
        opt.zero_grad()
        F.mse_loss(m(x), y).backward()
        opt.step()
    slope = (x * y).sum() / (x * x).sum()
    assert F.mse_loss(m(x), y) < 0.01 < F.mse_loss(slope * x, y)


def test_grn_and_eca():
    x = torch.randn(2, 4, 5, 5)
    assert torch.equal(make("GRN", 4)(x), x)
    ratio = make("ECA")(x) / x
    assert torch.allclose(ratio, ratio[:, :, :1, :1].expand_as(ratio), atol=1e-4) and ((ratio > 0) & (ratio < 1)).all()


def test_fourier_mix_is_fnet():
    x = torch.randn(2, 5, 6)
    out = eval(forward_expr("FourierMix", {}, "self.n", {"in": "x"}), {"torch": torch, "x": x})
    assert torch.allclose(out, torch.fft.fft(torch.fft.fft(x, dim=-1), dim=1).real, atol=1e-5)


def test_distillation_is_zero_at_the_teacher_and_leaves_it_alone():
    s, t = torch.randn(3, 4, 5, requires_grad=True), torch.randn(3, 4, 5, requires_grad=True)
    assert loss("Distillation", student=t, teacher=t).abs() < 1e-6
    got = loss("Distillation", student=s, teacher=t)
    p, q = (t / 2).softmax(-1), (s / 2).softmax(-1)
    assert torch.allclose(got, 4 * (p * (p / q).log()).sum(-1).mean(), atol=1e-5)
    got.backward()
    assert t.grad is None and s.grad is not None


def test_sigmoid_contrastive_prefers_the_matching_pairs():
    a = F.normalize(torch.randn(6, 32), dim=-1)
    good, bad = loss("SigmoidContrastive", a=a, b=a), loss("SigmoidContrastive", a=a, b=a.roll(1, 0))
    z = 10 * a @ a.T - 10
    by_hand = -sum(F.logsigmoid(z[i, j] * (1 if i == j else -1)) for i in range(6) for j in range(6)) / 6
    assert good < bad and torch.allclose(good, by_hand, atol=1e-5)


def test_vicreg_terms():
    z = torch.randn(4096, 8) * 2
    assert loss("VICReg", a=z, b=z) < 0.1  # equal, spread out and uncorrelated
    assert loss("VICReg", a=torch.zeros(64, 8), b=torch.zeros(64, 8)) > 20  # collapsed: the variance term
    same = z[:, :1].expand(-1, 8)
    assert loss("VICReg", a=same, b=same) > 10  # repeated dimensions: the covariance term
