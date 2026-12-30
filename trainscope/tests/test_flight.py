import json

import torch

from trainscope import TrainScope
from trainscope.core.config import load_config
from trainscope.core.flight import FlightRecorder, what_broke_first


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 8)
        self.b = torch.nn.Linear(8, 8)
        self.c = torch.nn.Linear(8, 1)

    def forward(self, x):
        return self.c(torch.tanh(self.b(self.a(x))))


def first(flight):
    found = what_broke_first(flight)
    assert found is not None
    return found


def fly(break_it, steps=20):
    torch.manual_seed(0)
    net = Net()
    rec = FlightRecorder(net)
    for i in range(steps):
        x = torch.randn(16, 4)
        x = break_it(net, i, x)
        loss = net(x).square().mean()
        loss.backward()
        rec.step(i, loss.item())
    return rec.read()


def scale(module, by):
    with torch.no_grad():
        module.weight *= by


def at_ten(do):
    def f(net, i, x):
        return do(net, x) if i == 10 else x

    return f


def test_a_layers_weights():
    found = first(fly(at_ten(lambda net, x: scale(net.b, 30) or x)))
    assert (found["step"], found["kind"], found["layer"]) == (10, "weight", "b.weight")
    assert 25 < found["factor"] < 35


def test_an_output_that_becomes_nan():
    def f(net, x):
        net.b.register_forward_hook(lambda _m, _a, out: out * float("nan"))
        return x

    flight = fly(at_ten(f))
    json.dumps(flight, allow_nan=False)
    # the recorder's hook runs first here, so the value is seen where it arrives: at c
    found = first(flight)
    assert (found["step"], found["kind"], found["layer"], found["factor"]) == (
        10,
        "input",
        "c",
        None,
    )


def test_a_batch_and_a_learning_rate_are_no_layers_fault():
    found = first(fly(at_ten(lambda net, x: x * 100)))
    assert (found["kind"], found["layer"]) == ("input", "")

    def all_layers(net, x):
        for m in (net.a, net.b, net.c):
            with torch.no_grad():
                m.weight *= 3
                m.bias *= 3
        return x

    found = first(fly(at_ten(all_layers)))
    assert (found["kind"], found["layer"]) == ("weight", None)


def test_a_quiet_run_names_nothing():
    assert what_broke_first(fly(lambda net, i, x: x)) is None


def test_evaluation_is_not_recorded():
    net = Net()
    rec = FlightRecorder(net)
    with torch.no_grad():
        net(torch.randn(2, 4))
    rec.step(0, 1.0)
    assert rec.read()["activation"] == {}


def test_a_failure_is_written_once_and_a_fresh_run_starts_clean(tmp_path):
    def run(broken):
        net = Net()
        opt = torch.optim.SGD(net.parameters(), lr=0.0)
        cfg = load_config({"run_dir": str(tmp_path), "run_name": "r"})
        scope = TrainScope(net, opt, cfg).attach()
        for i in range(20):
            loss = net(torch.randn(8, 4)).square().mean()
            loss.backward()
            scope.step(float("nan") if broken and i >= 12 else loss.item())
        scope.detach()
        return [f.name for f in (tmp_path / "r" / "flight").glob("*")]

    assert run(True) == ["12.json"]
    assert run(False) == []
