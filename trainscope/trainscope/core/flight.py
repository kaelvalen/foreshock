"""A flight recorder: every layer's size for the last steps before a failure, and what broke first.

The periodic layer metrics are too sparse to say which layer failed first: by the next recorded step
the failure has reached all of them. The recorder keeps one number per weight and layer activation for
every recent step on the device, and reads them back only when something goes wrong.
"""

import json
import math
from collections import deque
from pathlib import Path
from statistics import median
from typing import Any

import torch

STEPS = 64  # kept before a failure
MAX_RECORDINGS = 8  # per run; a loss that spikes all the time says nothing new after that
MIN_BASELINE = 5  # steps before a jump can be judged


class FlightRecorder:
    def __init__(self, model: torch.nn.Module, steps: int = STEPS) -> None:
        # name -> (norm, number of elements)
        self._acts: dict[str, tuple[torch.Tensor, int]] = {}
        # step, loss, and per kind: names, element counts, norms
        self._rows: deque[tuple[int, float, list[tuple[str, list[str], list[int], torch.Tensor]]]]
        self._rows = deque(maxlen=steps)
        self._written = 0
        self._last_step = -steps
        self._was_finite = True
        self._params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self._last_output: Any = None
        self.hooks: list[Any] = []
        for name, module in model.named_modules():
            if not name or not any(module.children()):
                pre = self._input_hook(name)
                self.hooks.append(module.register_forward_pre_hook(pre, with_kwargs=True))
            if name and not any(module.children()):
                self.hooks.append(module.register_forward_hook(self._output_hook(name)))

    def _keep(self, name: str, value: Any) -> None:
        # evaluation runs without gradients and is not part of the step
        if not isinstance(value, torch.Tensor) or not torch.is_grad_enabled():
            return
        if not value.is_floating_point() or not value.numel():
            return
        # one reduction in single precision, without a converted copy of the tensor
        size, seen = (
            torch.linalg.vector_norm(value.detach(), dtype=torch.float32),
            self._acts.get(name),
        )
        # a layer that runs several times in a step (accumulation, tied repeats) counts at its largest
        self._acts[name] = (size if seen is None else torch.maximum(seen[0], size), value.numel())

    def _input_hook(self, name: str) -> Any:
        def hook(_module: Any, args: tuple, kwargs: dict) -> None:
            for value in (*args, *kwargs.values()):
                # another layer's output as it left that layer is measured already; anything else went
                # through operations that have no module, and only shows here
                if value is not self._last_output:
                    self._keep(f"{name}:input", value)

        return hook

    def _output_hook(self, name: str) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            if isinstance(output, (tuple, list)):
                output = next((v for v in output if isinstance(v, torch.Tensor)), None)
            self._last_output = output
            self._keep(f"{name}:output", output)

        return hook

    def step(self, step: int, loss: float) -> None:
        """Call after backward and before the optimiser step: these weights made this loss."""
        parts = []
        if self._params:
            norms = torch._foreach_norm([p.detach() for _, p in self._params])
            device = norms[0].device
            sizes = torch.stack([n.float().to(device) for n in norms])
            counts = [p.numel() for _, p in self._params]
            parts.append(("weight", [n for n, _ in self._params], counts, sizes))
        if self._acts:
            device = next(iter(self._acts.values()))[0].device
            sizes = torch.stack([v.to(device) for v, _ in self._acts.values()])
            parts.append(
                ("activation", list(self._acts), [n for _, n in self._acts.values()], sizes)
            )
        self._acts, self._last_output = {}, None
        self._rows.append((step, loss, parts))

    def due(self, step: int, loss: float, is_spike: bool) -> bool:
        """True at a spike and at the first non-finite loss, once per failure."""
        failed = is_spike or (self._was_finite and not math.isfinite(loss))
        self._was_finite = math.isfinite(loss)
        if not math.isfinite(loss):
            return failed and self._written <= MAX_RECORDINGS  # keeps a place for the worst case
        return failed and self._written < MAX_RECORDINGS and step - self._last_step >= STEPS // 2

    def write(self, directory: Path, step: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._written += 1
        self._last_step = step
        (directory / f"{step}.json").write_text(json.dumps(self.read()))

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "steps": [s for s, _, _ in self._rows],
            "loss": [_plain(v) for _, v, _ in self._rows],
            "weight": {},
            "activation": {},
        }
        for i, (_, _, parts) in enumerate(self._rows):
            for kind, names, counts, norms in parts:
                for name, count, norm in zip(names, counts, norms.tolist()):
                    series = out[kind].setdefault(name, [None] * len(self._rows))
                    series[i] = _plain(norm / math.sqrt(count))
        return out


def _plain(v: float) -> float | str:
    return v if math.isfinite(v) else "nonfinite"  # JSON has no NaN


# How far a value must leave its own recent range, as a factor. Weights move a little every step, an
# activation changes with the batch.
_FACTOR = {"weight": 1.15, "activation": 2.0}
_SIGMAS = 8.0


def _jump(kind: str, values: list, i: int) -> tuple[float, bool] | None:
    """(log of the factor, whether it is large enough to break something) when the value leaves its
    recent range; the size is inf for the first non-finite value."""
    v = values[i]
    if v is None:
        return None
    if v == "nonfinite":
        return (math.inf, True) if "nonfinite" not in values[:i] else None
    past = [math.log(p) for p in values[:i] if isinstance(p, float) and p > 0.0]
    if len(past) < MIN_BASELINE or v <= 0.0:
        return None
    if kind == "weight":
        # weights drift steadily: judge the last change against the changes before it
        size = abs(math.log(v) - past[-1])
        usual = median(abs(b - a) for a, b in zip(past, past[1:]))
    else:
        center = median(past)
        size = math.log(v) - center
        usual = 1.4826 * median(abs(p - center) for p in past)
    return (size, size > math.log(_FACTOR[kind])) if size > _SIGMAS * usual else None


def what_broke_first(flight: dict[str, Any]) -> dict[str, Any] | None:
    """The first jump before a failure: ``{step, kind, layer, factor, ...}``, or None if nothing jumped.

    Weights come before activations and activations in call order, so within one step the first jump is
    the one the others follow from. ``kind`` is "weight", "output", or "input" when the layer was handed
    a bad value by an operation without a module. ``layer`` is "" for the model's own input, and None
    when most weights jumped at once, which no single layer explains; ``jumped`` lists them.
    """
    for i, step in enumerate(flight["steps"]):
        for kind in ("weight", "activation"):
            series = flight[kind]
            jumps = {n: j for n, v in series.items() if (j := _jump(kind, v, i)) is not None}
            large = {n: size for n, (size, is_large) in jumps.items() if is_large}
            if not large:
                continue
            layer: str | None
            if kind == "weight":
                everywhere = len(jumps) > max(2, len(series) / 2)
                name = max(large, key=lambda n: large[n])
                layer = None if everywhere else name
            else:
                name = next(iter(large))
                layer, _, kind = name.rpartition(":")
            size = large[name]
            return {
                "step": step,
                "kind": kind,
                "layer": layer,
                "factor": math.exp(size) if math.isfinite(size) else None,
                "jumped": list(jumps),
                "measured": len(series),
            }
    return None
