# Using Weightsmith

Installation and a first run are in the [README](../README.md).

## The stages

The rail on the left follows the order of the work; every stage uses the whole screen, and the
keys `1`–`5` switch between stages:

| Stage | Contents |
| --- | --- |
| **Projects** | Projects, templates, import from Hugging Face |
| **Model** (1) | Library (foldable), the canvas or the generated `model.py` (**Graph / Code**), an inspector for the selection; with nothing selected, the "Ready to train?" checklist, the project and its variants |
| **Data** (2) | Data source and initial weights; next to them, a preview of what the model will see, checked against the Inputs |
| **Train** (3) | Optimizer, schedule and precision settings; next to them, the checklist and Run |
| **Runs** (4) | Every run of the project (health, first spike); the selected run's Metrics / Log, Compare for the ticked ones |
| **Diagnose** (5) | trainscope: the active run's diagnosis; next to it, nodes sorted by how far their layers drifted, **Show on canvas** |

The strip at the bottom follows the active run on every stage: status, step, loss, spikes ("why?"
opens Diagnose), pause/stop.

## The canvas

- **Build by clicking**: with a node selected, clicking a library item adds it after the node, connects it and sizes it from its input; with a connection selected, it is inserted in between. Deleting does not break the chain. Issues come with one-click fix buttons.
- With nothing selected, the right panel shows the ready-to-train checklist; missing items link to the Data or Train stage.
- `?`: concepts and every shortcut.
- `Cmd/Ctrl+K`: add nodes, commands (LoRA on every attention q/v, branch a variant, group into a block…)
- `Cmd/Ctrl+Enter`: Run. `Enter`: focus the inspector. `Shift+Enter`: open the block. `Esc`: drop the selection / leave the block
- `Cmd/Ctrl+Z` / `Shift+Cmd/Ctrl+Z`: undo/redo from the IR operation log
- Double-clicking a Subgraph node enters it.
- **disabled** in the inspector takes a node out for an ablation: its input passes through unchanged.
- In the **Code** view, clicking a line selects its node.

## Sweeps and seeds

**Train → Sweep** takes one line per parameter, `path: values`, and runs every combination:

```
train.optimizer.lr: 1e-3, 3e-4
node.blocks.repeat: 2, 4
node.fc1.out,node.fc2.in: 64, 128
```

Linked paths, as on the last line, change together. **seeds per setup** repeats each combination, counting up from the
project's seed. **Compare** then shows one line per setup, the mean over its seeds with the range shaded, and for each
setup the difference from the first with a 95% interval (Welch's t-test, widened when several setups share the
baseline). A difference inside its interval reads "no clear difference". Runs from before can be ticked together too:
they group whenever only the seed differs.

## Before a long run (goodnight)

**Train → Before a long run → check** runs the job's real `train.py` under
[goodnight](https://github.com/kaelvalen/goodnight) for at most five minutes and answers whether it is safe to leave
alone: NaN and the node it began in, divergence at the peak learning rate and at twice that, failures at the end of an
epoch, memory that grows. A finding that points at a line of `model.py` links to its node. The check never blocks Run,
creates no run, and shares the GPU queue: it does not start while a run is live or queued, and runs started during it wait.

## Training diagnosis (trainscope)

Every run is recorded by [trainscope](../trainscope/README.md): per-layer gradient, weight and
activation statistics, loss spikes and the signals that crossed their threshold before them
(`runs/<id>/scope/`). The **Diagnose** stage shows the active run: loss and grad norm, a layer ×
step heatmap, spikes, per-layer charts, MoE routing, weight drift.

- When the loss spiked or became NaN, the first line says which node broke first, at which step and what happened to it:
  its weights, its output, the batch, or every layer at once when the learning rate is too high. `weightsmith why <run id>`
  prints the same.
- Clicking a heatmap row selects the node that holds that layer; the Inspector shows the node's
  layer charts. **paint canvas** tints nodes by how far their layers drifted; the node that
  broke first gets a red outline.
- **Runs** shows each run's health (stable / spiked / diverged) and its first spike step.
  **Compare** answers "why did it blow up" for the ticked runs: the step where the curves part,
  the setting the runs that blew up share, the nearest stable run and the fields that separate it.
- Recording is turned off in the job: `"train": {"diagnostics": {"trainscope": false}}`. It is not
  part of the run's identity. Cost and the reasons behind it: [`decisions.md`](decisions.md), "Fifth round".
- For training outside Weightsmith, `trainscope ui --runs <dir>` opens the same views.

## Command line

The CLI takes the same path as the canvas. In a clone, put `uv run` in front; the examples are in the repository. A `.job.json` holds a graph, its data and its training settings.

```bash
weightsmith validate examples/mlp_lora.json
weightsmith compile examples/mnist_mlp.job.json -o out/   # model.py, train.py, data.py, config.yaml
weightsmith train examples/mnist_mlp.job.json --set optimizer.lr=3e-4
weightsmith runs
weightsmith why <run id>                                  # which node broke first
weightsmith diff a.json b.json
weightsmith export <run id> --merge                       # folds LoRA into the base
weightsmith export-hf <run id> -o tuned/                  # loads with from_pretrained
weightsmith export-onnx <run id> -o model.onnx            # needs the onnx extra: weightsmith-studio[onnx]
weightsmith doctor                                        # Python, GPU, dependencies, workspace
```

## Where things are stored

Projects, runs and imported weights live under `~/.weightsmith`. Set `WEIGHTSMITH_HOME` to use another directory.

## Training on another machine

The canvas can stay on a laptop while the training runs on a machine with a GPU that you reach over SSH:

```bash
weightsmith remote user@gpu-box
```

This starts the daemon there, forwards `http://127.0.0.1:7870` to it and opens the canvas. The other machine needs
`weightsmith` or [uv](https://docs.astral.sh/uv/) on its PATH; with uv alone, the first start downloads PyTorch.
Projects, runs and data paths are those of the other machine.

The connection comes back by itself after a drop, and Ctrl+C closes only the tunnel. The daemon and its runs continue
until you stop them with `weightsmith remote user@gpu-box --stop`. It listens on a socket in a directory only you can
open, so other users of a shared machine cannot reach it, as they could with `weightsmith serve` there. SSH uses your own configuration, so aliases, keys and
jump hosts from `~/.ssh/config` work. If the key has a passphrase, load it into
`ssh-agent` first, or ssh asks for it at every connection.

## Reaching the daemon from another machine

The daemon runs training code, so it only answers browser requests from the canvas it serves itself. A page
from anywhere else gets 403, one on another port of the same machine included, and host names other than
loopback or an IP are refused (DNS rebinding). To drive it from another origin, list it: `WEIGHTSMITH_ALLOW_ORIGINS=https://lab.example,http://10.0.0.7:5173`.
