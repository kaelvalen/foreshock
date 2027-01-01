<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/richoch-et/foreshock/main/web/logo.svg">
    <img src="https://raw.githubusercontent.com/richoch-et/foreshock/main/web/logo-on-light.svg" alt="" width="96">
  </picture>
</p>

<h1 align="center">Foreshock</h1>

Draw a model architecture as a graph, read the PyTorch it generates, and train it on your own GPU. When the loss blows
up, Foreshock names the node that broke first.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/diagnosis-dark.png">
  <img src="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/diagnosis-light.png" alt="The Diagnose view after a transformer's loss became NaN at step 173. It reads: norm broke first, its weights changed 1.2-fold in one update, at step 111. Give it a smaller learning rate, or clip the gradient.">
</picture>

The run above trained with SGD while the learning rate climbed towards 2. Its loss became NaN at step 173, but the last
LayerNorm had already jumped at step 111.

To measure how often the answer is right, [a benchmark](https://github.com/richoch-et/foreshock/blob/main/scripts/bench_diagnosis.py) breaks one node on purpose in small
models: weights scaled up, a learning rate raised 100×, a NaN in one output. The loss failed in 152 of 192 such runs,
and Foreshock named the broken node in 145 of them (95%). Recording costs 4% of the step time on GPT-2 small.
[How it works and what it gets wrong](https://github.com/richoch-et/foreshock/blob/main/docs/decisions.md#which-node-broke-first)

## Install

You need [uv](https://docs.astral.sh/uv/). Training uses an NVIDIA GPU when there is one and the CPU otherwise.

```bash
uv tool install foreshock
foreshock serve
```

The install downloads PyTorch, which is several gigabytes with its CUDA libraries. Then open <http://127.0.0.1:7860>, go
to **Model** and press **Run**: a small example with its own data is already loaded. The MNIST models under **Projects**
fetch their data by themselves; for the others you choose a source in the **Data** stage.

To run from a clone you also need [pnpm](https://pnpm.io/installation) and Node 22 or later:

```bash
git clone https://github.com/richoch-et/foreshock
cd foreshock
scripts/dev.sh serve
```

In a clone, put `uv run` in front of the `foreshock` commands below.

## Build the model on a canvas

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/canvas-dark.png">
  <img src="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/canvas-light.png" alt="The Foreshock canvas: a transformer block with its residual connections, tensor shapes on every edge, and the attention node's parameters open in the inspector">
</picture>

Shapes are inferred on every connection as you build, so a mismatch shows up on the canvas before anything runs. The
library has 179 node types and 22 complete models, from LeNet-5 to Mixtral 8×7B. Where a parameter count has been
published for one of them (11 models), the graph matches it exactly.

## The code is yours to read

The graph compiles to a plain `model.py`. Each line names the node it came from and the shape it produces, and clicking
a line selects that node. `foreshock compile` writes the model, training script and data loader to a directory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/code-dark.png">
  <img src="https://raw.githubusercontent.com/richoch-et/foreshock/main/docs/images/code-light.png" alt="The generated PyTorch for the same transformer block, with the attention node's two lines highlighted">
</picture>

If a layer you need is not in the library, write it as a Python node.

## Compare runs over seeds

A sweep can repeat each setup over several seeds. **Compare** then shows the mean and spread of every setup and calls one
better only when the difference is larger than the seeds alone explain. For runs that blew up, it shows the step where
their curves part and the setting they share.

The recorder behind the diagnosis is [trainscope](https://github.com/richoch-et/foreshock/blob/main/trainscope/README.md), which also works in your own training loop:
`pip install trainscope`. Before you leave a run overnight, the **Train** stage can try the job for up to five minutes
with [goodnight](https://github.com/kaelvalen/goodnight), looking for NaNs, divergence and growing memory.

## Train on another machine

```bash
foreshock remote user@gpu-box
```

This starts Foreshock on a machine you reach over SSH and opens its canvas in your browser here. Runs go on when the
connection closes. [Details](https://github.com/richoch-et/foreshock/blob/main/docs/guide.md#training-on-another-machine)

## Fine-tune a pretrained model

```bash
foreshock import Qwen/Qwen2.5-1.5B-Instruct
```

The model opens as a project with its real weights. Add LoRA, press Run, and compare answers with and without the
adapter; Qwen2.5-1.5B with LoRA fits in 8 GB of GPU memory. Llama, Mistral, Qwen2, Qwen3, Mixtral, GPT-2, BERT, MPNet
and Mamba checkpoints import, and all but Mixtral and GPT-2 can be exported back to Hugging Face format.
[What the importer covers](https://github.com/richoch-et/foreshock/blob/main/docs/importers.md)

## Limits

Foreshock is built for one person. The daemon runs training code and has no password: it answers only the browser on
the same machine unless you [allow another origin](https://github.com/richoch-et/foreshock/blob/main/docs/guide.md#reaching-the-daemon-from-another-machine), and on a
machine shared with others `foreshock remote` is the safe way to run it, because its socket is private to you. On
Windows, PyPI's PyTorch has no GPU support, and Foreshock has been tested only on Linux. Mamba and mixture-of-experts
layers run without fused CUDA kernels.

## Documentation

- [Using Foreshock](https://github.com/richoch-et/foreshock/blob/main/docs/guide.md): the stages, shortcuts, diagnosis and the command line
- [Architecture](https://github.com/richoch-et/foreshock/blob/main/docs/architecture.md): how the graph, validator, code generator and daemon fit together, and how to run the tests
- [Decisions](https://github.com/richoch-et/foreshock/blob/main/docs/decisions.md): why it is built this way, with measurements

## License

[MIT](https://github.com/richoch-et/foreshock/blob/main/LICENSE)
