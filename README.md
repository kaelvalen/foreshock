<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web/logo.png">
  <img src="web/logo-on-light.png" alt="" width="64">
</picture>

# Weightsmith

Draw a model architecture as a graph, read the PyTorch it generates, and train it on your own GPU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/canvas-dark.png">
  <img src="docs/images/canvas-light.png" alt="The Weightsmith canvas: a transformer block with its residual connections, tensor shapes on every edge, and the attention node's parameters open in the inspector">
</picture>

Shapes are inferred on every connection as you build, so a mismatch shows up on the canvas before anything runs. The
library has 155 node types and 22 complete models, from LeNet-5 to Mixtral 8×7B. Where a parameter count has been
published for one of them (11 models), the graph matches it exactly.

## Install

You need [uv](https://docs.astral.sh/uv/), [pnpm](https://pnpm.io/installation) and Node 22 or later. Training uses an
NVIDIA GPU when there is one and the CPU otherwise.

```bash
git clone https://github.com/kaelvalen/weightsmith
cd weightsmith
scripts/dev.sh serve
```

The first start downloads PyTorch and builds the canvas. Then open <http://127.0.0.1:7860>, go to **Model** and press
**Run**: a small example with its own data is already loaded. The models under **Projects** need a data source, which
you choose in the **Data** stage.

To try it without the canvas, train a small transformer that learns to reverse a sequence (its data is generated, so
there is nothing to download):

```bash
uv run weightsmith train examples/transformer_reverse.job.json
```

## The code is yours to read

The graph compiles to a plain `model.py`. Each line names the node it came from and the shape it produces, and clicking
a line selects that node. `weightsmith compile` writes the model, training script and data loader to a directory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/code-dark.png">
  <img src="docs/images/code-light.png" alt="The generated PyTorch for the same transformer block, with the attention node's two lines highlighted">
</picture>

If a layer you need is not in the library, write it as a Python node.

## When the loss spikes

Every run records gradient, weight and activation statistics per layer. After a spike, the nodes are tinted by how far
their layers drifted from normal, and the one that crossed the threshold first is outlined. Tick several runs and
**Compare** shows the step where their curves part and the setting that separates the ones that blew up.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/diagnosis-dark.png">
  <img src="docs/images/diagnosis-light.png" alt="The same model after a run at learning rate 3e-2 without gradient clipping: drifted nodes are red and the encoder block is outlined as the first to cross">
</picture>

The recorder is [trainscope](trainscope/README.md), which also works in your own training loop: `pip install trainscope`.

Before you leave a run overnight, the **Train** stage can try the job for up to five minutes with
[goodnight](https://github.com/kaelvalen/goodnight), looking for NaNs, divergence and growing memory.

## Fine-tune a pretrained model

```bash
uv run weightsmith import Qwen/Qwen2.5-1.5B-Instruct
```

The model opens as a project with its real weights. Add LoRA, press Run, and compare answers with and without the
adapter; Qwen2.5-1.5B with LoRA fits in 8 GB of GPU memory. Llama, Mistral, Qwen2, Qwen3, Mixtral, GPT-2, BERT, MPNet
and Mamba checkpoints import, and all but Mixtral and GPT-2 can be exported back to Hugging Face format.
[What the importer covers](importers/README.md)

## Limits

Weightsmith is at 0.1.0 and runs from a clone; it is not on PyPI. It is built for one person on one machine: the daemon
executes training code and answers only local browsers unless you
[allow another origin](docs/guide.md#reaching-the-daemon-from-another-machine). Mamba and mixture-of-experts layers run
without fused CUDA kernels.

## Documentation

- [Using Weightsmith](docs/guide.md): the stages, shortcuts, diagnosis and the command line
- [Architecture](docs/architecture.md): how the graph, validator, code generator and daemon fit together, and how to run the tests
- [Decisions](docs/decisions.md): why it is built this way, with measurements

## License

[MIT](LICENSE)
