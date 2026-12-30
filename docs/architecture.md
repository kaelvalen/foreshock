# Architecture

```
canvas (web/)  ──writes──▶  Graph IR (schema/)  ◀──reads──  core/ validator + shape inference
                                │                           codegen/ IR → model.py / train.py
                                └──── job spec ────────────▶ runtime/ daemon → train.py subprocess
                                                                 │ WebSocket (sequence-numbered)
canvas ◀──────────── metrics / logs / status ────────────────────┘   SQLite + file system
```

The Python side is one package, `src/weightsmith/`:

| Subpackage | Contents |
| --- | --- |
| `schema/` | IR JSON Schema (the TS types are generated from it: `web/src/ir/schema.gen.ts`) |
| `core/` | IR loading, migration, canonical form + hash, node registry, validator, shape inference, diff, bulk selection, Python node sandbox |
| `codegen/` | IR → readable PyTorch; `train.py` / `data.py` templates; meta-device smoke test |
| `runtime/` | FastAPI daemon, job queue, pause/resume/stop/checkpoint, experiment store, ablation, export, CLI |
| `importers/` | [Hugging Face importer](importers.md): llama, mistral, qwen2, qwen3, mixtral, gpt2, bert, mpnet, mamba, each tested for equivalence with transformers |

Around it:

| Directory | Contents |
| --- | --- |
| `web/` | React Flow canvas, inspector, Cmd+K palette, metrics/comparison/code views |
| `examples/` | Reference graphs + jobs (MNIST MLP, MLP + LoRA, Transformer, Python node) |
| `tests/` | core, codegen snapshots, sandbox, daemon end to end, TS cross-test fixtures |
| `trainscope/` | [trainscope](../trainscope/README.md): training recording and spike diagnosis; a uv workspace member and its own package on PyPI (`pip install trainscope`) |

**One validator.** Shape inference and the validator live in Python (`src/weightsmith/core/`). The canvas uses a TS
mirror (`web/src/ir/analyze.ts`) for instant feedback; on every change the mirror is tested
against fixtures that `scripts/gen_fixtures.py` generates from Python (`web/src/ir/cross.test.ts`,
`tests/test_cross_ts.py`). When they disagree, the daemon's analysis wins and the canvas prefers it.

## Working on Weightsmith

```bash
scripts/dev.sh              # daemon on :7860, Vite on :5173 with hot reload
scripts/check.sh            # every test, typecheck, build and the browser scenarios
scripts/e2e.sh              # the browser scenarios alone (needs Chrome or Chromium)
```

[`decisions.md`](decisions.md) records why it is built this way, with measurements and limits.
