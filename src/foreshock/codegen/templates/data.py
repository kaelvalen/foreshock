"""Data pipeline: source → preprocessing → train/val split.

Copied verbatim into every run folder by Foreshock; it only depends on
PyTorch and NumPy (plus pandas/pyarrow, Pillow or `datasets` for those sources).

Every sample is a dict of tensors keyed by dataset field (x, y, ...). Model
inputs are matched by field name, so `model(**batch)` just works.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import os
import re
import struct
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

CACHE = Path(os.environ.get("FORESHOCK_CACHE", Path.home() / ".cache" / "foreshock"))

MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


class TensorDict(Dataset):
    def __init__(self, fields: dict[str, torch.Tensor]):
        n = {len(v) for v in fields.values()}
        assert len(n) == 1, f"fields have different lengths: { {k: len(v) for k, v in fields.items()} }"
        self.fields = fields
        self.n = n.pop()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.fields.items()}


class TokenWindows(Dataset):
    """Next-token windows over a flat token file (nanoGPT's train.bin), read through a memory map.

    Window i is tokens[i*T : i*T+T] as x and the same span shifted by one as y; nothing is loaded up
    front, so the file can be far larger than memory.
    """

    DTYPES = ("uint16", "uint32", "int32", "int64")

    def __init__(self, cfg: dict):
        dtype = cfg.get("dtype", "uint16")
        if dtype not in self.DTYPES:
            raise ValueError(f"tokens: dtype must be one of {', '.join(self.DTYPES)}, not {dtype!r}")
        self.ids = np.memmap(_uri_path(cfg["uri"]), dtype=dtype, mode="r")
        self.t = int(cfg.get("length", 128))
        self.n = max((len(self.ids) - 1) // self.t, 0)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)
        w = torch.from_numpy(self.ids[i * self.t : (i + 1) * self.t + 1].astype(np.int64))
        return {"x": w[:-1], "y": w[1:]}


# ------------------------------------------------------------------- sources


_MD_LINK_RE = re.compile(r"^\[[^\]]*\]\(([^)\s]+)\)$")


def _clean_uri(uri: str) -> str:
    s = str(uri).strip()
    m = _MD_LINK_RE.match(s)
    return m.group(1).strip() if m else s


def _is_url(uri: str) -> bool:
    s = _clean_uri(uri)
    return s.startswith("http://") or s.startswith("https://")


def _uri_path(uri: str) -> Path:
    s = _clean_uri(uri)
    if s.startswith("http://") or s.startswith("https://"):
        parsed = urllib.parse.urlparse(s)
        base = Path(parsed.path).name or "data"
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base)[:64]
        digest = hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
        return _download(s, CACHE / "urls" / f"{digest}_{safe}")
    if s.startswith("file://"):
        s = s[len("file://") :]
    return Path(os.path.expanduser(s))


def _ssl_context():
    import ssl

    for cafile in (os.environ.get("SSL_CERT_FILE"), "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
        if cafile and Path(cafile).exists():
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(url, context=_ssl_context(), timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def _mnist(cfg: dict) -> dict[str, torch.Tensor]:
    root = CACHE / "mnist"
    files = {k: _download(MNIST_MIRROR + v, root / v) for k, v in MNIST_FILES.items()}

    def idx(path: Path) -> np.ndarray:
        with gzip.open(path, "rb") as f:
            data = f.read()
        _, _, dtype, ndim = struct.unpack(">BBBB", data[:4])
        dims = struct.unpack(">" + "I" * ndim, data[4 : 4 + 4 * ndim])
        return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)

    x = np.concatenate([idx(files["train_x"]), idx(files["test_x"])])
    y = np.concatenate([idx(files["train_y"]), idx(files["test_y"])])
    limit = cfg.get("limit")
    if limit:
        x, y = x[:limit], y[:limit]
    return {"x": torch.from_numpy(x.copy()).float().div_(255).unsqueeze(1), "y": torch.from_numpy(y.copy()).long()}


def _synthetic(cfg: dict) -> dict[str, torch.Tensor]:
    """Deterministic toy tasks, for smoke tests and demos.

    classification: Gaussian clusters, x [dim] → y in [0, classes)
    reverse:        token sequences, y is x reversed (needs attention)
    """
    g = torch.Generator().manual_seed(cfg.get("seed", 0))
    n = cfg.get("n", 4096)
    kind = cfg.get("kind", "classification")
    if kind == "classification":
        dim, classes = cfg.get("dim", 32), cfg.get("classes", 4)
        centers = torch.randn(classes, dim, generator=g) * 2
        y = torch.randint(0, classes, (n,), generator=g)
        x = centers[y] + torch.randn(n, dim, generator=g)
        return {"x": x, "y": y}
    if kind == "reverse":
        t, vocab = cfg.get("length", 16), cfg.get("vocab", 16)
        x = torch.randint(0, vocab, (n, t), generator=g)
        return {"x": x, "y": x.flip(1)}
    raise ValueError(f"unknown synthetic kind {kind!r}")


def _pack_lm_ids(ids: list[int], length: int, limit: int | None = None) -> dict[str, torch.Tensor]:
    """Slice a flat token-id sequence into non-overlapping next-token windows [N, length]."""
    t = int(length)
    n = (len(ids) - 1) // t
    if limit:
        n = min(n, int(limit))
    if n <= 0:
        raise ValueError(f"text has only {len(ids)} tokens, need at least {t + 1} for length={t}")
    buf = torch.tensor(ids[: n * t + 1], dtype=torch.long)
    return {"x": buf[:-1].view(n, t), "y": buf[1:].view(n, t)}


def _encode_texts_for_lm(texts: list[str], cfg: dict) -> dict[str, torch.Tensor]:
    length = int(cfg.get("length", 128))
    limit = cfg.get("limit")
    need = (int(limit) * length + 1) if limit else None
    if cfg.get("tokenizer"):
        tok = tokenizer({"data": cfg})
        eos = tok.eos_token_id
        ids: list[int] = []
        # Tokenize in pieces to avoid single-sequence max-length warnings on large corpora
        for text in texts:
            if not text:
                continue
            for i in range(0, len(text), 32768):
                chunk = tok.encode(text[i : i + 32768], add_special_tokens=False)
                ids.extend(chunk)
                if need and len(ids) >= need:
                    break
            if eos is not None:
                ids.append(int(eos))
            if need and len(ids) >= need:
                break
        return _pack_lm_ids(ids, length, limit)

    joined = "\n".join(t for t in texts if t)
    if need and len(joined) > need:
        joined = joined[: need + length]
    vocab = sorted(set(joined))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = [stoi[c] for c in joined]
    return _pack_lm_ids(ids, length, limit)


def _text(cfg: dict) -> dict[str, torch.Tensor]:
    """Language modelling from a text file or HTTP(S) URL: character-level, or BPE when `tokenizer` is set."""
    text = _uri_path(cfg["uri"]).read_text(encoding="utf-8")
    return _encode_texts_for_lm([text], cfg)


def _tokens(cfg: dict) -> dict[str, torch.Tensor]:
    """The first `limit` windows of a token file as tensors (the preview); training reads TokenWindows lazily."""
    ds = TokenWindows(cfg)
    rows = [ds[i] for i in range(min(cfg.get("limit") or len(ds), len(ds)))]
    return {k: torch.stack([r[k] for r in rows]) if rows else torch.zeros(0, ds.t, dtype=torch.long) for k in ("x", "y")}


def _columns(df, fields: dict) -> dict[str, torch.Tensor]:
    out = {}
    for f, cols in fields.items():
        sel = df[cols if isinstance(cols, list) else [cols]].to_numpy()
        if not isinstance(cols, list):
            sel = sel[:, 0]
        t = torch.from_numpy(np.ascontiguousarray(sel))
        out[f] = t.long() if t.dtype in (torch.int32, torch.int64) else t.float()
    return out


def _csv(cfg: dict) -> dict[str, torch.Tensor]:
    import pandas as pd

    return _columns(pd.read_csv(_uri_path(cfg["uri"])), cfg["fields"])


def _parquet(cfg: dict) -> dict[str, torch.Tensor]:
    import pandas as pd

    return _columns(pd.read_parquet(_uri_path(cfg["uri"])), cfg["fields"])


def _safetensors(cfg: dict) -> dict[str, torch.Tensor]:
    """One tensor per field, samples first: precomputed features (frozen layers run once, not every step)."""
    from safetensors.torch import load_file

    return load_file(str(_uri_path(cfg["uri"])))


def _is_pil_image(val) -> bool:
    return hasattr(val, "convert") and hasattr(val, "size") and hasattr(val, "mode")


def _pil_to_tensor(vals: list, cfg: dict) -> torch.Tensor:
    size = cfg.get("size")
    mode = cfg.get("mode")
    out = []
    for img in vals:
        if mode:
            img = img.convert(mode)
        elif img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        if size:
            wh = (int(size[1]), int(size[0])) if isinstance(size, (list, tuple)) else (int(size), int(size))
            img = img.resize(wh)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[:, :, None]
        out.append(arr.transpose(2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(np.stack(out)))


def _infer_hf_fields(rows: list[dict]) -> tuple[str, dict[str, str]]:
    """Guess task + field mapping from the first row when the user leaves `fields` blank."""
    sample = rows[0]
    cols = list(sample.keys())
    img_col = next((c for c in ("image", "img", "pixel_values") if c in sample and _is_pil_image(sample[c])), None)
    if img_col is None:
        img_col = next((c for c in cols if _is_pil_image(sample[c])), None)
    lbl_col = next((c for c in ("label", "labels", "fine_label", "target", "y") if c in sample), None)
    if img_col is not None:
        return "raw", ({"x": img_col, "y": lbl_col} if lbl_col else {"x": img_col})
    txt_col = next((c for c in ("text", "content", "story", "sentence", "document", "review", "prompt") if c in sample and isinstance(sample[c], str)), None)
    if txt_col is None:
        txt_col = next((c for c in cols if isinstance(sample[c], str)), None)
    if txt_col is not None:
        if lbl_col is not None and lbl_col != txt_col:
            return "classify", {"x": txt_col, "y": lbl_col}
        return "lm", {"x": txt_col}
    if "x" in sample and "y" in sample:
        return "raw", {"x": "x", "y": "y"}
    raise ValueError(f"hf: set `fields` JSON to map columns ({', '.join(cols)}) to inputs")


def _hf_rows(cfg: dict) -> list[dict]:
    try:
        import datasets
    except ImportError as e:
        raise ImportError("hf source requires `datasets`: install with `pip install 'foreshock[data]'`") from e

    uri = _clean_uri(cfg["uri"])
    subset = cfg.get("subset") or None
    split = cfg.get("split_name") or "train"
    limit = int(cfg["limit"]) if cfg.get("limit") else None
    want_stream = bool(cfg.get("streaming")) or limit is not None

    if want_stream:
        try:
            ds = datasets.load_dataset(uri, subset, split=split, streaming=True)
            it = itertools.islice(ds, limit) if limit else ds
            rows = list(it)
            if rows:
                return rows
        except Exception:
            if cfg.get("streaming"):
                raise

    ds = datasets.load_dataset(uri, subset, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return [ds[i] for i in range(len(ds))]


def _hf_col_tensor(vals: list, field_name: str, cfg: dict) -> torch.Tensor:
    first = next((v for v in vals if v is not None), None)
    if first is None:
        raise ValueError(f"hf: column for field {field_name!r} has no values")
    if _is_pil_image(first):
        return _pil_to_tensor(vals, cfg)
    if isinstance(first, str):
        # String labels → sorted class indices; string inputs require a tokenizer or task="lm"
        if field_name != "x":
            classes = sorted(set(vals))
            idx = {c: i for i, c in enumerate(classes)}
            return torch.tensor([idx[v] for v in vals], dtype=torch.long)
        raise ValueError(
            f"hf: field {field_name!r} is text; set `task` to 'lm' (character or BPE) or set `tokenizer` (e.g. gpt2)"
        )
    arr = np.stack([np.asarray(v) for v in vals])
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.dtype in (torch.int32, torch.int64, torch.uint8, torch.int16) and (field_name != "x" or t.ndim == 2):
        return t.long()
    return t.float()


def _hf(cfg: dict) -> dict[str, torch.Tensor]:
    """Load a Hugging Face dataset: text LM (char/BPE), text classification, PIL images, or numeric arrays."""
    rows = _hf_rows(cfg)
    if not rows:
        raise ValueError("hf: dataset split is empty")

    task = cfg.get("task") or "auto"
    fields = cfg.get("fields")
    if not fields:
        guessed_task, fields = _infer_hf_fields(rows)
        if task == "auto":
            task = guessed_task
    elif task == "auto":
        x_col = fields.get("x")
        if isinstance(x_col, str) and x_col in rows[0] and isinstance(rows[0][x_col], str):
            task = "classify" if "y" in fields else "lm"
        else:
            task = "raw"

    if task == "lm":
        col = fields.get("x") if isinstance(fields, dict) else None
        if not col:
            _, inferred = _infer_hf_fields(rows)
            col = inferred["x"]
        texts = [str(r[col]) for r in rows if r.get(col)]
        return _encode_texts_for_lm(texts, cfg)

    if task == "classify":
        x_col = fields["x"]
        tok = tokenizer({"data": cfg})
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        max_len = int(cfg.get("length") or cfg.get("max_length") or 128)
        enc = tok(
            [str(r[x_col]) for r in rows],
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        out: dict[str, torch.Tensor] = {"x": enc["input_ids"].long(), "mask": enc["attention_mask"].long()}
        for f, col in fields.items():
            if f == "x":
                continue
            out[f] = _hf_col_tensor([r[col] for r in rows], f, cfg)
        return out

    out = {}
    for f, col in fields.items():
        if isinstance(col, list):
            arr = np.stack([[r[c] for c in col] for r in rows])
            t = torch.from_numpy(np.ascontiguousarray(arr))
            out[f] = t.float()
        else:
            out[f] = _hf_col_tensor([r[col] for r in rows], f, cfg)
    return out


def inspect_hf(cfg: dict) -> dict:
    """Fast metadata lookup for a Hugging Face dataset: subsets, splits, and sample column types."""
    try:
        import datasets
    except ImportError as e:
        raise ImportError("hf source requires `datasets`: install with `pip install 'foreshock[data]'`") from e

    uri = _clean_uri(cfg["uri"])
    if not uri:
        raise ValueError("enter a Hugging Face dataset id first (e.g. wikitext, uoft-cs/cifar10)")
    subsets: list[str] = []
    try:
        subsets = list(datasets.get_dataset_config_names(uri))
    except Exception:
        subsets = []
    subset = cfg.get("subset") or (subsets[0] if len(subsets) == 1 else None)
    splits: list[str] = []
    try:
        splits = list(datasets.get_dataset_split_names(uri, subset))
    except Exception:
        splits = []
    split = cfg.get("split_name") or (splits[0] if splits else "train")
    ds = datasets.load_dataset(uri, subset, split=split, streaming=True)
    row = next(iter(ds), None)
    cols = []
    if row:
        for name, val in row.items():
            if _is_pil_image(val):
                kind = f"image {val.size[0]}×{val.size[1]} {val.mode}"
                sample = f"PIL {val.mode}"
            elif isinstance(val, str):
                kind = "text"
                sample = val[:60].replace("\n", " ") + ("…" if len(val) > 60 else "")
            elif isinstance(val, (int, np.integer)):
                kind = "int"
                sample = str(int(val))
            elif isinstance(val, (float, np.floating)):
                kind = "float"
                sample = f"{float(val):.4g}"
            else:
                arr = np.asarray(val)
                kind = f"array {list(arr.shape)} {arr.dtype}"
                sample = str(val)[:60]
            cols.append({"name": name, "kind": kind, "sample": sample})
    return {"ok": True, "uri": uri, "subsets": subsets, "splits": splits, "split": split, "subset": subset, "columns": cols}


def _imagefolder(cfg: dict) -> dict[str, torch.Tensor]:
    from PIL import Image

    root = _uri_path(cfg["uri"])
    size = cfg.get("size", 32)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    xs, ys = [], []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).iterdir()):
            img = Image.open(p).convert(cfg.get("mode", "RGB")).resize((size, size))
            arr = np.asarray(img, dtype=np.float32) / 255
            xs.append(arr.reshape(size, size, -1).transpose(2, 0, 1))
            ys.append(ci)
    return {"x": torch.from_numpy(np.stack(xs)), "y": torch.tensor(ys)}


def tokenizer(cfg: dict):
    from transformers import AutoTokenizer

    name = cfg["data"].get("tokenizer")
    if not name:
        raise ValueError("this job needs data.tokenizer (a Hugging Face tokenizer name or path)")
    return AutoTokenizer.from_pretrained(os.path.expanduser(name))


def _ids(enc) -> list[int]:
    enc = enc["input_ids"] if hasattr(enc, "keys") else enc
    return list(enc[0] if enc and isinstance(enc[0], list) else enc)


def chat_prompt_ids(tok, prompt: str, system: str | None = None) -> torch.Tensor:
    """A user turn (and optional system turn) ready for the assistant's answer."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return torch.tensor(_ids(tok.apply_chat_template(msgs, add_generation_prompt=True)), dtype=torch.long)


def _records(cfg: dict) -> list[dict]:
    if cfg.get("records"):
        return list(cfg["records"])
    lines = _uri_path(cfg["uri"]).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _sft(cfg: dict) -> dict[str, torch.Tensor]:
    """Chat fine-tuning pairs: loss only on the answer. Records: {prompt, completion, system?}.

    x is the conversation without its last token, y the next tokens with -100 on the
    prompt and the padding, so CrossEntropy (ignore_index -100) scores the answer alone.
    """
    tok = tokenizer({"data": cfg})
    pairs = [_chat_answer(tok, r, cfg, r["completion"]) for r in _records(cfg)]
    x, y = _padded(tok, pairs)
    repeat = cfg.get("repeat", 1)  # e.g. 16 passes over the same pairs, in order
    return {"x": x.repeat(repeat, 1), "y": y.repeat(repeat, 1)}


def _chat_answer(tok, r: dict, cfg: dict, answer: str) -> tuple[list[int], list[int]]:
    """(input ids, next-token labels) for a prompt and its answer; -100 on the prompt."""
    sys_msg = r.get("system", cfg.get("system"))
    msgs = ([{"role": "system", "content": sys_msg}] if sys_msg else []) + [{"role": "user", "content": r["prompt"]}]
    prompt = _ids(tok.apply_chat_template(msgs, add_generation_prompt=True))
    full = _ids(tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}]))
    labels = [-100] * len(prompt) + full[len(prompt) :]
    return full[:-1], labels[1:]


def _padded(tok, pairs: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(x) for x, _ in pairs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    x = torch.full((len(pairs), width), pad, dtype=torch.long)
    y = torch.full((len(pairs), width), -100, dtype=torch.long)
    for i, (a, b) in enumerate(pairs):
        x[i, : len(a)] = torch.tensor(a)
        y[i, : len(b)] = torch.tensor(b)
    return x, y


def _preference(cfg: dict) -> dict[str, torch.Tensor]:
    """Preference pairs for DPO / IPO / SimPO. Records: {prompt, chosen, rejected, system?,
    ref_chosen?, ref_rejected?} → x, y of B×2×T (chosen first; y is -100 on the prompt and padding),
    and ref, B×2, when every record carries the reference model's sequence log-probabilities."""
    tok = tokenizer({"data": cfg})
    rows = _records(cfg)
    x, y = _padded(tok, [_chat_answer(tok, r, cfg, r[k]) for r in rows for k in ("chosen", "rejected")])
    out = {"x": x.view(len(rows), 2, -1), "y": y.view(len(rows), 2, -1)}
    if all("ref_chosen" in r and "ref_rejected" in r for r in rows):
        out["ref"] = torch.tensor([[r["ref_chosen"], r["ref_rejected"]] for r in rows], dtype=torch.float32)
    repeat = cfg.get("repeat", 1)
    return {k: v.repeat(repeat, *([1] * (v.dim() - 1))) for k, v in out.items()}


def _triplets(cfg: dict) -> dict[str, torch.Tensor]:
    """Contrastive training texts: records {anchor, positive, negative} → x, mask of B×3×T."""
    tok = tokenizer({"data": cfg})
    rows = _records(cfg)
    texts = [t for r in rows for t in (r["anchor"], r["positive"], r["negative"])]
    enc = tok(texts, padding=True, truncation=True, max_length=cfg.get("max_length", 128), return_tensors="pt")
    n = len(rows)
    return {"x": enc["input_ids"].view(n, 3, -1), "mask": enc["attention_mask"].view(n, 3, -1)}


SOURCES = {
    "mnist": _mnist,
    "synthetic": _synthetic,
    "text": _text,
    "tokens": _tokens,
    "csv": _csv,
    "parquet": _parquet,
    "safetensors": _safetensors,
    "hf": _hf,
    "imagefolder": _imagefolder,
    "sft": _sft,
    "triplets": _triplets,
    "preference": _preference,
}


# ------------------------------------------------------------- preprocessing


def _preprocess(fields: dict[str, torch.Tensor], steps: list[dict]) -> dict[str, torch.Tensor]:
    for s in steps:
        f = s.get("field", "x")
        op = s["op"]
        if op == "normalize":
            fields[f] = (fields[f] - s["mean"]) / s["std"]
        elif op == "standardize":
            x = fields[f]
            fields[f] = (x - x.mean(0)) / (x.std(0) + 1e-8)
        elif op == "scale":
            fields[f] = fields[f] * s["factor"]
        elif op == "flatten":
            fields[f] = fields[f].flatten(1)
        elif op == "cast":
            fields[f] = fields[f].to({"f32": torch.float32, "i64": torch.long}[s["dtype"]])
        else:
            raise ValueError(f"unknown preprocessing op {op!r}")
    return fields


def _fit_inputs(fields: dict[str, torch.Tensor], inputs: dict) -> dict[str, torch.Tensor]:
    """Match each field to the per-sample shape its graph Input declares (reshape if sizes agree)."""
    for f, spec in inputs.items():
        if f not in fields:
            raise KeyError(f"dataset has no field {f!r} (has: {', '.join(fields)})")
        want = spec.get("shape")
        x = fields[f]
        if want and all(isinstance(d, int) for d in want) and list(x.shape[1:]) != list(want):
            if math.prod(x.shape[1:]) == math.prod(want):
                fields[f] = x.reshape(len(x), *want)
            else:
                raise ValueError(f"field {f!r} has per-sample shape {list(x.shape[1:])}, graph expects {want}")
        dtype = spec.get("dtype")
        if dtype in ("i64", "i32"):
            fields[f] = fields[f].long()
        elif dtype in ("f32", "f16", "bf16"):
            fields[f] = fields[f].to({"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[dtype])
    return fields


def build(cfg: dict) -> tuple[Dataset, Dataset]:
    data = cfg["data"]
    split = data.get("split", {})
    if data["source"] == "tokens":
        # lazy, and split by position: the last `val` share is validation. A permutation would be a
        # list of every window index, which is gigabytes for a large corpus; ranges cost nothing.
        ds = TokenWindows(data)
        n_val = int(len(ds) * split.get("val", 0.1))
        return Subset(ds, range(len(ds) - n_val)), Subset(ds, range(len(ds) - n_val, len(ds)))
    fields = SOURCES[data["source"]](data)
    fields = _preprocess(fields, data.get("preprocess", []))
    fields = _fit_inputs(fields, data.get("inputs", {}))
    keep = set(data.get("inputs", {})) | set(data.get("targets", []))
    fields = {k: v for k, v in fields.items() if not keep or k in keep}
    ds = TensorDict(fields)
    n_val = int(len(ds) * split.get("val", 0.1))
    if split.get("tail"):  # the file's last rows are validation, e.g. a held-out set appended by the exporter
        rows = range(len(ds) - n_val)
        if split.get("order"):  # a JSON list of row numbers: training order, rows may come back in later passes
            rows = json.loads(_uri_path(split["order"]).read_text())
            assert rows and 0 <= min(rows) and max(rows) < len(ds) - n_val, "split.order names rows outside the training part"
        return Subset(ds, rows), Subset(ds, range(len(ds) - n_val, len(ds)))
    perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(split.get("seed", 0))).tolist()
    # the permutation only picks the val samples; both sides keep the data's order, so shuffle: false trains in order
    return Subset(ds, sorted(perm[n_val:])), Subset(ds, sorted(perm[:n_val]))


def fingerprint(cfg: dict) -> str:
    """Content hash of the dataset: file bytes for file sources, the spec for generated ones."""
    data = dict(cfg["data"])
    h = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    src = data["source"]
    paths: list[Path] = []
    if src == "mnist":
        paths = [CACHE / "mnist" / v for v in MNIST_FILES.values()]
        if not all(p.exists() for p in paths):
            _mnist({"limit": 1})
    elif src in ("csv", "parquet", "safetensors", "text", "tokens") or (src in ("sft", "triplets", "preference") and data.get("uri")):
        paths = [_uri_path(data["uri"])]
    elif src == "imagefolder":
        paths = sorted(p for p in _uri_path(data["uri"]).rglob("*") if p.is_file())
    if data.get("split", {}).get("order"):
        paths.append(_uri_path(data["split"]["order"]))
    base = _uri_path(data["uri"]) if src == "imagefolder" else None
    for p in paths:
        # imagefolder labels are directory names, so the path relative to the root is part of the
        # content; the length prefixes keep name/bytes boundaries unambiguous
        name = (p.relative_to(base).as_posix() if base else p.name).encode()
        h.update(len(name).to_bytes(8, "little") + name + p.stat().st_size.to_bytes(8, "little"))
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()
