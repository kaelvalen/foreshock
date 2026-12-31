"""Data preview: fields, shapes and the checks against the graph's Inputs and loss targets."""

import json
from pathlib import Path

from foreshock.runtime.preview import preview

EX = Path(__file__).parent.parent / "examples"


def mlp(dim: int) -> dict:
    return {
        "schema": 1,
        "nodes": [
            {"id": "x", "type": "Input", "params": {"shape": ["B", dim], "dtype": "f32", "field": "x"}},
            {"id": "fc", "type": "Linear", "params": {"in": dim, "out": 4}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["x.out", "fc.in"], ["fc.out", "loss.logits"]],
    }


def test_fields_and_target():
    r = preview({"source": "synthetic", "dim": 16, "classes": 4}, mlp(16))
    assert r["ok"], r
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r["fields"]} == {"x": ([16], "f32"), "y": ([], "i64")}
    assert r["rows"] == 512 and r["capped"]
    assert [c["message"] for c in r["checks"]] == ["x → x", "y → loss target"]


def test_mismatch_names_the_input():
    r = preview({"source": "synthetic", "dim": 16}, mlp(32))
    assert not r["ok"]
    bad = [c for c in r["checks"] if not c["ok"]]
    assert bad[0]["node"] == "x" and bad[0]["have"] == [16]


def test_reshape_is_fine():
    g = json.loads((EX / "mnist_mlp.json").read_text())
    r = preview({"source": "synthetic", "dim": 784}, g)
    assert r["ok"], r


def test_data_errors_are_reported():
    r = preview({"source": "text", "uri": "/nonexistent.txt"}, None)
    assert not r["ok"] and "nonexistent" in r["error"]


def test_samples_stats_and_split():
    r = preview({"source": "synthetic", "dim": 4, "classes": 3, "n": 1000}, None)
    assert len(r["samples"]) == 5 and set(r["samples"][0]) == {"x", "y"}
    st = {f["name"]: f["stats"] for f in r["fields"]}
    assert st["x"]["nan"] == 0 and st["x"]["inf"] == 0 and st["x"]["min"] < st["x"]["max"]
    assert st["y"]["unique"] <= 3 and 0 <= st["y"]["min"] <= st["y"]["max"] <= 2
    assert r["split"] == {"train": 900, "val": 100, "exact": True}


def test_stats_count_non_finite():
    import torch

    from foreshock.runtime.preview import _stats

    s = _stats(torch.tensor([1.0, float("nan"), float("inf"), -2.0]))
    assert s == {"min": -2.0, "max": 1.0, "nan": 1, "inf": 1}


def lm(vocab: int = 16, length: int = 8) -> dict:
    """Token ids → Embedding → per-position logits, the shape of every language model here."""
    return {
        "schema": 1,
        "nodes": [
            {"id": "tokens", "type": "Input", "params": {"shape": ["B", length], "dtype": "i64", "field": "x"}},
            {"id": "emb", "type": "Embedding", "params": {"num": vocab, "dim": 8}},
            {"id": "head", "type": "Linear", "params": {"in": 8, "out": vocab}},
            {"id": "loss", "type": "CrossEntropy"},
        ],
        "edges": [["tokens.out", "emb.in"], ["emb.out", "head.in"], ["head.out", "loss.logits"]],
    }


def test_real_numbers_into_token_ids_are_an_error_with_a_fix():
    # classification data (Gaussian x, one label per sample) fed to a token model: both sides are wrong
    r = preview({"source": "synthetic", "dim": 8}, lm())
    assert not r["ok"]
    bad = {c["field"]: c for c in r["checks"] if not c["ok"]}
    assert "real numbers" in bad["x"]["message"] and bad["x"]["data_fix"]["patch"] == {"kind": "reverse", "length": 8, "vocab": 16}
    assert bad["y"]["node"] == "loss" and "target" in bad["y"]["message"]


def test_ids_past_the_embedding_and_the_classes_are_errors():
    r = preview({"source": "synthetic", "kind": "reverse", "length": 8, "vocab": 40}, lm(vocab=16))
    msgs = [c["message"] for c in r["checks"] if not c["ok"]]
    assert any("0…39" in m and "emb has 16 rows" in m for m in msgs)
    assert any("classes 0…39" in m and "loss scores 16" in m for m in msgs)


def test_matching_token_data_passes_and_preflight_agrees():
    from foreshock.runtime.preview import preflight

    data = {"source": "synthetic", "kind": "reverse", "length": 8, "vocab": 16}
    assert preview(data, lm())["ok"]
    assert preflight(data, lm()) == []
    assert preflight({"source": "synthetic", "dim": 8}, lm())  # the daemon refuses it before queueing


def test_crash_explanations():
    from foreshock.runtime.jobs import explain_crash

    gather = "IndexKernelUtils.cu:16: vectorized_gather_kernel: Assertion `ind >=0 && ind < ind_dim_size && \"oob\"` failed."
    assert "Embedding" in explain_crash([gather])
    assert "target class" in explain_crash(["Loss.cu:242: Assertion `t >= 0 && t < n_classes` failed."])
    assert explain_crash(["Segmentation fault"]) is None


def test_text_downloads_http_url_and_cleans_markdown_links(tmp_path, monkeypatch):
    import http.server
    import threading

    from foreshock.runtime.preview import _data

    d = _data()
    monkeypatch.setattr(d, "CACHE", tmp_path)

    payload = b"to be or not to be, that is the question.\n" * 20

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/tiny.txt"
        md_link = f"[{url}]({url})"
        r = preview({"source": "text", "uri": md_link, "length": 16}, None)
        assert r["ok"], r
        assert {f["name"]: (f["shape"], f["dtype"]) for f in r["fields"]} == {"x": ([16], "i64"), "y": ([16], "i64")}
        assert r["rows"] > 10
        assert (tmp_path / "urls").exists()
    finally:
        srv.shutdown()


def test_hf_text_lm_classify_vision_and_inspect(monkeypatch):
    import sys
    import types

    import numpy as np
    import torch

    from foreshock.runtime.preview import _data, inspect_hf

    d = _data()

    class FakeImage:
        def __init__(self, w: int, h: int, mode: str = "RGB"):
            self.size = (w, h)
            self.mode = mode
            self._arr = np.full((h, w, 3 if mode == "RGB" else 1), 128, dtype=np.uint8)

        def convert(self, mode: str):
            return FakeImage(self.size[0], self.size[1], mode)

        def resize(self, wh: tuple[int, int]):
            return FakeImage(wh[0], wh[1], self.mode)

        def __array__(self, dtype=None):
            arr = self._arr[:, :, 0] if self.mode == "L" else self._arr
            return arr.astype(dtype) if dtype else arr

    class FakeTok:
        eos_token_id = 0
        pad_token_id = 0
        eos_token = "<eos>"
        pad_token = "<pad>"

        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) % 32 + 1 for c in text]

        def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
            ids = torch.zeros((len(texts), max_length), dtype=torch.long)
            mask = torch.zeros((len(texts), max_length), dtype=torch.long)
            for i, s in enumerate(texts):
                toks = self.encode(s)[:max_length]
                ids[i, : len(toks)] = torch.tensor(toks)
                mask[i, : len(toks)] = 1
            return {"input_ids": ids, "attention_mask": mask}

    datasets_map = {
        "fake/stories": [{"text": "once upon a time there was a small model " * 6} for _ in range(8)],
        "fake/reviews": [{"text": "great model", "label": "pos"}, {"text": "bad loss", "label": "neg"}] * 4,
        "fake/cifar": [{"img": FakeImage(16, 16, "RGB"), "label": i % 3} for i in range(6)],
    }

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.get_dataset_config_names = lambda uri: ["default"]
    fake_datasets.get_dataset_split_names = lambda uri, subset=None: ["train", "validation"]
    fake_datasets.load_dataset = lambda uri, subset=None, split="train", streaming=False: iter(datasets_map[uri]) if streaming else datasets_map[uri]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setattr(d, "tokenizer", lambda cfg: FakeTok())

    # 1. Pure text HF dataset → auto-detected as LM (char-level and tokenizer)
    r_lm = preview({"source": "hf", "uri": "fake/stories", "length": 16}, None)
    assert r_lm["ok"], r_lm
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r_lm["fields"]} == {"x": ([16], "i64"), "y": ([16], "i64")}

    r_bpe = preview({"source": "hf", "uri": "fake/stories", "tokenizer": "fake-tok", "length": 16}, None)
    assert r_bpe["ok"], r_bpe
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r_bpe["fields"]} == {"x": ([16], "i64"), "y": ([16], "i64")}

    # 2. Text + string label HF dataset → auto-detected as classify with x, mask, y
    r_cls = preview({"source": "hf", "uri": "fake/reviews", "tokenizer": "fake-tok", "length": 12}, None)
    assert r_cls["ok"], r_cls
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r_cls["fields"]} == {
        "x": ([12], "i64"),
        "mask": ([12], "i64"),
        "y": ([], "i64"),
    }

    # 3. PIL image + label HF dataset → normalized C×H×W f32 + resize
    r_img = preview({"source": "hf", "uri": "fake/cifar", "size": 8}, None)
    assert r_img["ok"], r_img
    assert {f["name"]: (f["shape"], f["dtype"]) for f in r_img["fields"]} == {"x": ([3, 8, 8], "f32"), "y": ([], "i64")}
    x_stats = next(f["stats"] for f in r_img["fields"] if f["name"] == "x")
    assert 0.0 <= x_stats["min"] <= x_stats["max"] <= 1.0

    # 4. HF metadata inspect
    info = inspect_hf({"uri": "fake/cifar"})
    assert info["ok"] and info["splits"] == ["train", "validation"]
    assert [c["name"] for c in info["columns"]] == ["img", "label"]
    assert "image 16×16 RGB" in info["columns"][0]["kind"]
