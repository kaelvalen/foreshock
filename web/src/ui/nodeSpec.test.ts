import { describe, expect, it } from "vitest";
import type { Signature } from "../ir/analyze";
import type { Node } from "../ir/types";
import { nodeRole, nodeSpec, partitionPorts } from "./nodeSpec";

const mk = (type: string, params: Record<string, unknown> = {}): Node => ({ id: "n1", type, params });

describe("nodeRole", () => {
  it("classifies structural boundaries, learned blocks, losses, and glue ops", () => {
    expect(nodeRole(mk("Input"))).toBe("io");
    expect(nodeRole(mk("Output"))).toBe("io");
    expect(nodeRole(mk("Subgraph"))).toBe("block");
    expect(nodeRole(mk("Attention"))).toBe("mix");
    expect(nodeRole(mk("Mamba"))).toBe("mix");
    expect(nodeRole(mk("Linear"))).toBe("compute");
    expect(nodeRole(mk("Conv2d"))).toBe("compute");
    expect(nodeRole(mk("CrossEntropy"))).toBe("loss");
    expect(nodeRole(mk("Add"))).toBe("op");
    expect(nodeRole(mk("LayerNorm"))).toBe("op");
    expect(nodeRole(mk("GELU"))).toBe("op");
  });
});

describe("nodeSpec", () => {
  it("summarizes key layer parameters cleanly", () => {
    expect(nodeSpec(mk("Linear", { in: 64, out: 256 }))).toBe("64→256");
    expect(nodeSpec(mk("Attention", { dim: 64, heads: 4 }))).toBe("64d 4h");
    expect(nodeSpec(mk("Attention", { dim: 1536, heads: 12, kv_heads: 2, rope: true }))).toBe("1536d 12h/2kv RoPE");
    expect(nodeSpec(mk("Attention", { dim: "$D", heads: "$H", causal: true }))).toBe("$D h=$H causal");
    expect(nodeSpec(mk("Conv2d", { in_channels: 3, out_channels: 64, kernel: 3, stride: 2 }))).toBe("3→64 k3 s2");
    expect(nodeSpec(mk("LayerNorm", { dim: 64 }))).toBe("64d");
    expect(nodeSpec(mk("LayerNorm", { dim: "$D" }))).toBe("$D");
    expect(nodeSpec(mk("MLP", { dim: 64, hidden: 256 }))).toBe("64→256");
    expect(nodeSpec(mk("Embedding", { num: 50257, dim: 768 }))).toBe("50257×768");
    expect(nodeSpec(mk("Input", { field: "x", dtype: "i64" }))).toBe("");
    expect(nodeSpec(mk("Input", { field: "mask", dtype: "i64" }))).toBe("mask");
    expect(nodeSpec(mk("Add"))).toBe("");
  });
});

describe("partitionPorts", () => {
  const sig: Signature = {
    inputs: ["in", "bias", "mask", "shared_kv", "v_first"],
    optional: ["bias", "mask", "shared_kv", "v_first"],
    outputs: ["out", "kv"],
  };

  it("hides unconnected optional inputs and outputs from the active strip", () => {
    const ins = partitionPorts(sig.inputs, "attn", "Attention", "in", sig, new Set(["attn.in"]), new Set());
    expect(ins.active).toEqual(["in"]);
    expect(ins.unusedOptional).toEqual(["bias", "mask", "shared_kv", "v_first"]);

    const outs = partitionPorts(sig.outputs, "attn", "Attention", "out", sig, new Set(["attn.out"]), new Set());
    expect(outs.active).toEqual(["out"]);
    expect(outs.unusedOptional).toEqual(["kv"]);
  });

  it("promotes optional ports when connected or errored", () => {
    const res = partitionPorts(sig.inputs, "attn", "Attention", "in", sig, new Set(["attn.in", "attn.mask"]), new Set(["bias"]));
    expect(res.active).toEqual(["in", "bias", "mask"]);
    expect(res.unusedOptional).toEqual(["shared_kv", "v_first"]);

    const outs = partitionPorts(sig.outputs, "attn", "Attention", "out", sig, new Set(["attn.out", "attn.kv"]), new Set());
    expect(outs.active).toEqual(["out", "kv"]);
    expect(outs.unusedOptional).toEqual([]);
  });
});
