import { describe, expect, it } from "vitest";
import { analyze } from "./analyze";
import { appendAfter } from "./smart";
import type { Graph } from "./types";

const from = (shape: (string | number)[]): Graph => ({ schema: 1, nodes: [{ id: "x", type: "Input", params: { shape } }], edges: [] }) as unknown as Graph;
const append = (shape: (string | number)[], type: string) => {
  const [g, id] = appendAfter(from(shape), "", type, "x", { x: 0, y: 0 });
  return { params: g.nodes.find((n) => n.id === id)!.params as Record<string, unknown>, issues: analyze(g).issues.filter((i) => i.severity === "error") };
};

describe("a node added after another takes its size", () => {
  it.each([
    ["Linear", ["B", 48], { in: 48, out: 48 }],
    ["RGLRU", ["B", "T", 48], { dim: 48 }],
    ["GatedDeltaNet", ["B", "T", 48], { dim: 48 }],
    ["MLAttention", ["B", "T", 48], { dim: 48 }],
    ["KANLinear", ["B", 7], { in: 7, out: 7 }],
    ["LayerNorm2d", ["B", 12, 8, 8], { channels: 12 }],
    ["GRN", ["B", 12, 8, 8], { channels: 12 }],
    ["Conv2d", ["B", 12, 8, 8], { in_channels: 12, out_channels: 12 }],
    ["HyperRead", ["B", "T", 3, 16], { dim: 16, streams: 3 }],
  ])("%s", (type, shape, want) => {
    const { params, issues } = append(shape as (string | number)[], type as string);
    expect(params).toMatchObject(want as object);
    expect(issues).toEqual([]);
  });

  it("lowers heads until they divide the size", () => {
    expect(append(["B", "T", 30], "DiffAttention").params).toMatchObject({ dim: 30, heads: 3 });
  });
});
