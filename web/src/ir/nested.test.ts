import { describe, expect, it } from "vitest";
import { analyze, analyzeSubgraphInstance } from "./analyze";
import {
  addSubgraphInstance,
  createSubgraph,
  deleteSubgraph,
  duplicateSubgraph,
  groupInScope,
  insertBlock,
  removeSubgraphParam,
  renameSubgraph,
  subgraphUsages,
  ungroupSubgraph,
} from "./ops";
import type { Graph } from "./types";

const outer = (): Graph =>
  ({
    schema: 1,
    nodes: [
      { id: "x", type: "Input", params: { shape: ["B", 8], field: "x" } },
      { id: "blk", type: "Subgraph", params: { graph: "outer", repeat: 1 } },
      { id: "out", type: "Output" },
    ],
    edges: [["x.out", "blk.x"], ["blk.out", "out.in"]],
    subgraphs: {
      outer: {
        nodes: [
          { id: "x", type: "Input", params: { shape: ["B", 8] } },
          { id: "a", type: "Linear", params: { in: 8, out: 8 } },
          { id: "b", type: "GELU" },
          { id: "out", type: "Output" },
        ],
        edges: [["x.out", "a.in"], ["a.out", "b.in"], ["b.out", "out.in"]],
      },
    },
  }) as any;

describe("blocks inside blocks", () => {
  it("groups a selection inside a block into a new block that the outer one instantiates", () => {
    const g = outer();
    const ports = analyze(g).subgraphs.outer.ports;
    const next = groupInScope(g, "outer", ["a", "b"], "inner", (ref) => ports[ref] as any);
    expect(next.subgraphs!.inner.nodes.map((n) => n.id)).toEqual(expect.arrayContaining(["a", "b"]));
    expect(next.subgraphs!.outer.nodes.some((n) => n.type === "Subgraph" && (n.params as any).graph === "inner")).toBe(true);
    expect(next.nodes.map((n) => n.id)).toEqual(["x", "blk", "out"]); // the top level is untouched
    const a = analyze(next);
    expect(a.issues.filter((i) => i.severity === "error")).toEqual([]);
    expect(a.ports["blk.out"].shape).toEqual(["B", 8]);
  });

  it("adds a library block inside the block being edited", () => {
    const block = { nodes: [{ id: "x", type: "Input", params: { shape: ["B", 8] } }, { id: "out", type: "Output" }], edges: [["x.out", "out.in"]] };
    const [next, id] = insertBlock(outer(), "outer", "skip", block, { x: 0, y: 0 });
    expect(next.subgraphs!.outer.nodes.find((n) => n.id === id)?.type).toBe("Subgraph");
    expect(next.nodes.some((n) => n.id === id)).toBe(false);
  });
});

describe("subgraph lifecycle", () => {
  it("creates a ready-to-edit starter block and adds reusable instances", () => {
    const [g1, inst1, sub] = createSubgraph(outer(), "", "mlp", { x: 100, y: 100 }, { shape: ["B", 16] });
    expect(g1.subgraphs![sub].nodes.map((n) => n.id)).toEqual(["x", "out"]);
    expect((g1.nodes.find((n) => n.id === inst1)?.params as any).graph).toBe(sub);
    const [g2, inst2] = addSubgraphInstance(g1, "", sub, { x: 300, y: 100 });
    expect(subgraphUsages(g2, sub).map((u) => u.id)).toEqual([inst1, inst2]);
  });

  it("renames a block across both top-level and nested callers", () => {
    const g0 = outer();
    const ports = analyze(g0).subgraphs.outer.ports;
    const g1 = groupInScope(g0, "outer", ["a", "b"], "inner", (ref) => ports[ref] as any);
    const g2 = renameSubgraph(g1, "inner", "mlp_core");
    expect(g2.subgraphs!.inner).toBeUndefined();
    expect(g2.subgraphs!.mlp_core).toBeDefined();
    expect(subgraphUsages(g2, "mlp_core")).toEqual([{ scope: "outer", id: "inner", label: undefined, args: undefined }]);
    expect(analyze(g2).issues.filter((i) => i.severity === "error")).toEqual([]);
  });

  it("forks a shared block with duplicateSubgraph and deletes unused definitions", () => {
    const [g1, second] = addSubgraphInstance(outer(), "", "outer", { x: 200, y: 0 });
    const [g2, copyName] = duplicateSubgraph(g1, "", second);
    expect(copyName).toBe("outer_copy");
    expect(subgraphUsages(g2, "outer").map((u) => u.id)).toEqual(["blk"]);
    expect(subgraphUsages(g2, copyName).map((u) => u.id)).toEqual([second]);
    // Still used → delete is a no-op
    expect(deleteSubgraph(g2, copyName).subgraphs![copyName]).toBeDefined();
    // Unused → delete removes it
    const g3 = { ...g2, nodes: g2.nodes.filter((n) => n.id !== second) };
    expect(deleteSubgraph(g3, copyName).subgraphs![copyName]).toBeUndefined();
  });

  it("ungroups a single-repeat parametric block, resolving $params and preserving wiring", () => {
    const g: Graph = {
      schema: 1,
      nodes: [
        { id: "x", type: "Input", params: { shape: ["B", 12], field: "x" } },
        { id: "blk", type: "Subgraph", params: { graph: "proj", repeat: 1, args: { D: 12, H: 24 } } },
        { id: "out", type: "Output" },
      ],
      edges: [["x.out", "blk.x"], ["blk.out", "out.in"]],
      subgraphs: {
        proj: {
          params: { D: 8, H: 16 },
          nodes: [
            { id: "x", type: "Input", params: { shape: ["B", "$D"] } },
            { id: "fc", type: "Linear", params: { in: "$D", out: "$H" } },
            { id: "act", type: "GELU" },
            { id: "out", type: "Output" },
          ],
          edges: [["x.out", "fc.in"], ["fc.out", "act.in"], ["act.out", "out.in"]],
        } as any,
      },
    };
    const [flat, ids] = ungroupSubgraph(g, "", "blk");
    expect(ids).toEqual(["fc", "act"]);
    expect(flat.nodes.find((n) => n.id === "blk")).toBeUndefined();
    expect((flat.nodes.find((n) => n.id === "fc")?.params as any)).toEqual({ in: 12, out: 24 });
    const a = analyze(flat);
    expect(a.issues.filter((i) => i.severity === "error")).toEqual([]);
    expect(a.ports["out.in"].shape).toEqual(["B", 24]);
  });

  it("removes a block parameter and cleans up instance overrides", () => {
    const g: Graph = {
      schema: 1,
      nodes: [{ id: "blk", type: "Subgraph", params: { graph: "b", args: { D: 32, K: 3 } } }],
      edges: [],
      subgraphs: { b: { params: { D: 16, K: 1 }, nodes: [], edges: [] } as any },
    };
    const next = removeSubgraphParam(g, "b", "K");
    expect((next.subgraphs!.b as any).params).toEqual({ D: 16 });
    expect((next.nodes[0].params as any).args).toEqual({ D: 32 });
  });

  it("analyzes a parametric block using a specific caller instance's args and shapes", () => {
    const g: Graph = {
      schema: 1,
      nodes: [
        { id: "x", type: "Input", params: { shape: ["B", 32], field: "x" } },
        { id: "blk", type: "Subgraph", params: { graph: "proj", repeat: 1, args: { D: 32, H: 64 } } },
        { id: "out", type: "Output" },
      ],
      edges: [["x.out", "blk.x"], ["blk.out", "out.in"]],
      subgraphs: {
        proj: {
          params: { D: 8, H: 16 },
          nodes: [
            { id: "x", type: "Input", params: { shape: ["B", "$D"] } },
            { id: "fc", type: "Linear", params: { in: "$D", out: "$H" } },
            { id: "out", type: "Output" },
          ],
          edges: [["x.out", "fc.in"], ["fc.out", "out.in"]],
        } as any,
      },
    };
    const full = analyze(g);
    expect(full.subgraphs.proj.ports["fc.out"].shape).toEqual(["B", 16]); // default
    const inst = analyzeSubgraphInstance(g, full, "", "blk");
    expect(inst?.ports["fc.out"].shape).toEqual(["B", 64]); // caller args
  });
});
