// Shared subgraph (block) UI actions used by Library, Inspector, Canvas, and Palette.
// Every mutation is a pure Graph → Graph step through store.apply so undo/redo always works.

import {
  addSubgraphInstance,
  connect,
  createSubgraph,
  deleteSubgraph,
  duplicateSubgraph,
  getBody,
  groupInScope,
  subgraphUsages,
  ungroupSubgraph,
} from "../ir/ops";
import { below } from "../ir/smart";
import type { Position } from "../ir/types";
import { useStore } from "../state/store";
import { viewportCenter } from "./Canvas";

export const SUBGRAPH_MIME = "application/x-foreshock-subgraph";

/** Wire a newly placed Subgraph instance after the selected node or into the selected edge when appropriate. */
function placementFor(at?: Position): {
  pos: Position;
  after: string | null;
  edge: [string, string] | null;
} {
  const st = useStore.getState();
  const g = st.graph();
  const body = getBody(g, st.scope);
  if (at) return { pos: at, after: null, edge: null };
  const live = st.selection.filter((id) => body.nodes.some((n) => n.id === id));
  const after = live.length === 1 ? live[0] : null;
  const edge =
    !live.length && st.selectedEdges.length === 1 && body.edges.some((e) => e[0] === st.selectedEdges[0][0] && e[1] === st.selectedEdges[0][1])
      ? st.selectedEdges[0]
      : null;
  if (after) return { pos: below(g, st.scope, after), after, edge: null };
  if (edge) {
    const lay = body.layout ?? {};
    const a = lay[edge[0].slice(0, edge[0].lastIndexOf("."))] ?? { x: 0, y: 0 };
    const b = lay[edge[1].slice(0, edge[1].lastIndexOf("."))] ?? a;
    return { pos: { x: (a.x + b.x) / 2 + 24, y: (a.y + b.y) / 2 }, after: null, edge };
  }
  return { pos: viewportCenter(), after: null, edge: null };
}

/** Create a fresh starter block (Input → Output) and place one instance in the current scope. */
export function createNewBlock(opts?: { at?: Position; open?: boolean; baseName?: string }) {
  const st = useStore.getState();
  const analysis = st.scope ? st.local.subgraphs?.[st.scope] : st.local;
  const { pos, after, edge } = placementFor(opts?.at);

  // Inherit incoming tensor shape from the node or edge we're chaining from
  let shape: (string | number)[] | undefined;
  let dtype: string | undefined;
  const srcOut = after ? analysis?.signatures?.[after]?.outputs?.[0] : undefined;
  const srcRef = after && srcOut ? `${after}.${srcOut}` : edge ? edge[0] : undefined;
  const srcType = srcRef ? analysis?.ports?.[srcRef] : undefined;
  if (srcType) {
    shape = [...srcType.shape];
    dtype = srcType.dtype;
  }

  let instId = "";
  let subName = "";
  st.apply("new block", (gr) => {
    const [created, id, name] = createSubgraph(gr, st.scope, opts?.baseName ?? "block", pos, shape ? { shape, dtype } : undefined);
    instId = id;
    subName = name;
    let next = created;
    if (after && srcOut) {
      next = connect(next, st.scope, `${after}.${srcOut}`, `${id}.x`);
    } else if (edge) {
      next = connect(next, st.scope, edge[0], `${id}.x`);
      next = connect(next, st.scope, `${id}.out`, edge[1]);
    }
    return next;
  });

  if (opts?.open) {
    st.setScope(subName, { scope: st.scope, id: instId });
    st.notify(`created block ${subName}`);
  } else {
    st.select([instId]);
    st.notify(`created block ${subName} (double-click to edit)`);
    setTimeout(() => window.dispatchEvent(new CustomEvent("ws:focus", { detail: instId })), 30);
  }
}

/** Insert an instance of an existing block defined in `graph.subgraphs`. */
export function insertProjectBlock(subName: string, at?: Position) {
  const st = useStore.getState();
  const g = st.graph();
  const def = g.subgraphs?.[subName];
  if (!def) return;
  if (st.scope === subName) {
    st.notify(`cannot place '${subName}' inside itself`, true);
    return;
  }
  const { pos, after, edge } = placementFor(at);
  const analysis = st.scope ? st.local.subgraphs?.[st.scope] : st.local;
  const srcOut = after ? analysis?.signatures?.[after]?.outputs?.[0] : undefined;
  const firstIn = def.nodes.find((n) => n.type === "Input")?.id;
  const firstOut = def.nodes.find((n) => n.type === "Output")?.id;

  let instId = "";
  st.apply(`add block ${subName}`, (gr) => {
    const [placed, id] = addSubgraphInstance(gr, st.scope, subName, pos);
    instId = id;
    let next = placed;
    if (after && srcOut && firstIn) {
      next = connect(next, st.scope, `${after}.${srcOut}`, `${id}.${firstIn}`);
    } else if (edge && firstIn) {
      next = connect(next, st.scope, edge[0], `${id}.${firstIn}`);
      if (firstOut) next = connect(next, st.scope, `${id}.${firstOut}`, edge[1]);
    }
    return next;
  });

  if (instId) {
    st.select([instId]);
    setTimeout(() => window.dispatchEvent(new CustomEvent("ws:focus", { detail: instId })), 30);
  }
}

/** Group the currently selected nodes into a new block definition + instance. */
export function groupSelection() {
  const st = useStore.getState();
  if (!st.selection.length) return;
  const g = st.graph();
  const here = getBody(g, st.scope);
  let i = 1;
  while (g.subgraphs?.[`block${i}`] || here.nodes.some((n) => n.id === `block${i}`)) i++;
  const name = `block${i}`;
  const full = st.remote?.analysis?.signatures ? st.remote.analysis : st.local;
  const ports = st.scope ? full.subgraphs?.[st.scope]?.ports : full.ports;
  st.apply("group into block", (gr) => groupInScope(gr, st.scope, st.selection, name, (ref) => ports?.[ref] as any));
  st.select([name]);
  st.notify(`grouped into ${name} (double-click to open)`);
}

/** Dissolve a single-repeat Subgraph instance back into flat nodes in the current scope. */
export function ungroupBlock(nodeId: string) {
  const st = useStore.getState();
  const body = getBody(st.graph(), st.scope);
  const inst = body.nodes.find((n) => n.id === nodeId);
  if (!inst || inst.type !== "Subgraph") return;
  const repeat = (inst.params as any)?.repeat ?? 1;
  if (repeat > 1) {
    st.notify("set repeat = 1 before ungrouping this block", true);
    return;
  }
  let fresh: string[] = [];
  st.apply(`ungroup ${nodeId}`, (g) => {
    const [next, ids] = ungroupSubgraph(g, st.scope, nodeId);
    fresh = ids;
    return next;
  });
  st.select(fresh);
  if (fresh.length) st.notify(`ungrouped ${nodeId} into ${fresh.length} node${fresh.length > 1 ? "s" : ""}`);
}

/** Clone a shared block definition so `nodeId` gets its own independent copy. */
export function makeBlockUnique(nodeId: string) {
  const st = useStore.getState();
  let nextName = "";
  st.apply(`make ${nodeId} unique`, (g) => {
    const [next, name] = duplicateSubgraph(g, st.scope, nodeId);
    nextName = name;
    return next;
  });
  if (nextName) st.notify(`${nodeId} now uses its own block '${nextName}'`);
}

/** Delete an unused block definition and return to the parent scope if currently inside it. */
export function removeUnusedBlock(name: string) {
  const st = useStore.getState();
  const usages = subgraphUsages(st.graph(), name);
  if (usages.length) {
    st.notify(`block '${name}' is still used by ${usages.map((u) => u.id).join(", ")}`, true);
    return;
  }
  st.apply(`delete block ${name}`, (g) => deleteSubgraph(g, name));
  if (st.scope === name) st.leaveScope();
  st.notify(`deleted block ${name}`);
}
