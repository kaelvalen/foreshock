import { Handle, NodeProps, Position, useConnection, useUpdateNodeInternals } from "@xyflow/react";
import { memo, useEffect, useState } from "react";
import type { Issue, ParamCount, Signature } from "../ir/analyze";
import type { TensorType } from "../ir/shapes";
import type { Node } from "../ir/types";
import { useStore } from "../state/store";
import { fmtCount } from "./Inspector";
import { fmtShape, nodeRole, nodeSpec, partitionPorts, type NodeRole } from "./nodeSpec";

export interface NodeData extends Record<string, unknown> {
  node: Node;
  sig: Signature;
  ports: Record<string, TensorType | undefined>;
  issues: Issue[];
  count?: ParamCount;
  connected: Set<string>;
  inner?: { body: { nodes: Node[] }; analysis?: { ports?: Record<string, TensorType>; signatures?: Record<string, Signature> } };
}

/** The layers inside a block, listed in place (read-only; double-click opens the block to edit). */
function Peek({ inner }: { inner: NonNullable<NodeData["inner"]> }) {
  const rows = inner.body.nodes.filter((n) => n.type !== "Input" && n.type !== "Output");
  return (
    <div className="num border-t px-2.5 py-1.5 text-[10.5px] leading-4" style={{ borderColor: "var(--node-divider)" }}>
      {rows.map((n) => {
        const out = inner.analysis?.signatures?.[n.id]?.outputs?.[0];
        const t = out ? inner.analysis?.ports?.[`${n.id}.${out}`] : undefined;
        const spec = nodeSpec(n);
        return (
          <div key={n.id} className="flex items-baseline justify-between gap-2" title={`${n.type}${spec ? ` (${spec})` : ""}`}>
            <span className="truncate text-ink">
              {n.label || n.id}
              {n.adapt?.length ? <span className="text-accent"> +{n.adapt.length}</span> : null}
            </span>
            <span className="shrink-0 text-muted">{t ? fmtShape(t) : n.type}</span>
          </div>
        );
      })}
    </div>
  );
}

export const NODE_W = 196;

const ROLE_RAIL: Record<NodeRole, string | undefined> = {
  io: "var(--role-io)",
  mix: "var(--role-mix)",
  compute: "var(--role-compute)",
  block: "var(--role-block)",
  loss: "var(--role-loss)",
  op: undefined,
};

const ROLE_BG: Record<NodeRole, string> = {
  io: "var(--node-io-surface)",
  mix: "var(--node-surface)",
  compute: "var(--node-surface)",
  block: "var(--node-surface)",
  loss: "var(--node-surface)",
  op: "var(--node-op-surface)",
};

function badge(a: NonNullable<Node["adapt"]>[number]) {
  if (a.kind === "lora") return `LoRA r${a.r ?? 8}${a.target && a.target !== "weight" ? ` ${a.target.replace("_proj", "")}` : ""}`;
  if (a.kind === "adapter") return `Adapter ${a.bottleneck ?? 64}`;
  return a.class_name ?? "custom";
}

function NodeViewImpl({ data, selected }: NodeProps & { data: NodeData }) {
  const { node, sig, ports, issues, count, connected, inner } = data;
  const [open, setOpen] = useState(false);
  const connecting = useConnection((c) => c.inProgress);
  const updateNodeInternals = useUpdateNodeInternals();

  const p = (node.params ?? {}) as Record<string, any>;
  const frozen = node.trainable === false;
  const role = nodeRole(node);
  const rail = ROLE_RAIL[role];
  const spec = nodeSpec(node);

  const errPorts = new Set(issues.filter((i) => i.port).map((i) => i.port!));
  const firstError = issues.find((i) => i.severity === "error");
  const nodeError = !!firstError;

  const kind =
    node.type === "Subgraph"
      ? `${p.graph === "block" ? "Block" : `Block ${p.graph}`}${p.repeat > 1 ? ` ${p.repeat}×${p.tie_weights ? " tied" : ""}` : ""}`
      : node.type === "PythonModule"
        ? `Python ${p.class_name ?? ""}`.trim()
        : node.type;

  const inParts = partitionPorts(sig.inputs, node.id, node.type, "in", sig, connected, errPorts);
  const outParts = partitionPorts(sig.outputs, node.id, node.type, "out", sig, connected, errPorts);
  const portKey = `${inParts.active.join(",")}|${outParts.active.join(",")}`;

  useEffect(() => {
    updateNodeInternals(node.id);
  }, [node.id, portKey, updateNodeInternals]);

  // Keep existing 216px column layouts overlap-free, expanding only when 3+ active ports are wired
  const activeCols = Math.max(inParts.active.length, outParts.active.length);
  const width = activeCols >= 3 ? Math.max(NODE_W, activeCols * 76) : NODE_W;

  // Active port i=0 anchors at left=14px so residual columns form a straight vertical spine
  const activeSlot = (i: number, n: number, optCount: number) => {
    if (i === 0) return 14;
    const optReserve = optCount ? optCount * 10 + 10 : 0;
    const usable = Math.max(40, width - optReserve - 28);
    return 14 + Math.round((usable * i) / n);
  };
  const optRight = (i: number, n: number) => 10 + (n - 1 - i) * 10;

  // trainscope on the canvas: tint by how far the node's layers drifted (z, 0..6), outline the spike source
  const heat = useStore((s) => (s.diag.paint && s.diag.run === s.activeRun ? s.diag.heat[node.id] : undefined));
  const source = useStore((s) => s.diag.run === s.activeRun && s.diag.source === node.id);
  const tint = heat === undefined ? 0 : Math.round(Math.min(Math.max(heat / 6, 0), 1) * 45);
  const profMs = useStore((s): number | undefined => {
    const n = s.profPaint ? s.runs.find((r) => r.id === s.activeRun)?.summary?.profile?.nodes?.[node.id] : undefined;
    return n ? n.forward_ms + n.backward_ms : undefined;
  });
  const stepMs = useStore((s): number | undefined => s.runs.find((r) => r.id === s.activeRun)?.summary?.profile?.step_ms);
  const prof = profMs !== undefined && stepMs ? { ms: profMs, share: profMs / stepMs } : undefined;
  const profTint = prof ? Math.round(Math.min(Math.max(prof.share, 0), 1) * 60) : 0;

  const baseBg = ROLE_BG[role];
  const bg = tint
    ? `color-mix(in srgb, var(--error) ${tint}%, ${baseBg})`
    : profTint
      ? `color-mix(in srgb, var(--accent) ${profTint}%, ${baseBg})`
      : baseBg;

  const baseBorder = role === "op" ? "var(--node-op-border)" : "var(--node-border)";
  const border = selected ? "var(--accent)" : nodeError || source ? "var(--error)" : frozen ? "var(--muted)" : baseBorder;

  const primaryOut = outParts.active.length === 1 ? ports[`${node.id}.${outParts.active[0]}`] : undefined;
  const primaryOutShape = fmtShape(primaryOut);
  const hasInErr = inParts.active.some((port) => errPorts.has(port));
  const isTerminal = outParts.active.length === 0;
  const showTopStrip = inParts.active.length > 1 || hasInErr || (isTerminal && inParts.active.length > 0);

  const inOptReserve = inParts.unusedOptional.length ? inParts.unusedOptional.length * 10 + 12 : 0;
  const outOptReserve = outParts.unusedOptional.length ? outParts.unusedOptional.length * 10 + 12 : 0;

  const displayName = node.label || node.id;
  const isCompactOp = role === "op" && !showTopStrip && !inner && !firstError && !prof;

  return (
    <div
      className={`ws-node role-${role} relative select-none ${selected ? "is-selected" : ""} ${nodeError || source ? "is-error" : ""} ${connecting ? "is-connecting" : ""}`}
      data-paint={heat === undefined ? undefined : heat.toFixed(1)}
      data-profile={prof ? prof.share.toFixed(3) : undefined}
      data-spike-source={source || undefined}
      title={source ? "This node broke first in the active run" : undefined}
      style={{
        width,
        background: bg,
        outline: source ? "2px solid var(--error)" : undefined,
        outlineOffset: 2,
        border: `1px ${frozen ? "dashed" : "solid"} ${border}`,
        borderLeft: rail && !selected && !nodeError && !source ? `3px ${frozen ? "dashed" : "solid"} ${rail}` : undefined,
        opacity: node.disabled ? 0.45 : 1,
      }}
      onDoubleClick={() =>
        node.type === "Subgraph" &&
        p.graph &&
        window.dispatchEvent(new CustomEvent("ws:enter", { detail: { graph: p.graph, from: { scope: useStore.getState().scope, id: node.id } } }))
      }
    >
      {/* Active input strip: only rendered when multi-input, errored, or terminal (avoids repeating shapes 3x) */}
      {showTopStrip && (
        <div
          className="num flex items-center gap-1 border-b px-2.5 py-0.5 text-[10.5px] leading-3.5"
          style={{ borderColor: "var(--node-divider)", paddingRight: Math.max(10, inOptReserve) }}
        >
          {inParts.active.map((port) => {
            const t = ports[`${node.id}.${port}`];
            const sh = fmtShape(t);
            const isErr = errPorts.has(port);
            const opt = sig.optional.includes(port);
            const showSh = isTerminal || isErr || (sh && primaryOutShape && sh !== primaryOutShape) || (!primaryOutShape && !!sh);
            const fallback = opt && !sh ? "dataset" : "";
            return (
              <span
                key={port}
                className={`min-w-0 flex-1 truncate ${isErr ? "text-error" : "text-muted"}`}
                title={`in ${port}${opt ? "?" : ""}${sh ? ` ${sh} ${t?.dtype ?? ""}` : ""}`}
              >
                {(inParts.active.length > 1 || opt) && (
                  <span className={showSh || fallback ? "mr-1" : ""}>
                    {port}
                    {opt ? "?" : ""}
                  </span>
                )}
                {(showSh || fallback) && <span className={isErr ? "font-medium" : "text-ink"}>{sh || fallback}</span>}
              </span>
            );
          })}
          {isTerminal && inParts.active.length === 1 && ports[`${node.id}.${inParts.active[0]}`]?.dtype && (
            <span className="shrink-0 text-[10px] text-muted">{ports[`${node.id}.${inParts.active[0]}`]!.dtype}</span>
          )}
        </div>
      )}

      {/* Main body: kind + param count on top, crisp bold name + parameter spec below */}
      <div className={isCompactOp || showTopStrip ? "px-2.5 py-1" : "px-2.5 py-1.5"}>
        <div className="flex items-baseline justify-between gap-2">
          {firstError ? (
            <div className="min-w-0 truncate text-[10.5px] font-medium text-error" title={`${kind}: ${firstError.message}`}>
              {firstError.message}
            </div>
          ) : (
            <div className="min-w-0 truncate text-[11px] leading-3.5 text-muted">
              {kind}
              {frozen && <span className="ml-1.5 text-[10px]">frozen</span>}
            </div>
          )}
          {prof ? (
            <span className="num shrink-0 text-[10.5px] text-ink">
              {(100 * prof.share).toFixed(0)}%, {prof.ms.toFixed(1)} ms
            </span>
          ) : count && count.total > 0 ? (
            <span className="num shrink-0 text-[10.5px] text-muted" title={`${count.total.toLocaleString()} params (${count.trainable.toLocaleString()} trainable)`}>
              {fmtCount(count.total)}
            </span>
          ) : null}
        </div>

        <div className="mt-0.5 flex items-baseline justify-between gap-2">
          <div className={`min-w-0 truncate text-[13px] font-semibold leading-4.5 text-ink ${node.disabled ? "line-through" : ""}`} title={displayName}>
            {displayName}
          </div>
          <div className="flex shrink-0 items-baseline gap-1.5">
            {spec && (
              <span className="num max-w-[100px] truncate text-[11px] leading-4" style={{ color: "color-mix(in srgb, var(--ink) 72%, var(--muted))" }} title={spec}>
                {spec}
              </span>
            )}
            {inner && (
              <button
                className="link nodrag shrink-0 text-[10.5px]! font-medium!"
                onClick={(e) => {
                  e.stopPropagation();
                  setOpen(!open);
                }}
                aria-expanded={open}
                title="Show the layers inside"
              >
                {open ? "hide" : "inside"}
              </button>
            )}
          </div>
        </div>
      </div>

      {inner && open && <Peek inner={inner} />}

      {/* Active output footer: crisp shape + dtype, separated by a quiet hairline */}
      {outParts.active.length > 0 && (
        <div
          className="num flex items-center gap-1.5 border-t px-2.5 py-0.5 text-[11px] leading-4"
          style={{ borderColor: "var(--node-divider)", paddingRight: Math.max(10, outOptReserve) }}
        >
          {outParts.active.length === 1 ? (
            <>
              <span
                className={`min-w-0 flex-1 truncate ${errPorts.has(outParts.active[0]) ? "text-error" : "text-ink"}`}
                title={`out ${outParts.active[0]} ${primaryOutShape}${primaryOut?.dtype ? ` ${primaryOut.dtype}` : ""}`}
              >
                {primaryOutShape || outParts.active[0]}
              </span>
              {primaryOut?.dtype && <span className="shrink-0 text-[10px] text-muted">{primaryOut.dtype}</span>}
            </>
          ) : (
            outParts.active.map((port) => {
              const t = ports[`${node.id}.${port}`];
              const sh = fmtShape(t);
              const isErr = errPorts.has(port);
              return (
                <span
                  key={port}
                  className={`min-w-0 flex-1 truncate text-[10.5px] ${isErr ? "text-error" : "text-muted"}`}
                  title={`out ${port}${sh ? ` ${sh} ${t?.dtype ?? ""}` : ""}`}
                >
                  <span className="mr-1">{port}</span>
                  <span className={isErr ? "font-medium" : "text-ink"}>{sh}</span>
                </span>
              );
            })
          )}
        </div>
      )}

      {/* Active input handles */}
      {inParts.active.map((port, i) => {
        const t = ports[`${node.id}.${port}`];
        const opt = sig.optional.includes(port);
        return (
          <Handle
            key={`in-${port}`}
            id={port}
            type="target"
            position={Position.Top}
            title={`in ${port}${opt ? "?" : ""}${t ? ` ${fmtShape(t)} ${t.dtype}` : ""}`}
            className={`${errPorts.has(port) ? "error" : ""} ${connected.has(`${node.id}.${port}`) ? "connected" : ""}`}
            style={{
              left: activeSlot(i, inParts.active.length, inParts.unusedOptional.length),
              top: -4,
              transform: "none",
              borderStyle: opt ? "dashed" : "solid",
            }}
          />
        );
      })}

      {/* Unused optional input handles: tucked on top-right so labels never crush into single letters */}
      {inParts.unusedOptional.map((port, i) => (
        <Handle
          key={`in-${port}`}
          id={port}
          type="target"
          position={Position.Top}
          title={`in ${port}? (optional)`}
          className="ws-handle-opt"
          style={{
            left: "auto",
            right: optRight(i, inParts.unusedOptional.length),
            top: -3,
            transform: "none",
          }}
        />
      ))}

      {/* Active output handles */}
      {outParts.active.map((port, i) => {
        const t = ports[`${node.id}.${port}`];
        const opt = sig.optional.includes(port);
        return (
          <Handle
            key={`out-${port}`}
            id={port}
            type="source"
            position={Position.Bottom}
            title={`out ${port}${opt ? "?" : ""}${t ? ` ${fmtShape(t)} ${t.dtype}` : ""}`}
            className={`${errPorts.has(port) ? "error" : ""} ${connected.has(`${node.id}.${port}`) ? "connected" : ""}`}
            style={{
              left: activeSlot(i, outParts.active.length, outParts.unusedOptional.length),
              bottom: -4,
              top: "auto",
              transform: "none",
              borderStyle: opt ? "dashed" : "solid",
            }}
          />
        );
      })}

      {/* Unused optional output handles */}
      {outParts.unusedOptional.map((port, i) => {
        const t = ports[`${node.id}.${port}`];
        return (
          <Handle
            key={`out-${port}`}
            id={port}
            type="source"
            position={Position.Bottom}
            title={`out ${port}? (optional${t ? `, ${fmtShape(t)}` : ""})`}
            className="ws-handle-opt"
            style={{
              left: "auto",
              right: optRight(i, outParts.unusedOptional.length),
              bottom: -3,
              top: "auto",
              transform: "none",
            }}
          />
        );
      })}

      {!!node.adapt?.length && (
        <div className="absolute right-2 -bottom-2.5 flex gap-1">
          {node.adapt.map((a, i) => (
            <span
              key={i}
              className="num border bg-bg px-1.5 text-[10px] leading-4"
              style={{
                borderRadius: 2,
                borderColor: selected ? "var(--accent)" : "var(--node-border-hover)",
                textDecoration: a.disabled ? "line-through" : undefined,
                color: a.disabled ? "var(--muted)" : "var(--ink)",
              }}
            >
              {badge(a)}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

export const NodeView = memo(NodeViewImpl);
