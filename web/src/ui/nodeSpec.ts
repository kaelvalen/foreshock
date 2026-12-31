// Readability helpers for canvas nodes: architectural role, concise one-line parameter
// summary, and partitioning active vs unused optional ports so multi-port nodes stay legible.

import type { Signature } from "../ir/analyze";
import { TYPES, expandDefaults } from "../ir/registry";
import type { TensorType } from "../ir/shapes";
import type { Node } from "../ir/types";

export type NodeRole = "io" | "mix" | "compute" | "block" | "loss" | "op";

const MIX_CATEGORIES = new Set(["attention", "sequence", "memory"]);
const COMPUTE_CATEGORIES = new Set(["layers", "convolution", "embedding", "graph", "generative", "custom"]);

/** Visual archetype for a node: separates data boundaries, heavy learned blocks, and glue ops. */
export function nodeRole(node: Node): NodeRole {
  if (node.type === "Subgraph") return "block";
  if (node.type === "Input" || node.type === "Output") return "io";
  const spec = TYPES[node.type];
  if (spec?.loss) return "loss";
  const cat = spec?.category ?? "";
  if (MIX_CATEGORIES.has(cat)) return "mix";
  if (COMPUTE_CATEGORIES.has(cat)) return "compute";
  return "op";
}

const fmtPair = (a: unknown, b: unknown) =>
  a !== undefined && b !== undefined && a !== "" && b !== "" ? `${a}→${b}` : "";

const isSym = (v: unknown) => typeof v === "string" && v.startsWith("$");
const fmtUnit = (v: unknown, unit: string) =>
  v === undefined || v === "" ? "" : isSym(v) ? String(v) : `${v}${unit}`;

const fmtKernel = (k: unknown) => (Array.isArray(k) ? k.join("×") : k !== undefined ? `${k}` : "");

/** Short single-line spec of a node's key parameters, shown directly on the card. */
export function nodeSpec(node: Node): string {
  const raw = (node.params ?? {}) as Record<string, any>;
  const p = expandDefaults(node.type, raw) as Record<string, any>;

  switch (node.type) {
    case "Input":
      return p.field && p.field !== "x" ? String(p.field) : "";
    case "Output":
      return "";
    case "Subgraph": {
      const parts: string[] = [];
      if (p.capacity !== undefined && p.capacity !== null && Number(p.capacity) < 1) {
        parts.push(`cap ${p.capacity}`);
      }
      return parts.join(" ");
    }
    case "Linear":
    case "BitLinear":
    case "KANLinear":
    case "GraphConv":
    case "GAT":
    case "GIN":
      return fmtPair(p.in, p.out);
    case "MLP":
    case "GatedMLP": {
      if (p.dim !== undefined && p.hidden !== undefined) return fmtPair(p.dim, p.hidden);
      if (p.dim !== undefined && p.mult !== undefined) return `${p.dim} ×${p.mult}`;
      return fmtUnit(p.dim, "d");
    }
    case "Attention":
    case "CrossAttention":
    case "LinearAttention":
    case "DiffAttention":
    case "WindowAttention":
    case "MLAttention": {
      const parts: string[] = [];
      if (p.dim !== undefined) parts.push(fmtUnit(p.dim, "d"));
      if (p.heads !== undefined) {
        const h = isSym(p.heads) ? `h=${p.heads}` : `${p.heads}h`;
        const kv = p.kv_heads && p.kv_heads !== p.heads ? `/${isSym(p.kv_heads) ? p.kv_heads : `${p.kv_heads}kv`}` : "";
        parts.push(`${h}${kv}`);
      }
      if (p.rope) parts.push("RoPE");
      else if (p.causal && node.type === "Attention") parts.push("causal");
      return parts.join(" ");
    }
    case "GatedDeltaNet":
    case "Mamba":
    case "RGLRU": {
      const parts: string[] = [];
      if (p.dim !== undefined) parts.push(fmtUnit(p.dim, "d"));
      if (p.heads !== undefined) parts.push(fmtUnit(p.heads, "h"));
      if (p.state_dim !== undefined) parts.push(isSym(p.state_dim) ? `s=${p.state_dim}` : `s${p.state_dim}`);
      return parts.join(" ");
    }
    case "LSTM":
    case "GRU":
    case "RNN": {
      const io = fmtPair(p.in, p.hidden);
      const layers = p.layers && p.layers > 1 ? ` ×${p.layers}` : "";
      const bi = p.bidirectional ? " bi" : "";
      return `${io}${layers}${bi}`.trim();
    }
    case "Conv1d":
    case "Conv2d":
    case "Conv3d":
    case "ConvTranspose1d":
    case "ConvTranspose2d":
    case "ConvTranspose3d":
    case "SpectralConv2d": {
      const parts: string[] = [];
      const io = fmtPair(p.in_channels, p.out_channels);
      if (io) parts.push(io);
      if (p.kernel !== undefined) parts.push(`k${fmtKernel(p.kernel)}`);
      if (p.stride !== undefined && p.stride !== 1) parts.push(`s${fmtKernel(p.stride)}`);
      if (p.groups !== undefined && p.groups !== 1 && p.groups === p.in_channels) parts.push("dw");
      return parts.join(" ");
    }
    case "ShortConv":
      return [fmtUnit(p.dim, "d"), p.kernel !== undefined ? `k${p.kernel}` : ""].filter(Boolean).join(" ");
    case "Embedding":
      return p.num !== undefined && p.dim !== undefined ? `${p.num}×${p.dim}` : "";
    case "PositionalEmbedding":
      return p.max_len !== undefined && p.dim !== undefined ? `${p.max_len}×${p.dim}` : fmtUnit(p.dim, "d");
    case "PatchEmbed":
      return [p.patch !== undefined ? `p${p.patch}` : "", fmtUnit(p.dim, "d")].filter(Boolean).join(" ");
    case "LayerNorm":
    case "RMSNorm":
    case "DyT":
    case "AdaLN":
    case "LayerScale":
      return fmtUnit(p.dim, "d");
    case "BatchNorm1d":
    case "BatchNorm2d":
    case "BatchNorm3d":
    case "InstanceNorm2d":
    case "LayerNorm2d":
    case "GRN":
      return fmtUnit(p.channels ?? p.features, "c");
    case "GroupNorm":
      return p.groups !== undefined && p.channels !== undefined ? `${fmtUnit(p.groups, "g")}/${fmtUnit(p.channels, "c")}` : "";
    case "MoE": {
      const parts: string[] = [];
      if (p.experts !== undefined) parts.push(fmtUnit(p.experts, "e"));
      if (p.top_k !== undefined) parts.push(`top${p.top_k}`);
      if (p.dim !== undefined) parts.push(fmtUnit(p.dim, "d"));
      return parts.join(" ");
    }
    case "Dropout":
    case "Dropout2d":
    case "DropPath":
      return p.p !== undefined ? `p=${p.p}` : "";
    case "MaxPool1d":
    case "MaxPool2d":
    case "MaxPool3d":
    case "AvgPool1d":
    case "AvgPool2d":
    case "AvgPool3d": {
      const parts: string[] = [];
      if (p.kernel !== undefined) parts.push(`k${fmtKernel(p.kernel)}`);
      if (p.stride !== undefined && p.stride !== p.kernel) parts.push(`s${fmtKernel(p.stride)}`);
      return parts.join(" ");
    }
    case "CrossEntropy": {
      const parts: string[] = [];
      if (p.shift) parts.push(`shift ${p.shift}`);
      if (p.z_loss) parts.push(`z ${p.z_loss}`);
      return parts.join(" ");
    }
    case "PythonModule": {
      const init = p.init && typeof p.init === "object" ? Object.entries(p.init as Record<string, unknown>).slice(0, 2) : [];
      return init.map(([k, v]) => `${k}=${v}`).join(" ");
    }
    default: {
      // Compact fallback: surface up to two explicitly set scalar parameters
      const spec = TYPES[node.type];
      if (!spec) return "";
      const parts: string[] = [];
      for (const [k, v] of Object.entries(raw)) {
        if (parts.length >= 2) break;
        if (v === undefined || v === null || v === "" || typeof v === "object") continue;
        if (spec.params[k]?.default === v) continue;
        if (typeof v === "boolean") {
          if (v) parts.push(k);
        } else {
          parts.push(`${k}=${v}`);
        }
      }
      return parts.join(" ");
    }
  }
}

export interface PortPartition {
  /** Required ports plus any optional port that is connected or has an error. */
  active: string[];
  /** Unconnected, error-free optional ports kept out of the text row to prevent truncation. */
  unusedOptional: string[];
}

export function partitionPorts(
  names: string[],
  nodeId: string,
  nodeType: string,
  dir: "in" | "out",
  sig: Signature,
  connected: Set<string>,
  errPorts: Set<string>,
): PortPartition {
  const opt = new Set(dir === "in" ? sig.optional : []);
  const spec = TYPES[nodeType];
  if (spec) {
    const list = dir === "in" ? spec.inputs : spec.outputs;
    for (const item of list) if (item.optional) opt.add(item.name);
  }
  const active: string[] = [];
  const unusedOptional: string[] = [];
  for (const port of names) {
    const isOpt = opt.has(port);
    if (!isOpt || connected.has(`${nodeId}.${port}`) || errPorts.has(port)) active.push(port);
    else unusedOptional.push(port);
  }
  return { active, unusedOptional };
}

export const fmtShape = (t?: TensorType) => (t ? (t.shape.length ? t.shape.join("×") : "scalar") : "");
