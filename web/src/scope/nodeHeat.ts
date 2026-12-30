// From layer metrics to graph nodes: how far each node's layers left their normal range. Frozen
// layers (gradient always 0) are recorded but left out.
import { nodeFor } from "./nodeMap";
import type { LayerMatrix } from "./types";

const THRESHOLD = 3;

const trainable = (values: (number | null)[]) => values.some((v) => v != null && v > 0);

export function layersByNode(layers: string[], moduleMap: Record<string, string>): Record<string, string[]> {
  const out: Record<string, string[]> = {};
  for (const l of layers) {
    const node = nodeFor(l, moduleMap);
    if (node) (out[node] ??= []).push(l);
  }
  return out;
}

export interface NodeDrift {
  peak_z: number;
  first_crossing_step: number | null;
}

/** Unclipped peak z-score and first 3σ crossing step across each node's trainable layers. */
export function nodeDrift(matrix: LayerMatrix, moduleMap: Record<string, string>): Record<string, NodeDrift> {
  const out: Record<string, NodeDrift> = {};
  const starts = matrix.bucket_starts ?? [];
  matrix.layers.forEach((layer, i) => {
    const node = nodeFor(layer, moduleMap);
    if (!node || !trainable(matrix.values[i])) return;
    const peak = Math.max(0, ...matrix.z[i].map((z) => z ?? 0));
    const b = matrix.z[i].findIndex((z) => z != null && z >= THRESHOLD);
    const step = b >= 0 && starts[b] != null ? starts[b] : null;
    const prev = out[node];
    if (!prev) {
      out[node] = { peak_z: peak, first_crossing_step: step };
    } else {
      prev.peak_z = Math.max(prev.peak_z, peak);
      if (step != null && (prev.first_crossing_step == null || step < prev.first_crossing_step)) {
        prev.first_crossing_step = step;
      }
    }
  });
  return out;
}

/** Largest z-score each node's trainable layers reached over the run. */
export function nodeHeat(matrix: LayerMatrix, moduleMap: Record<string, string>): Record<string, number> {
  const drift = nodeDrift(matrix, moduleMap);
  const out: Record<string, number> = {};
  for (const [node, d] of Object.entries(drift)) out[node] = d.peak_z;
  return out;
}
