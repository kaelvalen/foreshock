// Runs that differ only in their seed are one setup measured several times. This file groups them
// and says whether two setups differ by more than their seeds do.

import type { RunRecord } from "../api/client";

export interface Setup {
  key: string;
  label: string;
  runs: RunRecord[];
}

/** The run's name without its seed, e.g. "lr=0.01, repeat=4". */
export const setupLabel = (r: RunRecord): string =>
  (r.name ?? "").replace(/^.*: (?=\S+=)/, "").replace(/(, )?\bseed=\d+/, "").replace(/^, /, "") || r.variant || r.id.slice(0, 8);

/** Runs grouped by everything in their identity but the seed, in the order given. */
export function groupBySetup(runs: RunRecord[]): Setup[] {
  const by = new Map<string, Setup>();
  for (const r of runs) {
    const key = `${r.graph_hash}|${r.config_hash}|${r.data_hash}`;
    const s = by.get(key);
    if (s) s.runs.push(r);
    else by.set(key, { key, label: setupLabel(r), runs: [r] });
  }
  return [...by.values()];
}

export interface Spread {
  n: number;
  mean: number;
  /** sample standard deviation; null with fewer than two values */
  sd: number | null;
}

export function spread(values: number[]): Spread {
  const n = values.length;
  const mean = values.reduce((a, v) => a + v, 0) / n;
  return { n, mean, sd: n < 2 ? null : Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / (n - 1)) };
}

/** ∫₀ˣ cosᵏ, Simpson's rule. */
function cosPower(k: number, x: number): number {
  const steps = 400;
  const h = x / steps;
  let sum = 1 + Math.cos(x) ** k;
  for (let i = 1; i < steps; i++) sum += (i % 2 ? 4 : 2) * Math.cos(i * h) ** k;
  return (sum * h) / 3;
}

/** Student's t: the value that |T| stays below with the given probability. */
export function tQuantile(confidence: number, df: number): number {
  // with t = √df · tan θ the density is cos^(df-1) θ
  const goal = confidence * cosPower(df - 1, Math.PI / 2);
  let [lo, hi] = [0, Math.PI / 2];
  for (let i = 0; i < 50; i++) {
    const mid = (lo + hi) / 2;
    if (cosPower(df - 1, mid) < goal) lo = mid;
    else hi = mid;
  }
  return Math.sqrt(df) * Math.tan(lo);
}

export interface Difference {
  mean: number;
  /** half-width of the confidence interval (Welch); null when a side has fewer than two seeds */
  margin: number | null;
}

/** b − a. `comparisons` setups are held against the same baseline, so each interval is widened (Bonferroni) to keep 95% for all of them together. */
export function difference(a: Spread, b: Spread, comparisons = 1): Difference {
  const mean = b.mean - a.mean;
  if (a.sd == null || b.sd == null) return { mean, margin: null };
  const [va, vb] = [a.sd ** 2 / a.n, b.sd ** 2 / b.n];
  if (va + vb === 0) return { mean, margin: 0 };
  const df = (va + vb) ** 2 / (va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1));
  return { mean, margin: tQuantile(1 - 0.05 / comparisons, df) * Math.sqrt(va + vb) };
}

/** What the interval supports, for a metric where lower is better. */
export function verdict(d: Difference): string {
  if (d.margin == null) return "needs 2 seeds or more";
  if (Math.abs(d.mean) <= d.margin) return "no clear difference";
  return d.mean < 0 ? "better" : "worse";
}

export interface Curve {
  mean: [number, number][];
  range: [number, number, number][];
}

/** Mean, lowest and highest value per step, over the steps every seed has reached. */
export function meanCurve(curves: [number, number][][]): Curve {
  const maps = curves.filter((c) => c.length).map((c) => new Map(c));
  const out: Curve = { mean: [], range: [] };
  if (!maps.length) return out;
  for (const x of maps[0].keys()) {
    const ys = maps.map((m) => m.get(x)).filter((y): y is number => y != null && Number.isFinite(y));
    if (ys.length < maps.length) continue;
    out.mean.push([x, ys.reduce((a, y) => a + y, 0) / ys.length]);
    out.range.push([x, Math.min(...ys), Math.max(...ys)]);
  }
  return out;
}
