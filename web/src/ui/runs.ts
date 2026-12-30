// Small helpers shared by the views that list runs.

import type { RunEvent } from "../api/client";

export const LIVE = ["queued", "preparing", "running", "paused"];
export const short = (id: string) => id.slice(0, 8);
export const f4 = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toPrecision(4)) : "—");

export function series(evs: RunEvent[] | undefined, type: string, key: string): [number, number][] {
  return (evs ?? []).filter((e) => e.type === type && typeof e[key] === "number").map((e) => [e.step, e[key]]);
}
