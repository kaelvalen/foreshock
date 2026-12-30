// One spike in words: what the loss and the gradient did in the window around it, in order.
import type { GlobalRow, SpikeEvent } from "./types";

export interface Diagnosis {
  text: string;
  /** the gradient exploded or a value stopped being finite, beyond a jump in the loss */
  severe: boolean;
}

export function diagnoseSpike(window: GlobalRow[] | null | undefined, event?: Pick<SpikeEvent, "earlyWarningWindow"> & Partial<SpikeEvent> | null): Diagnosis | null {
  if (!window?.length) return null;
  const loss0 = window[0].loss || 1;
  const grad0 = window[0].grad_norm_before_clip || 1;
  const first = (test: (r: GlobalRow) => boolean) => window.find(test)?.step ?? null;
  // spike_score is the detector's own score; runs from before it existed fall back to a heuristic
  const score = (r: GlobalRow) => r.spike_score ?? ((r.loss as number) - loss0) / Math.max(1e-6, loss0 * 0.1);
  const jumped = first((r) => score(r) >= 3.5 || (r.loss as number) > loss0 * 1.5);
  const exploded = first((r) => (r.grad_norm_before_clip ?? 0) > Math.max(5, grad0 * 3));
  const broke = first((r) => (r.grad_nan_inf_ratio ?? 0) > 0 || !Number.isFinite(r.loss as number));

  const events = [
    { step: jumped, text: "the loss jumped" },
    { step: exploded, text: "the gradient norm more than tripled" },
    { step: broke, text: "values became NaN or infinite" },
  ].filter((e): e is { step: number; text: string } => e.step != null);
  events.sort((a, b) => a.step - b.step);
  let text = events.length
    ? events.map((e) => `${e.text} at step ${e.step}`).join(", then ") + "."
    : "The detector fired on a small, lasting rise of the loss; neither the loss nor the gradient jumped.";
  text = text[0].toUpperCase() + text.slice(1);
  if (event && event.earlyWarningWindow > 0) text += ` The rise began ${event.earlyWarningWindow} steps before the highest loss, at step ${event.peakStep}.`;
  return { text, severe: exploded != null || broke != null };
}
