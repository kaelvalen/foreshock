import { describe, expect, it } from "vitest";
import { diagnoseSpike } from "./diagnosis";

const row = (step: number, loss: number, grad_norm_before_clip = 1, more = {}) => ({ step, loss, grad_norm_before_clip, ...more });

describe("diagnoseSpike", () => {
  it("has nothing to say about an empty window", () => {
    expect(diagnoseSpike([])).toBeNull();
    expect(diagnoseSpike(null)).toBeNull();
  });

  it("reads a loss jump from the detector's score, or from the loss when there is none", () => {
    const scored = [row(90, 1, 1, { spike_score: 0.5 }), row(91, 1.01, 1.1, { spike_score: 1.2 }), row(92, 1.05, 1.2, { spike_score: 4 })];
    expect(diagnoseSpike(scored)).toEqual({ text: "The loss jumped at step 92.", severe: false });
    expect(diagnoseSpike([row(90, 1), row(91, 1.1), row(92, 1.6)])!.text).toBe("The loss jumped at step 92.");
  });

  it("calls a gradient exploded above 5 and above three times the baseline", () => {
    const text = (g0: number, g: number) => diagnoseSpike([row(90, 1, g0), row(91, 1, g0), row(92, 1.1, g)])!;
    expect(text(1, 6)).toEqual({ text: "The gradient norm more than tripled at step 92.", severe: true });
    expect(text(2.5, 7.7).severe).toBe(true);
    expect(text(2.5, 5.8).severe).toBe(false);
  });

  it("lists the events in the order they happened", () => {
    const window = [row(90, 1, 1, { spike_score: 0.5 }), row(91, 1.2, 1, { spike_score: 4 }), row(92, 1.5, 9, { spike_score: 5 }), row(93, 1.8, 12, { spike_score: 6, grad_nan_inf_ratio: 0.3 })];
    expect(diagnoseSpike(window)!.text).toBe("The loss jumped at step 91, then the gradient norm more than tripled at step 92, then values became NaN or infinite at step 93.");
  });

  it("adds when the rise began, if it began before the peak", () => {
    const window = [row(90, 1, 1, { spike_score: 0.5 }), row(91, 1.2, 1, { spike_score: 4 })];
    expect(diagnoseSpike(window, { startStep: 80, endStep: 91, peakStep: 91, earlyWarningWindow: 11 })!.text).toContain("began 11 steps before the highest loss, at step 91");
    expect(diagnoseSpike(window, { earlyWarningWindow: 0 })!.text).not.toContain("began");
  });

  it("says so when nothing jumped", () => {
    const d = diagnoseSpike([row(90, 1, 1, { spike_score: 0.5 }), row(91, 1.01, 1, { spike_score: 1 })])!;
    expect(d.text).toContain("neither the loss nor the gradient jumped");
    expect(d.severe).toBe(false);
  });
});
