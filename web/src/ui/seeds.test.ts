import { describe, expect, it } from "vitest";
import type { RunRecord } from "../api/client";
import { difference, groupBySetup, meanCurve, setupLabel, spread, tQuantile, verdict } from "./seeds";

const run = (id: string, config: string, seed: number, name = ""): RunRecord =>
  ({ id, name, variant: "main", graph_hash: "g", config_hash: config, data_hash: "d", seed, status: "completed", summary: {} }) as unknown as RunRecord;

describe("setups", () => {
  it("puts runs that differ only in the seed together", () => {
    const s = groupBySetup([run("a", "x", 0), run("b", "y", 0), run("c", "x", 1)]);
    expect(s.map((g) => g.runs.map((r) => r.id))).toEqual([["a", "c"], ["b"]]);
  });
  it("names a setup by what was swept, without the seed", () => {
    expect(setupLabel(run("a", "x", 0, "demo/main: lr=0.01, seed=2"))).toBe("lr=0.01");
    expect(setupLabel(run("a", "x", 0, "demo/main: seed=2"))).toBe("main");
    expect(setupLabel(run("a", "x", 0, "demo/main: seed=2, lr=0.01"))).toBe("lr=0.01");
  });
});

describe("statistics", () => {
  it("matches the t table", () => {
    expect(tQuantile(0.95, 1)).toBeCloseTo(12.706, 2);
    expect(tQuantile(0.95, 4)).toBeCloseTo(2.776, 3);
    expect(tQuantile(0.99, 10)).toBeCloseTo(3.169, 3);
    expect(tQuantile(0.95, 1000)).toBeCloseTo(1.962, 3);
  });
  it("gives Welch's interval", () => {
    // scipy.stats.ttest_ind([1,2,3],[4,6,8,10], equal_var=False).confidence_interval(): 5 ± 3.898
    const d = difference(spread([1, 2, 3]), spread([4, 6, 8, 10]));
    expect(d.mean).toBeCloseTo(5);
    expect(d.margin).toBeCloseTo(3.898, 3);
  });
  it("widens the interval when several setups share a baseline", () => {
    const [a, b] = [spread([1, 2, 3]), spread([2, 3, 4])];
    expect(difference(a, b, 5).margin!).toBeGreaterThan(difference(a, b).margin!);
  });
  it("says only what the seeds support", () => {
    expect(verdict(difference(spread([1]), spread([0.5])))).toBe("needs 2 seeds or more");
    expect(verdict(difference(spread([1, 2, 3]), spread([1.5, 2.5, 3.5])))).toBe("no clear difference");
    expect(verdict(difference(spread([1, 1.01, 0.99]), spread([0.5, 0.51, 0.49])))).toBe("better");
    expect(verdict(difference(spread([0.5, 0.51, 0.49]), spread([1, 1.01, 0.99])))).toBe("worse");
  });
});

it("averages curves over the steps every seed has", () => {
  const c = meanCurve([[[0, 1], [10, 3], [20, 5]], [[0, 3], [10, 5]], []]);
  expect(c.mean).toEqual([[0, 2], [10, 4]]);
  expect(c.range).toEqual([[0, 1, 3], [10, 3, 5]]);
});
