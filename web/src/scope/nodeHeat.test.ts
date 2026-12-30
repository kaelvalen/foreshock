import { expect, test } from "vitest";
import { layersByNode, nodeHeat } from "./nodeHeat";
import type { LayerMatrix } from "./types";

const moduleMap = { fc1: "fc1", fc2: "fc2", loss_: "loss" };
const matrix: LayerMatrix = {
  layers: ["fc1.base.weight", "fc1.lora_B", "fc2.weight", "other.w"],
  bucket_starts: [0, 10, 20, 30],
  // fc1.base is frozen: its grads are all 0, whatever its z says
  values: [
    [0, 0, 0, 0],
    [1, 1, 5, 9],
    [1, 2, 9, 9],
    [1, 1, 1, 1],
  ],
  z: [
    [0, 9, 9, 9],
    [0, 0, 1, 4],
    [0, 1, 5, 5],
    [0, 0, 0, 0],
  ],
};

test("a node's heat is the largest z of its trainable layers over the run", () => {
  expect(nodeHeat(matrix, moduleMap)).toEqual({ fc1: 4, fc2: 5 });
});

test("layers are listed under the node that holds them", () => {
  expect(layersByNode(matrix.layers, moduleMap)).toEqual({ fc1: ["fc1.base.weight", "fc1.lora_B"], fc2: ["fc2.weight"] });
});
