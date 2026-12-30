// Mirror of src/weightsmith/core/nodes/io.py.

import { type Rules } from "./kit";

export const rules: Record<string, Rules> = {
  Input: { infer: (p) => ({ out: { shape: [...p.shape], dtype: p.dtype ?? "f32" } }) },
  Output: { infer: () => ({}) },
};
