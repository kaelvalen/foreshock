// Mirror of src/weightsmith/core/nodes/regularisation.py.

import { same, sameFloat, type Rules } from "./kit";

export const rules: Record<string, Rules> = {
  Dropout: { infer: same },
  DropPath: { infer: same },
  Dropout2d: { infer: same },
  GaussianNoise: { infer: sameFloat },
};
