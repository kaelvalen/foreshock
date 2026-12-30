// Shape rules and parameter counts, one module per node family, mirroring src/weightsmith/core/nodes/.

import type { Rules } from "./kit";
import { rules as io } from "./io";
import { rules as layers } from "./layers";
import { rules as convolution } from "./convolution";
import { rules as pooling } from "./pooling";
import { rules as attention } from "./attention";
import { rules as sequence } from "./sequence";
import { rules as memory } from "./memory";
import { rules as embedding } from "./embedding";
import { rules as norm } from "./norm";
import { rules as activation } from "./activation";
import { rules as regularisation } from "./regularisation";
import { rules as residual } from "./residual";
import { rules as math } from "./math";
import { rules as tensor } from "./tensor";
import { rules as graph } from "./graph";
import { rules as audio } from "./audio";
import { rules as generative } from "./generative";
import { rules as loss } from "./loss";
import { rules as custom } from "./custom";

export const RULES: Record<string, Rules> = {
  ...io,
  ...layers,
  ...convolution,
  ...pooling,
  ...attention,
  ...sequence,
  ...memory,
  ...embedding,
  ...norm,
  ...activation,
  ...regularisation,
  ...residual,
  ...math,
  ...tensor,
  ...graph,
  ...audio,
  ...generative,
  ...loss,
  ...custom,
};
