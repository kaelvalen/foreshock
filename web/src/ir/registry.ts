// The node catalogue as the canvas sees it. Ports, params, docs and families come from catalog.json,
// which scripts/gen_fixtures.py writes from the Python registry; the shape rules are in rules/.

import catalogJson from "./catalog.json";
import { RULES } from "./rules";
import type { P } from "./rules/kit";

export { RULES };
export type { P };

export interface ParamSpec {
  default: unknown;
  kind: string;
  required: boolean;
  choices: unknown[] | null;
  doc: string;
  /** the input dimension this must equal, e.g. "in[-1]" */
  size_of: string | null;
  signed: boolean;
}

export interface TypeSpec {
  type: string;
  category: string;
  doc: string;
  inputs: { name: string; optional: boolean; doc: string }[];
  outputs: { name: string; optional?: boolean }[];
  params: Record<string, ParamSpec>;
  loss: boolean;
}

const catalog = catalogJson as unknown as { types: TypeSpec[]; families: Record<string, string> };
export const CATALOG = catalog.types;
/** family id → title, in the order the library shows them */
export const FAMILIES = catalog.families;
export const TYPES: Record<string, TypeSpec> = Object.fromEntries(CATALOG.map((t) => [t.type, t]));

export function expandDefaults(type: string, params: P = {}): P {
  const t = TYPES[type];
  const out: P = { ...params };
  if (!t) return out;
  for (const [k, p] of Object.entries(t.params)) if (!(k in out) && !p.required) out[k] = p.default;
  return out;
}

export const weightsOf = (type: string, p: P) => RULES[type]?.weights?.(p) ?? {};
export const linearTargetsOf = (type: string, p: P) => RULES[type]?.linearTargets?.(p) ?? {};
export const outFeaturesOf = (type: string, p: P) => RULES[type]?.outFeatures?.(p) ?? null;
