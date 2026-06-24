/**
 * models.ts — registry of available chat model checkpoints.
 *
 * Each id maps to /models/<id>/ in the public directory.
 * All ids are statically typed via the const assertion so the rest of the
 * codebase can import ModelId and get exhaustive checking for free.
 */

export const MODELS = [
  { id: 'chad-dpo',    label: 'DPO · ckpt (current)' },
  { id: 'chad-dpo450', label: 'DPO @ 450' },
  { id: 'chad-v4f',    label: 'v4-final (SFT)' },
  { id: 'chad-v2',     label: 'v2 (base→v2)' },
] as const;

export type ModelId = (typeof MODELS)[number]['id'];

export const DEFAULT_MODEL_ID: ModelId = 'chad-dpo';
