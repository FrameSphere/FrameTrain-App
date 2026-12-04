// Gemeinsame Teile der Augmentations-Werkzeuge (studio_augment*, datasets_augment*).

import { call, S, ToolArgError, ToolFailure } from '../util';
import type { JsonSchema, ToolArgs } from '../types';
import { enabledOps, recipeFromArgs, type Recipe } from '../../components/augment/augmentRecipe';

export const RECIPE_PROPS: Record<string, JsonSchema> = {
  flip_h: S.bool('Mirror left/right. Safe for most photos; turn off for text, digits, arrows or traffic signs.'),
  flip_v: S.bool('Mirror top/bottom. Only where up/down does not matter (aerial images, microscopy).'),
  rotate90: S.bool('Rotate by 90, 180 or 270 degrees. Only where orientation does not matter.'),
  rotate: S.num('Free rotation, max degrees in either direction (0-45, e.g. 10). 0 = off.', { minimum: 0, maximum: 45 }),
  shear: S.num('Shear/distort, max degrees (0-30, e.g. 8). 0 = off.', { minimum: 0, maximum: 30 }),
  zoom: S.num('Zoom in by up to this fraction with a random crop (0-0.5, e.g. 0.2). 0 = off.', { minimum: 0, maximum: 0.5 }),
  brightness: S.num('Brightness change, max fraction (0-0.8, e.g. 0.25). 0 = off.', { minimum: 0, maximum: 0.8 }),
  contrast: S.num('Contrast change, max fraction (0-0.8, e.g. 0.25). 0 = off.', { minimum: 0, maximum: 0.8 }),
  saturation: S.num('Saturation change, max fraction (0-1, e.g. 0.4). 0 = off.', { minimum: 0, maximum: 1 }),
  grayscale: S.bool('Black and white (stays 3-channel).'),
  blur: S.num('Gaussian blur, max strength in pixels relative to a 640 px image (0-5, e.g. 1.5). 0 = off.', { minimum: 0, maximum: 5 }),
  noise: S.num('Sensor noise, max standard deviation as a fraction of 255 (0-0.25, e.g. 0.05). 0 = off.', { minimum: 0, maximum: 0.25 }),
  jpeg: S.bool('JPEG compression artefacts (quality 25-60).'),
};

export const RECIPE_HINT = 'Each enabled change is applied to a copy with 50 % probability (at least one always), with a random strength up to the given maximum, so copies differ. Geometric changes move boxes and polygons with the pixels; boxes that end up mostly outside the image are dropped.';

export function recipeArg(args: ToolArgs): Recipe {
  const r = recipeFromArgs(args as Record<string, unknown>);
  if (enabledOps(r).length === 0) {
    throw new ToolArgError('Enable at least one change, e.g. flip_h: true, rotate: 10, brightness: 0.25.');
  }
  return r;
}

export function copiesArg(args: ToolArgs): number {
  const v = args.copies;
  if (v === undefined || v === null) return 3;
  if (typeof v !== 'number' || !Number.isInteger(v) || v < 1 || v > 10) throw new ToolArgError('copies must be an integer from 1 to 10.');
  return v;
}

export interface PreviewItem { data_url: string; boxes: { cls: number }[]; ops: string[]; width: number; height: number }

/** Vorschau als Bilder fuer den KI-Client: Boxen eingezeichnet. */
export async function previewImages(imagePath: string, boxes: unknown[], recipe: Recipe, count: number, seed: number) {
  let items: PreviewItem[];
  try {
    items = await call<PreviewItem[]>('augment_preview', {
      imagePath, boxes, recipe, count, seed, maxSide: 640, draw: true,
    });
  } catch (e) {
    throw new ToolFailure(`Preview failed: ${(e as Error).message ?? e}`);
  }
  const images = items.map(i => {
    const comma = i.data_url.indexOf(',');
    return { data: i.data_url.slice(comma + 1), mimeType: 'image/jpeg' };
  });
  const lines = items.map((i, n) => `${n + 2}. ${i.ops.join(', ')} (${i.boxes.length} box(es))`);
  return { images, lines };
}

export function opsText(r: Recipe): string {
  return enabledOps(r).join(', ');
}
