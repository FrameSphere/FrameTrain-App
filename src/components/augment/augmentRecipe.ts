// Rezept fuer die Augmentation — Gegenstueck zu augment::Recipe in Rust.
//
// Die Oberflaeche merkt sich, welche Abwandlungen an sind und wie stark;
// an das Backend geht ein flaches Rezept, in dem eine ausgeschaltete
// Abwandlung 0 bzw. false ist.

export type AugOp =
  | 'flip_h' | 'flip_v' | 'rotate90' | 'rotate' | 'shear' | 'zoom'
  | 'brightness' | 'contrast' | 'saturation' | 'grayscale' | 'blur' | 'noise' | 'jpeg';

export interface Recipe {
  flip_h: boolean; flip_v: boolean; rotate90: boolean;
  rotate: number; shear: number; zoom: number;
  brightness: number; contrast: number; saturation: number;
  grayscale: boolean; blur: number; noise: number; jpeg: boolean;
}

export interface OpDef {
  key: AugOp;
  group: 'geometry' | 'color' | 'quality';
  /** Regler: hoechster Wert, Schritt, Standard und Anzeige. Fehlt er, ist es ein Schalter. */
  range?: { max: number; step: number; def: number; show: (v: number) => string };
}

const pct = (v: number) => `±${Math.round(v * 100)} %`;

export const OPS: OpDef[] = [
  { key: 'flip_h', group: 'geometry' },
  { key: 'flip_v', group: 'geometry' },
  { key: 'rotate90', group: 'geometry' },
  { key: 'rotate', group: 'geometry', range: { max: 45, step: 1, def: 10, show: v => `±${v}°` } },
  { key: 'shear', group: 'geometry', range: { max: 30, step: 1, def: 8, show: v => `±${v}°` } },
  { key: 'zoom', group: 'geometry', range: { max: 0.5, step: 0.05, def: 0.2, show: v => `+${Math.round(v * 100)} %` } },
  { key: 'brightness', group: 'color', range: { max: 0.8, step: 0.05, def: 0.25, show: pct } },
  { key: 'contrast', group: 'color', range: { max: 0.8, step: 0.05, def: 0.25, show: pct } },
  { key: 'saturation', group: 'color', range: { max: 1, step: 0.05, def: 0.4, show: pct } },
  { key: 'grayscale', group: 'color' },
  { key: 'blur', group: 'quality', range: { max: 5, step: 0.5, def: 1.5, show: v => `${v.toFixed(1)} px` } },
  { key: 'noise', group: 'quality', range: { max: 0.25, step: 0.01, def: 0.05, show: v => `${Math.round(v * 100)} %` } },
  { key: 'jpeg', group: 'quality' },
];

export interface RecipeState {
  on: AugOp[];
  strength: Partial<Record<AugOp, number>>;
}

/** Was beim ersten Oeffnen an ist: Abwandlungen, die fast nie schaden. */
export const DEFAULT_STATE: RecipeState = {
  on: ['flip_h', 'rotate', 'zoom', 'brightness', 'contrast'],
  strength: Object.fromEntries(OPS.filter(o => o.range).map(o => [o.key, o.range!.def])),
};

export function toRecipe(state: RecipeState): Recipe {
  const an = (k: AugOp) => state.on.includes(k);
  const wert = (k: AugOp) => {
    if (!an(k)) return 0;
    const def = OPS.find(o => o.key === k)?.range;
    const v = state.strength[k] ?? def?.def ?? 0;
    return Math.min(def?.max ?? v, Math.max(0, v));
  };
  return {
    flip_h: an('flip_h'), flip_v: an('flip_v'), rotate90: an('rotate90'),
    rotate: wert('rotate'), shear: wert('shear'), zoom: wert('zoom'),
    brightness: wert('brightness'), contrast: wert('contrast'), saturation: wert('saturation'),
    grayscale: an('grayscale'), blur: wert('blur'), noise: wert('noise'), jpeg: an('jpeg'),
  };
}

/** Rezept aus einem MCP-Aufruf oder gespeicherten Stand: unbekannte Felder fallen weg. */
export function recipeFromArgs(args: Record<string, unknown>): Recipe {
  const b = (k: string) => args[k] === true;
  const n = (k: string, max: number) => {
    const v = args[k];
    if (typeof v === 'boolean') return v ? (OPS.find(o => o.key === k)?.range?.def ?? 0) : 0;
    return typeof v === 'number' && Number.isFinite(v) ? Math.min(max, Math.max(0, v)) : 0;
  };
  return {
    flip_h: b('flip_h'), flip_v: b('flip_v'), rotate90: b('rotate90'),
    rotate: n('rotate', 45), shear: n('shear', 30), zoom: n('zoom', 0.5),
    brightness: n('brightness', 0.8), contrast: n('contrast', 0.8), saturation: n('saturation', 1),
    grayscale: b('grayscale'), blur: n('blur', 5), noise: n('noise', 0.25), jpeg: b('jpeg'),
  };
}

export function enabledOps(r: Recipe): AugOp[] {
  return OPS.map(o => o.key).filter(k => {
    const v = r[k];
    return typeof v === 'boolean' ? v : v > 0;
  });
}

/** Abwandlungen, die die Bedeutung eines Bildes aendern koennen — dazu ein Hinweis. */
export function riskyOps(state: RecipeState): AugOp[] {
  return (['flip_h', 'flip_v', 'rotate90'] as AugOp[]).filter(k => state.on.includes(k));
}

const SPEICHER = 'ft_augment_recipe';

export function loadState(): RecipeState {
  try {
    const raw = localStorage.getItem(SPEICHER);
    if (!raw) return DEFAULT_STATE;
    const s = JSON.parse(raw) as Partial<RecipeState>;
    const gueltig = new Set(OPS.map(o => o.key));
    return {
      on: Array.isArray(s.on) ? s.on.filter((k): k is AugOp => gueltig.has(k as AugOp)) : DEFAULT_STATE.on,
      strength: { ...DEFAULT_STATE.strength, ...(s.strength ?? {}) },
    };
  } catch {
    return DEFAULT_STATE;
  }
}

export function saveState(s: RecipeState) {
  try { localStorage.setItem(SPEICHER, JSON.stringify(s)); } catch { /* privates Fenster */ }
}

/** Wie viele Bilder entstehen (ohne Ausgleich genau, mit Ausgleich hoechstens). */
export function estimate(images: number, copies: number): number {
  return Math.max(0, images) * Math.max(0, copies);
}
