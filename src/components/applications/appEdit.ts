// Bearbeitungs-Schritte fuer den Editor: Kopieren, Einfuegen, Duplizieren,
// Loeschen, Verbindungen loesen, automatisch anordnen. Reine Funktionen auf
// AppDoc, damit sie ohne Oberflaeche getestet werden koennen.

import { newId, slugKey, topoOrder, uniqueKey, type AppDoc, type AppEdge, type AppNode } from './appModel';

export interface Clip { nodes: AppNode[]; edges: AppEdge[] }

/** Ausgewaehlte Bausteine samt der Verbindungen zwischen ihnen. */
export function copyNodes(doc: AppDoc, ids: string[]): Clip | null {
  const set = new Set(ids);
  const nodes = doc.nodes.filter(n => set.has(n.id));
  if (!nodes.length) return null;
  const edges = doc.edges.filter(e => set.has(e.source) && set.has(e.target));
  return structuredClone({ nodes, edges });
}

const REF_FIELDS = ['template', 'question', 'by'] as const;

/**
 * Fuegt eine Ablage ein. `at` ist die gewuenschte Position der linken oberen
 * Ecke; ohne `at` landen die Kopien leicht versetzt neben den Originalen.
 * Gibt das neue Dokument und die IDs der eingefuegten Bausteine zurueck.
 */
export function pasteNodes(doc: AppDoc, clip: Clip, at?: { x: number; y: number }): { doc: AppDoc; ids: string[] } {
  const taken = doc.nodes.map(n => n.key);
  const minX = Math.min(...clip.nodes.map(n => n.x));
  const minY = Math.min(...clip.nodes.map(n => n.y));
  const dx = at ? at.x - minX : 40;
  const dy = at ? at.y - minY : 40;
  const idMap = new Map<string, string>();
  const keyMap = new Map<string, string>();
  const nodes: AppNode[] = clip.nodes.map(n => {
    const base = slugKey(n.label) || n.key;
    const key = uniqueKey(base, taken);
    taken.push(key);
    const suffix = key.startsWith(`${base}_`) ? key.slice(base.length + 1) : '';
    const id = newId('n');
    idMap.set(n.id, id);
    keyMap.set(n.key, key);
    return { ...structuredClone(n), id, key, label: suffix ? `${n.label} ${suffix}` : n.label, x: Math.round(n.x + dx), y: Math.round(n.y + dy) };
  });
  // Verweise der Kopien auf mitkopierte Schritte ({{schritt.feld}}, "Sortieren nach") umstellen
  for (const n of nodes) {
    for (const f of REF_FIELDS) {
      const v = n.config[f];
      if (typeof v !== 'string' || !v) continue;
      if (f === 'by') { if (keyMap.has(v)) n.config[f] = keyMap.get(v); continue; }
      n.config[f] = v.replace(/\{\{\s*([a-zA-Z0-9_]+)/g, (m, k: string) => (keyMap.has(k) ? m.replace(k, keyMap.get(k)!) : m));
    }
  }
  const edges: AppEdge[] = clip.edges
    .filter(e => idMap.has(e.source) && idMap.has(e.target))
    .map(e => ({ ...e, id: newId('e'), source: idMap.get(e.source)!, target: idMap.get(e.target)! }));
  return { doc: { ...doc, nodes: [...doc.nodes, ...nodes], edges: [...doc.edges, ...edges] }, ids: nodes.map(n => n.id) };
}

export function deleteNodes(doc: AppDoc, ids: string[]): AppDoc {
  const set = new Set(ids);
  return { ...doc, nodes: doc.nodes.filter(n => !set.has(n.id)), edges: doc.edges.filter(e => !set.has(e.source) && !set.has(e.target)) };
}

export function disconnectNode(doc: AppDoc, id: string): AppDoc {
  return { ...doc, edges: doc.edges.filter(e => e.source !== id && e.target !== id) };
}

export function deleteEdge(doc: AppDoc, id: string): AppDoc {
  return { ...doc, edges: doc.edges.filter(e => e.id !== id) };
}

export const LAYOUT_DX = 250;
export const LAYOUT_DY = 140;

/**
 * Ordnet die Bausteine in Ebenen von oben nach unten an: jede Ebene ist die
 * laengste Kette ab einer Eingabe. Innerhalb einer Ebene bleibt die bisherige
 * Reihenfolge von links nach rechts erhalten. Bei einem Kreis bleibt alles stehen.
 */
export function autoLayout(doc: AppDoc): AppDoc {
  const order = topoOrder(doc);
  if (!order || !doc.nodes.length) return doc;
  const depth = new Map<string, number>();
  for (const n of order) {
    const ins = doc.edges.filter(e => e.target === n.id).map(e => (depth.get(e.source) ?? 0) + 1);
    depth.set(n.id, ins.length ? Math.max(...ins) : 0);
  }
  const layers = new Map<number, AppNode[]>();
  for (const n of doc.nodes) {
    const d = depth.get(n.id) ?? 0;
    layers.set(d, [...(layers.get(d) ?? []), n]);
  }
  const cx = doc.nodes.reduce((s, n) => s + n.x, 0) / doc.nodes.length;
  const top = Math.min(...doc.nodes.map(n => n.y));
  const pos = new Map<string, { x: number; y: number }>();
  for (const [d, list] of layers) {
    const sorted = [...list].sort((a, b) => a.x - b.x);
    sorted.forEach((n, i) => pos.set(n.id, {
      x: Math.round(cx + (i - (sorted.length - 1) / 2) * LAYOUT_DX),
      y: Math.round(top + d * LAYOUT_DY),
    }));
  }
  return { ...doc, nodes: doc.nodes.map(n => ({ ...n, ...pos.get(n.id)! })) };
}
