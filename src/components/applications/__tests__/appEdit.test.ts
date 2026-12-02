import { describe, it, expect } from 'vitest';
import { autoLayout, copyNodes, deleteEdge, deleteNodes, disconnectNode, pasteNodes } from '../appEdit';
import { createFromTemplate } from '../appTemplates';
import { topoOrder, type AppDoc } from '../appModel';

const doc = (): AppDoc => createFromTemplate('sortImages', 'Test', k => k.split('.').pop() ?? k);

describe('appEdit', () => {
  it('kopiert nur Verbindungen zwischen ausgewaehlten Bausteinen', () => {
    const d = doc();
    const [a, b, c] = topoOrder(d)!;
    const clip = copyNodes(d, [a.id, b.id])!;
    expect(clip.nodes.map(n => n.id)).toEqual([a.id, b.id]);
    expect(clip.edges).toHaveLength(1);
    expect(copyNodes(d, [])).toBeNull();
    expect(clip.nodes.some(n => n.id === c.id)).toBe(false);
  });

  it('Einfuegen vergibt neue IDs und Schluessel und verbindet die Kopien', () => {
    const d = doc();
    const order = topoOrder(d)!;
    const clip = copyNodes(d, order.map(n => n.id))!;
    const r = pasteNodes(d, clip);
    expect(r.ids).toHaveLength(d.nodes.length);
    expect(r.doc.nodes).toHaveLength(d.nodes.length * 2);
    expect(r.doc.edges).toHaveLength(d.edges.length * 2);
    const keys = r.doc.nodes.map(n => n.key);
    expect(new Set(keys).size).toBe(keys.length);
    const ids = new Set(r.ids);
    for (const e of r.doc.edges.slice(d.edges.length)) {
      expect(ids.has(e.source) && ids.has(e.target)).toBe(true);
    }
    // "Sortieren nach" zeigt auf das kopierte Modell, nicht auf das Original
    const sort = r.doc.nodes.find(n => ids.has(n.id) && n.type === 'output.sort')!;
    if (sort.config.by) expect(r.doc.nodes.find(n => n.key === sort.config.by && ids.has(n.id))).toBeTruthy();
  });

  it('Einfuegen an einer Stelle setzt die linke obere Ecke dorthin', () => {
    const d = doc();
    const first = topoOrder(d)![0];
    const r = pasteNodes(d, copyNodes(d, [first.id])!, { x: 500, y: 700 });
    const n = r.doc.nodes.find(x => x.id === r.ids[0])!;
    expect([n.x, n.y]).toEqual([500, 700]);
  });

  it('Textvorlagen der Kopie verweisen auf die kopierten Schritte', () => {
    const d = createFromTemplate('speechSummary', 'T', k => k.split('.').pop() ?? k);
    const r = pasteNodes(d, copyNodes(d, d.nodes.map(n => n.id))!);
    const ids = new Set(r.ids);
    const copies = r.doc.nodes.filter(n => ids.has(n.id));
    const copyKeys = new Set(copies.map(n => n.key));
    for (const n of copies) {
      for (const f of ['template', 'question'] as const) {
        const v = n.config[f];
        if (typeof v !== 'string') continue;
        for (const m of v.matchAll(/\{\{\s*([a-zA-Z0-9_]+)/g)) {
          if (m[1] !== 'input') expect(copyKeys.has(m[1])).toBe(true);
        }
      }
    }
  });

  it('Loeschen, Verbindungen loesen, Verbindung loeschen', () => {
    const d = doc();
    const [a, b] = topoOrder(d)!;
    const del = deleteNodes(d, [b.id]);
    expect(del.nodes.some(n => n.id === b.id)).toBe(false);
    expect(del.edges.some(e => e.source === b.id || e.target === b.id)).toBe(false);
    const dis = disconnectNode(d, b.id);
    expect(dis.nodes).toHaveLength(d.nodes.length);
    expect(dis.edges.some(e => e.source === b.id || e.target === b.id)).toBe(false);
    const e = d.edges.find(x => x.source === a.id)!;
    expect(deleteEdge(d, e.id).edges).toHaveLength(d.edges.length - 1);
  });

  it('Anordnen stapelt Ebenen von oben nach unten', () => {
    const d = doc();
    const shuffled = { ...d, nodes: d.nodes.map((n, i) => ({ ...n, x: i * 37, y: 900 - i * 50 })) };
    const out = autoLayout(shuffled);
    const order = topoOrder(out)!;
    for (const e of out.edges) {
      const s = out.nodes.find(n => n.id === e.source)!, t = out.nodes.find(n => n.id === e.target)!;
      expect(t.y).toBeGreaterThan(s.y);
    }
    expect(order).toHaveLength(d.nodes.length);
  });
});
