import { describe, expect, it } from 'vitest';
import { FolderWatcher } from '../appWatch';
import { emptyDoc, newId, newNode, type AppDoc } from '../appModel';
import type { AppRuntime } from '../appEngine';

function setup() {
  const files = new Set<string>(['/in/old.jpg']);
  const ran: string[][] = [];
  let clock = 1_000_000;
  const store = new Map<string, string>();
  const rt: AppRuntime = {
    async infer(_n, req) { ran[ran.length - 1].push(String(req.file)); return { predicted: 'x', confidence: 0.9 }; },
    async listFolder() { return [...files].sort(); },
    async readText() { return ''; },
    async writeText() {},
    async copyFile(src) { return src; },
    async cropImage() { return []; },
  };
  const watcher = new FolderWatcher({
    rt, now: () => clock,
    storage: { getItem: k => store.get(k) ?? null, setItem: (k, v) => { store.set(k, v); }, removeItem: k => { store.delete(k); } },
    onRun: () => {},
  });
  const d0 = emptyDoc('W');
  const input = newNode('input.folder', 'In', [], 0, 0, { path: '/in', watch: true, watchSince: 1, interval: 10 });
  const model = newNode('model', 'M', ['in'], 0, 100, { versionId: 'v' });
  const out = newNode('output.result', 'R', ['in', 'm'], 0, 200);
  const doc: AppDoc = { ...d0, nodes: [input, model, out], edges: [
    { id: newId('e'), source: input.id, target: model.id, sourceHandle: 'out' },
    { id: newId('e'), source: model.id, target: out.id, sourceHandle: 'out' },
  ] };
  // Jeder Lauf bekommt eine eigene Liste der verarbeiteten Dateien
  const origRun = rt.infer;
  rt.infer = async (n, req) => { if (!ran.length || ran[ran.length - 1].includes(String(req.file))) ran.push([]); return origRun(n, req); };
  const step = async (sec = 11) => { clock += sec * 1000; await watcher.tick([doc]); };
  return { files, ran, watcher, doc, step, store };
}

describe('Ordner beobachten', () => {
  it('Vorhandenes bleibt liegen, neue Dateien laufen ab dem zweiten Blick', async () => {
    const w = setup();
    await w.step();                         // Einschalten: old.jpg gilt als gesehen
    w.files.add('/in/new.jpg');
    await w.step();                         // neu entdeckt, wartet noch
    expect(w.ran.flat()).toEqual([]);
    await w.step();                         // noch da: laeuft
    expect(w.ran.flat()).toEqual(['/in/new.jpg']);
    expect(w.watcher.getStatus(w.doc.id)).toMatchObject({ processed: 1, running: false, lastError: null });
    await w.step();
    expect(w.ran.flat()).toEqual(['/in/new.jpg']);  // nicht doppelt
  });

  it('wartet das Intervall ab', async () => {
    const w = setup();
    await w.step();
    w.files.add('/in/a.jpg');
    await w.step(3);
    await w.step(3);
    expect(w.watcher.getStatus(w.doc.id)?.processed).toBe(0);
  });

  it('meldet, wenn die Application nicht laufen kann', async () => {
    const w = setup();
    w.doc.nodes[1].config.versionId = '';
    await w.step();
    expect(w.watcher.getStatus(w.doc.id)?.blocked).toBe('noModel');
  });

  it('neu eingeschaltet (anderes watchSince) faengt von vorn an', async () => {
    const w = setup();
    await w.step();
    w.files.add('/in/b.jpg');
    w.doc.nodes[0].config.watchSince = 2;
    await w.step();
    await w.step();
    expect(w.ran.flat()).toEqual([]);
  });
});
