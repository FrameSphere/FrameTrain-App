import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { mkdtempSync, writeFileSync, readFileSync, mkdirSync, existsSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync, execFileSync, spawn } from 'node:child_process';

/** Asynchron starten: der Fake-Server laeuft im selben Prozess */
function runPy(py: string, args: string[], cwd: string): Promise<{ stdout: string; stderr: string; status: number | null }> {
  return new Promise(ok => {
    const p = spawn(py, args, { cwd });
    let stdout = '', stderr = '';
    p.stdout.on('data', d => { stdout += d; });
    p.stderr.on('data', d => { stderr += d; });
    p.on('close', status => ok({ stdout, stderr, status }));
  });
}
import http from 'node:http';
import {
  compare, emptyDoc, fmtValue, newId, newNode, renameNode, renderTemplate, slugKey, topoOrder, validateApp,
  type AppDoc, type AppNode, type Handle, type NodeType,
} from '../appModel';
import { parseTable, runApp, type AppRuntime, type InferRequest } from '../appEngine';
import { exportFiles, generateAppPy, pyValue } from '../appCodegen';
import { createFromTemplate, TEMPLATES } from '../appTemplates';

const t = (k: string) => k.split('.').pop()!;

function doc(steps: [NodeType, string, Record<string, any>?][], links: [number, number, Handle?][]): AppDoc {
  const d = emptyDoc('Test');
  const nodes: AppNode[] = [];
  steps.forEach(([type, label, config], i) => nodes.push(newNode(type, label, nodes.map(n => n.key), 0, i * 100, config)));
  return { ...d, nodes, edges: links.map(([a, b, h]) => ({ id: newId('e'), source: nodes[a].id, target: nodes[b].id, sourceHandle: h ?? 'out' })) };
}

/** Deterministisches Fake-Modell: Bilder → Klasse aus dem Dateinamen, Text → Laenge */
function fakeInfer(model: string, req: InferRequest) {
  if (model.includes('det') && req.file) {
    // Erkennung: zwei Treffer (Auto, Person), Pixel-Koordinaten wie YOLO
    return {
      predicted: '2 Objekte', confidence: null, inference_ms: 7,
      top_predictions: [{ label: 'car', score: 0.9 }],
      boxes: [
        { label: 'car', confidence: 0.9, x1: 0, y1: 0, x2: 50, y2: 40 },
        { label: 'person', confidence: 0.6, x1: 60, y1: 0, x2: 100, y2: 90 },
      ],
    };
  }
  if (req.file) {
    const base = req.file.split('/').pop()!;
    const label = base.split('_')[0];
    return { predicted: label, confidence: base.includes('blur') ? 0.41 : 0.93, top_predictions: [{ label, score: 0.93 }], inference_ms: 5 };
  }
  const text = req.text ?? '';
  if (model.includes('llm')) return { predicted: `Kurz: ${text.slice(0, 20)}`, inference_ms: 9 };
  return { predicted: text.length > 10 ? 'lang' : 'kurz', confidence: 0.875, inference_ms: 3 };
}

function memRuntime(files: Record<string, string> = {}): AppRuntime & { written: Record<string, string>; copied: string[]; calls: InferRequest[]; crops: { src: string; labels: string[]; padding: number }[] } {
  const rt = {
    written: {} as Record<string, string>,
    copied: [] as string[],
    calls: [] as InferRequest[],
    async infer(node: AppNode, req: InferRequest) { rt.calls.push(req); return fakeInfer(String(node.config.versionId), req); },
    async listFolder(path: string) { return Object.keys(files).filter(f => f.startsWith(path + '/')).sort(); },
    async readText(path: string) { if (!(path in files)) throw new Error('missing ' + path); return files[path]; },
    async writeText(path: string, content: string, append: boolean, header?: string) {
      const prev = rt.written[path] ?? '';
      rt.written[path] = append ? (prev ? prev : (header ?? '')) + content : content;
    },
    async copyFile(src: string, folder: string, sub: string) { const d = `${folder}/${sub}/${src.split('/').pop()}`; rt.copied.push(d); return d; },
    crops: [] as { src: string; labels: string[]; padding: number }[],
    async cropImage(src: string, rects: { label: string }[], folder: string, padding: number) {
      rt.crops.push({ src, labels: rects.map(r => r.label), padding });
      // Dateiname beginnt mit der Klasse: das Fake-Modell liest sie daraus
      return rects.map((r, i) => `${folder || '/cache'}/${r.label}_${i + 1}.jpg`);
    },
  };
  return rt;
}

describe('appModel', () => {
  it('macht Python-taugliche Schluessel', () => {
    expect(slugKey('Früchte Klassifikator')).toBe('fruechte_klassifikator');
    expect(slugKey('3 Bilder')).toBe('s_3_bilder');
    expect(slugKey('input')).toBe('input_1');
    expect(slugKey('!!!')).toBe('schritt');
  });

  it('formatiert Zahlen wie Python', () => {
    expect(fmtValue(0.93456)).toBe('0.9346');
    expect(fmtValue(1)).toBe('1');
    expect(fmtValue(true)).toBe('true');
    expect(fmtValue(null)).toBe('');
  });

  it('fuellt Vorlagen', () => {
    const values = { modell: { label: 'Apfel', confidence: 0.912345 } };
    expect(renderTemplate('{{modell}} {{modell.confidence}} {{input.text}} {{fehlt.x}}', values, { text: 'hi' })).toBe('Apfel 0.9123 hi ');
  });

  it('vergleicht Zahlen mit Komma und Text ohne Gross/Klein', () => {
    expect(compare(0.85, 'gte', '0,8')).toBe(true);
    expect(compare('Apfel', 'eq', 'apfel')).toBe(true);
    expect(compare('abc', 'gt', '1')).toBe(false);
    expect(compare('', 'empty', '')).toBe(true);
  });

  it('erkennt Kreise und fehlende Angaben', () => {
    const d = doc([['input.text', 'Text'], ['model', 'M'], ['output.result', 'R']], [[0, 1], [1, 2]]);
    expect(validateApp(d).map(i => i.code)).toContain('noModel');
    const cyc = { ...d, edges: [...d.edges, { id: 'x', source: d.nodes[2].id, target: d.nodes[1].id, sourceHandle: 'out' as Handle }] };
    expect(topoOrder(cyc)).toBeNull();
    expect(validateApp(cyc).map(i => i.code)).toContain('cycle');
  });

  it('zieht Vorlagen beim Umbenennen nach', () => {
    const d = doc([['input.text', 'Text'], ['template', 'T', { template: '{{text.text}} / {{text}}' }]], [[0, 1]]);
    const r = renameNode(d, d.nodes[0].id, 'Eingang');
    expect(r.nodes[0].key).toBe('eingang');
    expect(r.nodes[1].config.template).toBe('{{eingang.text}} / {{eingang}}');
  });

  it('alle Vorlagen ergeben gueltige Graphen', () => {
    for (const tpl of TEMPLATES) {
      const d = createFromTemplate(tpl.id, 'x', t);
      expect(topoOrder(d)).not.toBeNull();
      expect(validateApp(d).filter(i => i.code === 'cycle' || i.code === 'twoBatches')).toEqual([]);
    }
  });
});

describe('appEngine', () => {
  it('sortiert einen Ordner und schreibt Unsicheres in eine CSV', async () => {
    const d = doc([
      ['input.folder', 'Fotos', { path: '/in', accept: 'image' }],
      ['model', 'Klassifikator', { versionId: 'v1' }],
      ['condition', 'Sicher', { field: 'confidence', op: 'gte', value: '0.8' }],
      ['output.sort', 'Sortiert', { folder: '/out' }],
      ['output.table', 'Unsicher', { path: '/out/unsicher.csv', format: 'csv' }],
    ], [[0, 1], [1, 2], [2, 3, 'yes'], [2, 4, 'no']]);
    const rt = memRuntime({ '/in/apfel_1.jpg': '', '/in/birne_blur.jpg': '', '/in/apfel_2.png': '' });
    const s = await runApp(d, {}, rt);
    expect(s.fatal).toBeUndefined();
    expect(s.total).toBe(3);
    expect(s.sorted).toBe(2);
    expect(rt.copied).toEqual(['/out/apfel/apfel_1.jpg', '/out/apfel/apfel_2.png']);
    expect(rt.written['/out/unsicher.csv']).toBe(
      'item,fotos.name,fotos.file,klassifikator.text,klassifikator.label,klassifikator.confidence,sicher.text,sicher.label,sicher.confidence\n'
      + 'birne_blur.jpg,birne_blur.jpg,/in/birne_blur.jpg,birne,birne,0.41,birne,birne,0.41\n');
  });

  it('Fehler stoppt nur den Zweig', async () => {
    const d = doc([['input.text', 'Text'], ['model', 'M', { versionId: 'v1' }], ['output.result', 'R'], ['output.result', 'Echo']], [[0, 1], [1, 2], [0, 3]]);
    const rt = memRuntime();
    rt.infer = async () => { throw new Error('kaputt'); };
    const s = await runApp(d, { text: { text: 'hallo' } }, rt);
    expect(s.items[0].errors).toEqual({ m: 'kaputt' });
    expect(s.items[0].results).toEqual([{ key: 'echo', label: 'Echo', text: 'hallo' }]);
  });

  it('liest CSV mit Semikolon und Anfuehrungszeichen', () => {
    const { columns, rows } = parseTable('id;text\n1;"Hallo; Welt"\n2;"zwei\nZeilen"\n');
    expect(columns).toEqual(['id', 'text']);
    expect(rows[1].text).toBe('zwei\nZeilen');
  });

  it('stoppt auf Wunsch', async () => {
    const d = doc([['input.folder', 'F', { path: '/in' }], ['output.result', 'R']], [[0, 1]]);
    const signal = { aborted: false };
    const s = await runApp(d, {}, memRuntime({ '/in/a': '', '/in/b': '', '/in/c': '' }), { signal, onItem: () => { signal.aborted = true; } });
    expect(s.done).toBe(1);
    expect(s.stopped).toBe(true);
  });
});

describe('appCodegen', () => {
  it('schreibt Python-Literale', () => {
    expect(pyValue({ a: true, b: null, c: [1, 'x'] })).toBe('{\n    "a": True,\n    "b": None,\n    "c": [\n        1,\n        "x",\n    ],\n}');
  });

  it('erzeugt kompilierbares Python fuer alle Vorlagen', () => {
    const py = (() => { try { execFileSync('python3', ['--version']); return 'python3'; } catch { return null; } })();
    if (!py) return;
    const dir = mkdtempSync(join(tmpdir(), 'ftapp-'));
    for (const tpl of TEMPLATES) {
      const d = createFromTemplate(tpl.id, `App ${tpl.id}`, t);
      writeFileSync(join(dir, `${tpl.id}.py`), generateAppPy(d));
    }
    const r = spawnSync(py, ['-m', 'py_compile', ...TEMPLATES.map(x => join(dir, `${x.id}.py`))], { encoding: 'utf8' });
    expect(r.stderr).toBe('');
    expect(r.status).toBe(0);
  });
});

// Exportierter Code gegen eine nachgebaute FrameTrain-API: muss dasselbe
// liefern wie die Ausfuehrung in der App.
describe('Export gleich App', () => {
  const python = (() => { try { execFileSync('python3', ['--version']); return 'python3'; } catch { return null; } })();
  let server: http.Server;
  let port = 0;
  const seen: Record<string, unknown>[] = [];

  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        const j = JSON.parse(body || '{}');
        seen.push(j);
        if (req.headers.authorization !== 'Bearer ft-test') { res.writeHead(401); res.end('{"error":{"message":"token"}}'); return; }
        const result = fakeInfer(String(j.model), { text: j.text, file: j.file_path });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ model: j.model, result }));
      });
    });
    await new Promise<void>(ok => server.listen(0, '127.0.0.1', () => ok()));
    port = (server.address() as { port: number }).port;
  });
  afterAll(() => { server?.close(); });

  it('Ordner sortieren + Tabelle + Textvorlage + LLM', async () => {
    if (!python) return;
    const base = mkdtempSync(join(tmpdir(), 'ftapp-run-'));
    const inDir = join(base, 'in');
    mkdirSync(inDir);
    for (const f of ['apfel_1.jpg', 'birne_blur.jpg', 'kiwi_3.png', 'notiz.txt']) writeFileSync(join(inDir, f), 'x');

    const d = doc([
      ['input.folder', 'Fotos', { path: inDir, accept: 'image' }],
      ['model', 'Klassifikator', { versionId: 'v1' }],
      ['condition', 'Sicher', { field: 'confidence', op: 'gte', value: '0,8' }],
      ['output.sort', 'Sortiert', { folder: join(base, 'out') }],
      ['template', 'Satz', { template: 'Bild {{fotos.name}} ist {{klassifikator}} ({{klassifikator.confidence}})' }],
      ['model', 'Zusammenfassung', { versionId: 'llm1', maxTokens: 64 }],
      ['output.result', 'Antwort'],
      ['output.table', 'Liste', { path: join(base, 'liste.csv'), format: 'csv' }],
    ], [[0, 1], [1, 2], [2, 3, 'yes'], [2, 4, 'no'], [4, 5], [5, 6], [1, 7]]);

    // In der App
    const rt = memRuntime(Object.fromEntries(['apfel_1.jpg', 'birne_blur.jpg', 'kiwi_3.png'].map(f => [join(inDir, f), ''])));
    const app = await runApp(d, {}, rt);

    // Exportiert
    const outDir = join(base, 'export');
    mkdirSync(outDir);
    for (const f of exportFiles(d, 'api', `http://127.0.0.1:${port}/v1`)) writeFileSync(join(outDir, f.path), f.content);
    writeFileSync(join(outDir, 'models.json'), JSON.stringify({ klassifikator: { version_id: 'v1' }, zusammenfassung: { version_id: 'llm1' } }));
    writeFileSync(join(outDir, '.frametrain_token'), 'ft-test\n');
    const r = await runPy(python, ['app.py', '--json'], outDir);
    expect(r.stderr).toBe('');
    const exported = JSON.parse(r.stdout);

    expect(exported.total).toBe(app.total);
    expect(exported.sorted).toBe(app.sorted);
    expect(exported.items.map((i: { results: unknown }) => i.results)).toEqual(app.items.map(i => i.results));
    expect(exported.items.map((i: { name: string }) => i.name)).toEqual(app.items.map(i => i.name));
    expect(readdirSync(join(base, 'out'))).toEqual(['apfel', 'kiwi']);
    expect(readFileSync(join(base, 'liste.csv'), 'utf8')).toBe(rt.written[join(base, 'liste.csv')]);
    expect(seen.find(s => s.model === 'llm1')?.params).toEqual({ max_new_tokens: 64 });
    expect(existsSync(join(base, 'out', 'apfel', 'apfel_1.jpg'))).toBe(true);
  });

  it('CSV-Stapel mit Text-Modell und Fehlertext ohne Token', async () => {
    if (!python) return;
    const base = mkdtempSync(join(tmpdir(), 'ftapp-csv-'));
    writeFileSync(join(base, 'daten.csv'), 'id;text\n1;kurz\n2;"ein, langer Text"\n');
    const d = doc([
      ['input.table', 'Daten', { path: join(base, 'daten.csv'), column: 'text' }],
      ['model', 'Laenge', { versionId: 'v2' }],
      ['output.result', 'Ergebnis'],
    ], [[0, 1], [1, 2]]);
    const app = await runApp(d, {}, memRuntime({ [join(base, 'daten.csv')]: readFileSync(join(base, 'daten.csv'), 'utf8') }));
    const outDir = join(base, 'export');
    mkdirSync(outDir);
    for (const f of exportFiles(d, 'api', `http://127.0.0.1:${port}/v1`)) writeFileSync(join(outDir, f.path), f.content);
    writeFileSync(join(outDir, 'models.json'), JSON.stringify({ laenge: { version_id: 'v2' } }));
    writeFileSync(join(outDir, '.frametrain_token'), 'ft-test');
    const ok = JSON.parse((await runPy(python, ['app.py', '--json'], outDir)).stdout);
    expect(ok.items.map((i: { results: unknown }) => i.results)).toEqual(app.items.map(i => i.results));

    writeFileSync(join(outDir, '.frametrain_token'), 'falsch');
    const bad = JSON.parse((await runPy(python, ['app.py', '--json', '--limit', '1'], outDir)).stdout);
    expect(bad.items[0].errors.laenge).toBe('token');
  });
});

describe('Export gleich App: Verzweigen und Ausschneiden', () => {
  const python = (() => { try { execFileSync('python3', ['-c', 'import PIL']); return 'python3'; } catch { return null; } })();
  let server: http.Server;
  let port = 0;
  beforeAll(async () => {
    server = http.createServer((req, res) => {
      let body = '';
      req.on('data', c => { body += c; });
      req.on('end', () => {
        const j = JSON.parse(body || '{}');
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ model: j.model, result: fakeInfer(String(j.model), { text: j.text, file: j.file_path }) }));
      });
    });
    await new Promise<void>(ok => server.listen(0, '127.0.0.1', () => ok()));
    port = (server.address() as { port: number }).port;
  });
  afterAll(() => { server?.close(); });

  it('Treffer ausschneiden, je Ausschnitt verzweigen, Tabelle wie in der App', async () => {
    if (!python) return;
    const base = mkdtempSync(join(tmpdir(), 'ftapp-crop-'));
    const inDir = join(base, 'in');
    mkdirSync(inDir);
    execFileSync(python, ['-c', 'import sys; from PIL import Image; Image.new("RGB", (120, 100), (200, 30, 30)).save(sys.argv[1])', join(inDir, 'street.jpg')]);
    const crops = join(base, 'crops');
    const d = doc([
      ['input.folder', 'Fotos', { path: inDir, accept: 'image' }],
      ['model', 'Finder', { versionId: 'det' }],
      ['crop', 'Ausschnitte', { which: 'all', padding: 0.1, folder: crops }],
      ['switch', 'Weiche', { field: 'label', cases: [{ id: 'c1', value: 'car' }] }],
      ['output.result', 'Auto'],
      ['output.result', 'Sonst'],
      ['output.table', 'Liste', { path: join(base, 'liste.csv'), format: 'csv' }],
      ['output.result', 'Anzahl'],
    ], [[0, 1], [1, 2], [2, 3], [3, 4, 'c1'], [3, 5, 'other'], [2, 6], [1, 7]]);

    // In der App, Dateinamen wie in Rust/Python
    const rt = memRuntime({ [join(inDir, 'street.jpg')]: '' });
    rt.cropImage = async (src, rects, folder) => rects.map((r, i) => `${folder}/street_${i + 1}_${r.label}.jpg`);
    const app = await runApp(d, {}, rt);

    const outDir = join(base, 'export');
    mkdirSync(outDir);
    for (const f of exportFiles(d, 'api', `http://127.0.0.1:${port}/v1`)) writeFileSync(join(outDir, f.path), f.content);
    writeFileSync(join(outDir, 'models.json'), JSON.stringify({ finder: { version_id: 'det' } }));
    writeFileSync(join(outDir, '.frametrain_token'), 'ft-test');
    const r = await runPy(python, ['app.py', '--json'], outDir);
    expect(r.stderr).toBe('');
    const exported = JSON.parse(r.stdout);

    expect(app.items[0].results.map(x => x.label)).toEqual(['Auto #1', 'Sonst #2', 'Anzahl']);
    expect(exported.items.map((i: { results: unknown }) => i.results)).toEqual(app.items.map(i => i.results));
    expect(readFileSync(join(base, 'liste.csv'), 'utf8')).toBe(rt.written[join(base, 'liste.csv')]);
    expect(readdirSync(crops).sort()).toEqual(['street_1_car.jpg', 'street_2_person.jpg']);
    const size = execFileSync(python, ['-c', 'import sys; from PIL import Image; print(Image.open(sys.argv[1]).size)', join(crops, 'street_1_car.jpg')]).toString().trim();
    expect(size).toBe('(55, 44)');
    expect(exportFiles(d, 'api', '').find(f => f.path === 'requirements.txt')!.content).toContain('pillow');
  });

  it('Python waehlt dieselben Treffer wie die App', async () => {
    if (!python) return;
    const { cropRects } = await import('../appModel');
    const value = fakeInfer('det', { file: '/x.jpg' });
    const cfgs = [{ which: 'best' }, { which: 'largest' }, { which: 'all', labels: 'Person' }, { which: 'all', minConfidence: 0.8 }, { which: 'all', labels: 'dog' },
      { which: 'all' }];
    const dir = join(__dirname, '..', 'runtime');
    const out = JSON.parse(execFileSync(python, ['-c', [
      'import json,sys; sys.path.insert(0, sys.argv[1]); import ft_app as f',
      'v=json.loads(sys.argv[2]); cfgs=json.loads(sys.argv[3])',
      'print(json.dumps([[r["label"] for r in f.crop_rects(v, c)] for c in cfgs]))',
    ].join('\n'), dir, JSON.stringify(value), JSON.stringify(cfgs)]).toString());
    expect(out).toEqual(cfgs.map(c => cropRects(value, c).map(r => r.label)));
  });

  it('Ordner beobachten steht im Export', () => {
    const d = doc([['input.folder', 'Fotos', { path: '/in', watch: true, interval: 30 }], ['output.result', 'R']], [[0, 1]]);
    const app = generateAppPy(d);
    expect(app).toContain('"watch": True');
    expect(app).toContain('"interval": 30');
    expect(app).toContain('--watch');
  });
});

describe('Applications: Texte je Baustein', () => {
  it('jeder Baustein hat Name und Hinweis in DE und EN', async () => {
    const { PALETTE } = await import('../appModel');
    for (const lang of ['de', 'en']) {
      const loc = JSON.parse(readFileSync(join(__dirname, `../../../locales/${lang}.json`), 'utf8'));
      for (const g of PALETTE) for (const type of g.types) {
        const k = type.replace('.', '_');
        expect(loc.applications.node[k], `${lang} node ${k}`).toBeTruthy();
        expect(loc.applications.nodeHint[k], `${lang} nodeHint ${k}`).toBeTruthy();
      }
    }
  });
});

describe('Applications: Befunde Live-Test 1.12.0', () => {
  it('CSV-Ausgabe uebernimmt die Original-Spalten der Eingabetabelle', async () => {
    const { flattenRow } = await import('../appModel');
    const row = flattenRow(['table', 'cls'], {
      table: { text: 'gut', name: '#1', row: { id: '7', text: 'gut' } },
      cls: { label: 'pos', text: 'pos', confidence: 0.9 },
    });
    expect(row).toEqual({ id: '7', text: 'gut', 'cls.text': 'pos', 'cls.label': 'pos', 'cls.confidence': 0.9 });
  });
  it('Erkennung ohne Treffer: kein internes "Keine Objekte" als Label', async () => {
    const { modelValue } = await import('../appModel');
    const none = modelValue({ predicted: 'Keine Objekte', confidence: null, top_predictions: [], boxes: [] });
    expect(none.label).toBe('');
    expect(none.text).toBe('');
    expect(none.count).toBe(0);
    const hit = modelValue({ predicted: '2x person', confidence: 0.91, top_predictions: [{ label: 'person', score: 0.91 }], boxes: [{}, {}] });
    expect(hit.label).toBe('person');
    expect(hit.text).toBe('2x person');
    expect(hit.count).toBe(2);
  });
  it('Python-Laufzeit verhaelt sich gleich', () => {
    const dir = join(__dirname, '..', 'runtime');
    const out = execFileSync('python3', ['-c', [
      'import json,sys; sys.path.insert(0, sys.argv[1]); import ft_app as f',
      'a=f.flatten_row(["table","cls"],{"table":{"text":"gut","name":"#1","row":{"id":"7","text":"gut"}},"cls":{"label":"pos","text":"pos","confidence":0.9}})',
      'b=f.model_value({"predicted":"Keine Objekte","confidence":None,"top_predictions":[],"boxes":[]})',
      'c=sorted(f.flatten_row(["d"],{"d":b}).keys())',
      'd=sorted(f.flatten_row(["d"],{"d":f.model_value({"predicted":"1x person","confidence":0.9,"top_predictions":[{"label":"person","score":0.9}],"boxes":[{}]})}).keys())',
      'print(json.dumps([a,b,c,d]))',
    ].join('\n'), dir]).toString();
    const [a, b, c, d] = JSON.parse(out);
    expect(a).toEqual({ id: '7', text: 'gut', 'cls.text': 'pos', 'cls.label': 'pos', 'cls.confidence': 0.9 });
    expect(b.label).toBe('');
    expect(b.text).toBe('');
    expect(c).toEqual(d);
  });
  it('Erkennung mit und ohne Treffer ergibt dieselben CSV-Spalten (Anhaengen bleibt sauber)', async () => {
    const { modelValue, flattenRow } = await import('../appModel');
    const none = flattenRow(['det'], { det: modelValue({ predicted: 'Keine Objekte', confidence: null, top_predictions: [], boxes: [] }) });
    const hit = flattenRow(['det'], { det: modelValue({ predicted: '1x person', confidence: 0.9, top_predictions: [{ label: 'person', score: 0.9 }], boxes: [{}] }) });
    expect(Object.keys(none).sort()).toEqual(Object.keys(hit).sort());
    expect(none).toEqual({ 'det.text': '', 'det.label': '', 'det.confidence': '', 'det.count': 0 });
  });
});

describe('Nach Klasse verzweigen und Treffer ausschneiden', () => {
  const model = (versionId: string) => ({ versionId, modelName: versionId });

  it('verzweigt nach Klasse, Unbekanntes geht nach "Sonst"', async () => {
    const d = doc([
      ['input.folder', 'Fotos', { path: '/in', accept: 'image' }],
      ['model', 'Klassen', model('cls')],
      ['switch', 'Weiche', { field: 'label', cases: [{ id: 'c1', value: 'Apfel' }, { id: 'c2', value: 'birne' }] }],
      ['output.result', 'Obst A'],
      ['output.result', 'Obst B'],
      ['output.result', 'Rest'],
    ], [[0, 1], [1, 2], [2, 3, 'c1'], [2, 4, 'c2'], [2, 5, 'other']]);
    const rt = memRuntime({ '/in/apfel_1.jpg': '', '/in/Birne_2.jpg': '', '/in/kiwi_3.jpg': '' });
    const s = await runApp(d, {}, rt);
    const got = Object.fromEntries(s.items.map(i => [i.name, i.results.map(r => r.label)]));
    expect(got).toEqual({ 'apfel_1.jpg': ['Obst A'], 'Birne_2.jpg': ['Obst B'], 'kiwi_3.jpg': ['Rest'] });
  });

  it('schneidet Treffer aus und laesst den Rest je Ausschnitt laufen', async () => {
    const d = doc([
      ['input.folder', 'Fotos', { path: '/in', accept: 'image' }],
      ['model', 'Finder', model('det')],
      ['crop', 'Ausschnitte', { which: 'all', padding: 0.1 }],
      ['model', 'Klassen', model('cls')],
      ['output.table', 'Tabelle', { path: '/out.csv' }],
      ['output.result', 'Anzahl'],
    ], [[0, 1], [1, 2], [2, 3], [3, 4], [1, 5]]);
    const rt = memRuntime({ '/in/street.jpg': '' });
    const s = await runApp(d, {}, rt);
    expect(rt.crops).toEqual([{ src: '/in/street.jpg', labels: ['car', 'person'], padding: 0.1 }]);
    // Der Klassifikator lief je Ausschnitt, das Ergebnis neben dem Ausschnitt nur einmal
    expect(rt.calls.filter(c => c.file?.startsWith('/cache/'))).toHaveLength(2);
    expect(s.items[0].results.map(r => r.label)).toEqual(['Anzahl']);
    const csv = rt.written['/out.csv'];
    expect(csv.split('\n')[1]).toContain('street.jpg #1');
    expect(csv.split('\n')[2]).toContain('street.jpg #2');
    expect(csv).toContain('/cache/person_2.jpg');
  });

  it('Sortieren hinter einem Ausschnitt nimmt dessen Klasse', async () => {
    const d = doc([
      ['input.folder', 'Fotos', { path: '/in', accept: 'image' }],
      ['model', 'Finder', model('det')],
      ['crop', 'Aus', { which: 'all' }],
      ['output.sort', 'Ordner', { folder: '/sorted' }],
    ], [[0, 1], [1, 2], [2, 3]]);
    const rt = memRuntime({ '/in/street.jpg': '' });
    await runApp(d, {}, rt);
    expect(rt.copied).toEqual(['/sorted/car/car_1.jpg', '/sorted/person/person_2.jpg']);
  });

  it('nur der beste oder groesste Treffer, Filter nach Klasse und Sicherheit', async () => {
    const run = async (cfg: Record<string, unknown>) => {
      const d = doc([
        ['input.file', 'Bild', { default: '/in/a.jpg' }],
        ['model', 'Finder', model('det')],
        ['crop', 'Aus', cfg],
        ['output.result', 'Teil'],
      ], [[0, 1], [1, 2], [2, 3]]);
      const rt = memRuntime();
      await runApp(d, {}, rt);
      return rt.crops[0]?.labels ?? [];
    };
    expect(await run({ which: 'best' })).toEqual(['car']);
    expect(await run({ which: 'largest' })).toEqual(['person']);
    expect(await run({ which: 'all', labels: 'Person' })).toEqual(['person']);
    expect(await run({ which: 'all', minConfidence: 0.8 })).toEqual(['car']);
    expect(await run({ which: 'all', labels: 'dog' })).toEqual([]);
  });

  it('Ordner beobachten: nur die neuen Dateien laufen', async () => {
    const d = doc([['input.folder', 'Fotos', { path: '/in' }], ['model', 'K', model('cls')], ['output.result', 'R']], [[0, 1], [1, 2]]);
    const rt = memRuntime({ '/in/a_1.jpg': '', '/in/b_2.jpg': '' });
    const s = await runApp(d, {}, rt, { files: ['/in/b_2.jpg'] });
    expect(s.items.map(i => i.name)).toEqual(['b_2.jpg']);
  });

  it('Pruefung: Verzweigung ohne Faelle, Ausschnitt ohne Modell oder Datei', () => {
    const codes = (d: AppDoc) => validateApp(d).map(i => i.code);
    expect(codes(doc([['input.text', 'T'], ['switch', 'W']], [[0, 1]]))).toContain('switchNoCases');
    const c = codes(doc([['input.text', 'T'], ['crop', 'A']], [[0, 1]]));
    expect(c).toContain('cropNoModel');
    expect(c).toContain('cropNoFile');
  });
});
