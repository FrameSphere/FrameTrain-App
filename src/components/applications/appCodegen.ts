// Code-Export: Aus einem Workflow wird ein lesbares Python-Projekt.
//
//   app.py           der Workflow als Code (ein Durchgang = run())
//   ft_app.py        Laufzeit (nur Standardbibliothek): API/Modelle, CLI, Web
//   models.json      schreibt die App beim Export (Modell-Ordner, Servertyp)
//   config.json      Modus "api" (FrameTrain-Hosting) oder "local" (eigenstaendig)
//   README.md, requirements.txt, workflow.json

import ftAppPy from './runtime/ft_app.py?raw';
import {
  descendants, fileSourceKey, incoming, isBatchInput, isInput, sortByKey, topoOrder,
  type AppDoc, type AppNode,
} from './appModel';

export type ExportMode = 'api' | 'local';

export interface ExportFile { path: string; content: string }

/** Python-String-Literal (JSON ist fuer einfache Strings gueltiges Python) */
export function py(s: unknown): string {
  return JSON.stringify(String(s ?? ''));
}

/** Python-Literal fuer JSON-Werte (true/false/null umgeschrieben) */
export function pyValue(v: unknown, indent = 0): string {
  const pad = ' '.repeat(indent);
  if (v === null || v === undefined) return 'None';
  if (typeof v === 'boolean') return v ? 'True' : 'False';
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : 'None';
  if (typeof v === 'string') return py(v);
  if (Array.isArray(v)) {
    if (!v.length) return '[]';
    return `[\n${v.map(x => `${pad}    ${pyValue(x, indent + 4)}`).join(',\n')},\n${pad}]`;
  }
  const entries = Object.entries(v as Record<string, unknown>);
  if (!entries.length) return '{}';
  return `{\n${entries.map(([k, x]) => `${pad}    ${py(k)}: ${pyValue(x, indent + 4)}`).join(',\n')},\n${pad}}`;
}

/** Kommentarzeile ohne Zeilenumbrueche */
function comment(s: string): string {
  return s.replace(/[\r\n]+/g, ' ').slice(0, 110);
}

function sourceRef(doc: AppDoc, node: AppNode): string[] {
  return incoming(doc, node.id).map(e => {
    const src = doc.nodes.find(n => n.id === e.source)!;
    return e.sourceHandle === 'out' ? src.key : `${src.key}:${e.sourceHandle}`;
  });
}

const OP_TEXT: Record<string, string> = {
  eq: '==', neq: '!=', contains: 'enthaelt', gt: '>', gte: '>=', lt: '<', lte: '<=', empty: 'ist leer', notempty: 'ist nicht leer',
};

function stepCode(doc: AppDoc, n: AppNode): string[] {
  const c = n.config;
  const k = py(n.key);
  const L: string[] = [];
  const say = (s: string) => L.push(`    # ${comment(s)}`);

  if (isInput(n.type)) {
    say(`${n.label} (${n.type === 'input.folder' ? 'Ordner: jede Datei ein Durchgang' : n.type === 'input.table' ? 'CSV: jede Zeile ein Durchgang' : n.type === 'input.file' ? 'Datei' : 'Text'})`);
    L.push(`    v[${k}] = inputs.get(${k}, {})`);
    L.push(`    on.add(${k})`);
    return L;
  }

  const sources = sourceRef(doc, n);
  if (!sources.length) {
    say(`${n.label}: nicht verbunden, laeuft nie`);
    return L;
  }
  const cond = sources.map(s => `${py(s)} in on`).join(' or ');
  const inp = sources.length === 1 ? `v[${py(sources[0].split(':')[0])}]` : `pick(v, on, ${pyValue(sources)})`;

  switch (n.type) {
    case 'model': {
      say(`Modell "${n.label}"${c.versionName ? ` (${c.versionName})` : ''}`);
      const args = [inp];
      const q = String(c.question ?? '').trim();
      if (q) args.push(`question=render(${py(q)}, v, ${inp})`);
      const params: Record<string, unknown> = {};
      if (Number(c.maxTokens) > 0) params.max_new_tokens = Number(c.maxTokens);
      if (typeof c.temperature === 'number') params.temperature = c.temperature;
      if (Object.keys(params).length) args.push(`params=${pyValue(params)}`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            v[${k}] = ctx.model(${k}).infer(${args.join(', ')})`);
      L.push(`            on.add(${k})`);
      break;
    }
    case 'condition': {
      const field = String(c.field ?? 'label');
      const op = String(c.op ?? 'eq');
      say(`Bedingung "${n.label}": ${field} ${OP_TEXT[op] ?? op}${op === 'empty' || op === 'notempty' ? '' : ` ${c.value ?? ''}`}`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            ok = compare(${inp}.get(${py(field)}), ${py(op)}, ${py(c.value ?? '')})`);
      L.push(`            v[${k}] = dict(${inp}, passed=ok)`);
      L.push(`            on.add(${py(`${n.key}:yes`)} if ok else ${py(`${n.key}:no`)})`);
      break;
    }
    case 'switch': {
      const field = String(c.field ?? 'label');
      const cases = (Array.isArray(c.cases) ? c.cases : []).map((x: { id: string; value?: string }) => ({ id: x.id, value: String(x.value ?? '') }));
      say(`Nach Klasse verzweigen "${n.label}": ${field} = ${cases.map(x => x.value || '?').join(' | ') || '-'}, sonst anders`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            branch = switch_case(${pyValue({ field, cases }, 12)}, ${inp})`);
      L.push(`            v[${k}] = dict(${inp}, branch="" if branch == "other" else fmt(${inp}.get(${py(field)})))`);
      L.push(`            on.add(${py(`${n.key}:`)} + branch)`);
      break;
    }
    case 'crop': {
      const fileKey = fileSourceKey(doc, n.id);
      const cfg = { which: c.which ?? 'all', minConfidence: Number(c.minConfidence) || 0, labels: String(c.labels ?? ''), padding: Number(c.padding) || 0, folder: String(c.folder ?? '') };
      const below = [...descendants(doc, n.id)].map(id => doc.nodes.find(x => x.id === id)!.key);
      say(`Treffer ausschneiden "${n.label}": jeder Ausschnitt laeuft einzeln durch ${cropFn(n)}()`);
      L.push(`    if ${cond}:`);
      L.push(`        parts = []`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            parts = ctx.crop(${k}, v.get(${py(fileKey ?? '')}, {}).get("file"), ${inp}, ${pyValue(cfg, 12)})`);
      L.push(`            v[${k}] = {"count": len(parts), "text": str(len(parts))}`);
      L.push(`        for part in parts:`);
      L.push(`            with ctx.part_of(part["index"]):`);
      L.push(`                sub = ${cropFn(n)}({**v, ${k}: part}, on | {${k}}, ctx)`);
      L.push(`            v.update({x: sub[x] for x in ${JSON.stringify(below).replace(/,/g, ', ')} if x in sub})`);
      break;
    }
    case 'template':
      say(`Textvorlage "${n.label}"`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            v[${k}] = {"text": render(${py(c.template ?? '')}, v, ${inp})}`);
      L.push(`            on.add(${k})`);
      break;
    case 'output.result':
      say(`Ergebnis "${n.label}"`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            v[${k}] = ctx.result(${k}, ${py(n.label)}, main_text(${inp}))`);
      L.push(`            on.add(${k})`);
      break;
    case 'output.table':
      say(`Tabelle "${n.label}": ${c.path ?? ''}`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            v[${k}] = ctx.table(${k}, v)`);
      L.push(`            on.add(${k})`);
      break;
    case 'output.sort': {
      const fileKey = fileSourceKey(doc, n.id);
      const byKey = sortByKey(doc, n);
      say(`Nach Klasse sortieren "${n.label}": ${c.folder ?? ''}/<${byKey ?? '?'}.label>/`);
      L.push(`    if ${cond}:`);
      L.push(`        with ctx.step(${k}):`);
      L.push(`            v[${k}] = ctx.sort(${k}, v.get(${py(fileKey ?? '')}, {}).get("file"), v.get(${py(byKey ?? '')}, {}).get("label"))`);
      L.push(`            on.add(${k})`);
      break;
    }
  }
  return L;
}

function cropFn(n: AppNode): string {
  return `each_${n.key.replace(/[^A-Za-z0-9_]/g, '_')}`;
}

/** Schritte einer Ebene: oben alle, in each_<crop> nur die unter dem Ausschnitt.
 *  Was unter einem Ausschnitt haengt, laeuft auf dieser Ebene nicht (wie in der App). */
function levelSteps(doc: AppDoc, order: AppNode[], scope: Set<string> | null, fns: string[]): string[] {
  const skip = new Set<string>();
  const out: string[] = [];
  for (const n of order) {
    if (scope && !scope.has(n.id)) continue;
    if (skip.has(n.id)) continue;
    const code = stepCode(doc, n);
    if (code.length) out.push(code.join('\n'));
    if (n.type === 'crop' && incoming(doc, n.id).length) {
      const below = descendants(doc, n.id);
      for (const id of below) skip.add(id);
      const inner = levelSteps(doc, order, below, fns);
      fns.push(`def ${cropFn(n)}(v, on, ctx):
    """Ein Ausschnitt aus "${comment(n.label).replace(/"/g, "'")}": v[${py(n.key)}] ist das ausgeschnittene Bild."""
${inner.join('\n\n') || '    pass'}

    return v`);
    }
  }
  return out;
}

/** Beschreibung von Eingaben und Ausgaben fuer ft_app.py */
export function workflowMeta(doc: AppDoc): Record<string, unknown> {
  const order = topoOrder(doc) ?? doc.nodes;
  const inputs = order.filter(n => isInput(n.type)).map(n => {
    const base: Record<string, unknown> = { key: n.key, type: n.type, label: n.label };
    if (n.type === 'input.text') base.default = n.config.default ?? '';
    if (n.type === 'input.file') { base.accept = n.config.accept ?? 'any'; base.default = n.config.default ?? ''; }
    if (n.type === 'input.folder') Object.assign(base, { path: n.config.path ?? '', accept: n.config.accept ?? 'any', recursive: !!n.config.recursive, limit: Number(n.config.limit) || 0, watch: !!n.config.watch, interval: Math.max(5, Number(n.config.interval) || 15) });
    if (n.type === 'input.table') Object.assign(base, { path: n.config.path ?? '', column: n.config.column ?? '' });
    return base;
  });
  // Eine Stapel-Eingabe zuerst: sie ist das naheliegende Argument auf der Kommandozeile.
  inputs.sort((a, b) => Number(isBatchInput(b.type as AppNode['type'])) - Number(isBatchInput(a.type as AppNode['type'])));
  const outputs = order.filter(n => n.type === 'output.table' || n.type === 'output.sort').map(n => (
    n.type === 'output.table'
      ? { key: n.key, type: n.type, path: n.config.path ?? '', format: n.config.format ?? 'csv', append: !!n.config.append }
      : { key: n.key, type: n.type, folder: n.config.folder ?? '' }
  ));
  return { name: doc.name, order: order.map(n => n.key), inputs, outputs };
}

export function generateAppPy(doc: AppDoc): string {
  const order = topoOrder(doc) ?? doc.nodes;
  const fns: string[] = [];
  const steps = levelSteps(doc, order, null, fns);
  const hasFolder = order.some(n => n.type === 'input.folder');
  const desc = doc.description.trim() ? `\n${doc.description.trim().replace(/"""/g, "'''")}\n` : '';
  const first = (workflowMeta(doc).inputs as { key: string; type: string }[])[0];
  const example = !first ? '' : first.type === 'input.folder' ? 'python app.py /pfad/zum/ordner'
    : first.type === 'input.table' ? 'python app.py daten.csv'
      : first.type === 'input.file' ? 'python app.py datei.jpg' : 'python app.py "Dein Text"';
  return `#!/usr/bin/env python3
"""${doc.name.replace(/"""/g, "'''")} - erstellt mit FrameTrain Applications.
${desc}
  ${example || 'python app.py'}
  python app.py --help          alle Eingaben
  python app.py --serve         Web-Oberflaeche + JSON-API auf http://127.0.0.1:8765${hasFolder ? '\n  python app.py --watch         Ordner beobachten: jede neue Datei laeuft durch' : ''}
"""

from ft_app import App, compare, fmt, main_text, pick, render, switch_case

WORKFLOW = ${pyValue(workflowMeta(doc))}


def run(inputs, ctx):
    """Ein Durchgang: inputs sind die Eingabe-Werte, Rueckgabe sind alle Zwischenwerte.

    Jeder Schritt laeuft nur, wenn ein Vorgaenger aktiv ist ("on"). Ein Fehler
    (ctx.step) stoppt nur diesen Zweig, nicht den ganzen Durchgang.
    """
    v = {}
    on = set()

${steps.join('\n\n')}

    return v
${fns.map(f => `\n\n${f}\n`).join('')}

if __name__ == "__main__":
    raise SystemExit(App(__file__, WORKFLOW).main(run))
`;
}

const MODALITY_REQS: string[] = ['torch', 'transformers', 'numpy', 'pillow', 'safetensors', 'accelerate', 'soundfile', 'librosa', 'sentencepiece'];

export function generateReadme(doc: AppDoc, mode: ExportMode, apiUrl: string): string {
  const meta = workflowMeta(doc) as { inputs: { key: string; type: string; label: string }[] };
  const models = doc.nodes.filter(n => n.type === 'model');
  const args = meta.inputs.map(i => `- \`--${i.key}\` ${i.label} (${i.type === 'input.text' ? 'Text' : i.type === 'input.file' ? 'Datei' : i.type === 'input.folder' ? 'Ordner, ersetzt den eingestellten' : 'CSV-Datei, ersetzt die eingestellte'})`);
  const modeText = mode === 'api'
    ? `## Modelle ueber FrameTrain

Diese App fragt die Modelle bei FrameTrain auf diesem Rechner an (lokale API, ${apiUrl}).
Dafuer muss FrameTrain laufen und unter **Hosting** die API eingeschaltet sein. Die
Modelle stehen dort in der Liste und werden bei der ersten Anfrage geladen.

Der Zugriffsschluessel liegt in \`.frametrain_token\` (oder Umgebungsvariable
\`FRAMETRAIN_API_TOKEN\`). Gib diese Datei nicht weiter.

${doc.nodes.some(n => n.type === 'crop') ? 'Ausser Python 3.8+ wird nur Pillow gebraucht (`pip install pillow`), um Treffer auszuschneiden.' : 'Ausser Python 3.8+ wird nichts gebraucht.'}`
    : `## Eigenstaendig

Die Modelle liegen in \`models/\`, die Modell-Server in \`runtime/\`. FrameTrain wird
nicht gebraucht, nur Python 3.9+ mit den Paketen aus \`requirements.txt\`:

\`\`\`bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
\`\`\`

Ein anderes Python waehlt \`config.json\` ("python") oder \`FRAMETRAIN_PYTHON\`.`;
  return `# ${doc.name}

${doc.description.trim() || 'Workflow aus FrameTrain Applications.'}

Schritte: ${(topoOrder(doc) ?? doc.nodes).map(n => n.label).join(' → ')}
Modelle: ${models.map(m => `${m.label}${m.config.modelName ? ` (${m.config.modelName})` : ''}`).join(', ') || '-'}

## Starten

\`\`\`bash
python app.py --help
${meta.inputs[0] ? `python app.py --${meta.inputs[0].key} ...` : 'python app.py'}
python app.py --json ...          # Ergebnis als JSON
python app.py --serve             # Web-Oberflaeche auf http://127.0.0.1:8765${meta.inputs.some(i => i.type === 'input.folder') ? '\npython app.py --watch             # Ordner beobachten, jede neue Datei laeuft durch (Strg+C beendet)' : ''}
\`\`\`

Eingaben:
${args.join('\n') || '- keine'}

Mit \`--serve\` nimmt die App auch Anfragen von anderen Programmen an:

\`\`\`bash
curl -s http://127.0.0.1:8765/run -H 'Content-Type: application/json' \\
  -d '{"inputs": {${meta.inputs[0] ? `"${meta.inputs[0].key}": {"text": "..."}` : ''}}}'
\`\`\`

Dateien gehen als \`{"file": "/pfad"}\` oder \`{"filename": "x.jpg", "file_base64": "..."}\`.

${modeText}

## Aufbau

- \`app.py\` der Workflow als Code: \`run()\` ist ein Durchgang. Hier laesst sich alles anpassen.
- \`ft_app.py\` Laufzeit: Modelle, Stapel, Ausgaben, Kommandozeile, Web-Server.
- \`models.json\`, \`config.json\` welche Modelle, auf welchem Weg.
- \`workflow.json\` der Workflow zum erneuten Import in FrameTrain.
`;
}

export function generateRequirements(doc: AppDoc, mode: ExportMode, servers: string[] = []): string {
  const crop = doc.nodes.some(n => n.type === 'crop');
  if (mode === 'api') return crop
    ? '# Die Modelle laufen in FrameTrain. Pillow schneidet die Treffer aus.\npillow\n'
    : '# Keine Pakete noetig: die Modelle laufen in FrameTrain.\n';
  const reqs = new Set(MODALITY_REQS);
  if (servers.includes('yolo')) reqs.add('ultralytics');
  if (doc.nodes.some(n => n.type === 'model' && /embed|sentence/i.test(String(n.config.modelName)))) reqs.add('sentence-transformers');
  return `# Fuer die eigenstaendige Ausfuehrung (Modelle in models/)\n${[...reqs].join('\n')}\n`;
}

export function generateConfig(mode: ExportMode, apiUrl: string): string {
  return JSON.stringify(mode === 'api' ? { mode, api_url: apiUrl } : { mode, python: null }, null, 2) + '\n';
}

/** Alle Text-Dateien des Exports (models.json und Modell-Ordner kommen von Rust). */
export function exportFiles(doc: AppDoc, mode: ExportMode, apiUrl: string): ExportFile[] {
  return [
    { path: 'app.py', content: generateAppPy(doc) },
    { path: 'ft_app.py', content: ftAppPy },
    { path: 'config.json', content: generateConfig(mode, apiUrl) },
    { path: 'README.md', content: generateReadme(doc, mode, apiUrl) },
    { path: 'requirements.txt', content: generateRequirements(doc, mode) },
    { path: 'workflow.json', content: JSON.stringify(doc, null, 2) + '\n' },
    { path: '.gitignore', content: '.frametrain_token\n__pycache__/\n.venv/\n' },
  ];
}

export { ftAppPy };
