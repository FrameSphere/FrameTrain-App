// Applications: Workflows aus eigenen Modellen. Typen und reine Logik (ohne
// React), damit Editor, Ausfuehrung und Code-Export dieselben Regeln teilen.
//
// Ein Workflow ist ein gerichteter Graph. Jeder Baustein liefert einen Wert
// (ein flaches Objekt mit text, file, label, confidence …), den nachfolgende
// Bausteine lesen. Eine Bedingung hat zwei Ausgaenge (ja/nein); ein Baustein
// laeuft, sobald mindestens eine eingehende Kante aktiv ist.

export type NodeType =
  | 'input.text' | 'input.file' | 'input.folder' | 'input.table'
  | 'model'
  | 'condition' | 'switch' | 'crop' | 'template'
  | 'output.result' | 'output.table' | 'output.sort';

export type NodeGroup = 'input' | 'model' | 'logic' | 'output';
/** 'out', 'yes'/'no' (Bedingung) oder die id eines Falls bzw. 'other' (Nach Klasse verzweigen) */
export type Handle = string;

export interface AppNode {
  id: string;
  type: NodeType;
  /** Name im Code und in Vorlagen ({{key.label}}) */
  key: string;
  label: string;
  x: number;
  y: number;
  config: Record<string, any>;
}

export interface AppEdge {
  id: string;
  source: string;
  sourceHandle: Handle;
  target: string;
}

export interface AppDoc {
  id: string;
  name: string;
  description: string;
  version: 1;
  nodes: AppNode[];
  edges: AppEdge[];
  created_at: number;
  updated_at: number;
  last_run?: { at: number; items: number; errors: number } | null;
}

/** Wert eines Bausteins in einem Lauf */
export type Val = Record<string, unknown>;

export type FileAccept = 'image' | 'audio' | 'video' | 'text' | 'any';

export const ACCEPT_EXT: Record<FileAccept, string[]> = {
  image: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tif', 'tiff'],
  audio: ['wav', 'mp3', 'flac', 'ogg', 'm4a', 'aac'],
  video: ['mp4', 'mov', 'avi', 'mkv', 'webm', 'm4v'],
  text: ['txt', 'md', 'json', 'csv'],
  any: [],
};

export const NODE_GROUP: Record<NodeType, NodeGroup> = {
  'input.text': 'input',
  'input.file': 'input',
  'input.folder': 'input',
  'input.table': 'input',
  model: 'model',
  condition: 'logic',
  switch: 'logic',
  crop: 'logic',
  template: 'logic',
  'output.result': 'output',
  'output.table': 'output',
  'output.sort': 'output',
};

export const PALETTE: { group: NodeGroup; types: NodeType[] }[] = [
  { group: 'input', types: ['input.text', 'input.file', 'input.folder', 'input.table'] },
  { group: 'model', types: ['model'] },
  { group: 'logic', types: ['condition', 'switch', 'crop', 'template'] },
  { group: 'output', types: ['output.result', 'output.table', 'output.sort'] },
];

/** Eingaben, die den Workflow einmal je Datei bzw. Zeile laufen lassen */
export const isBatchInput = (t: NodeType) => t === 'input.folder' || t === 'input.table';
export const isInput = (t: NodeType) => NODE_GROUP[t] === 'input';
export const isOutput = (t: NodeType) => NODE_GROUP[t] === 'output';

export function defaultConfig(type: NodeType): Record<string, any> {
  switch (type) {
    case 'input.text': return { multiline: true, default: '' };
    case 'input.file': return { accept: 'any', default: '' };
    case 'input.folder': return { path: '', accept: 'image', recursive: false, limit: 0 };
    case 'input.table': return { path: '', column: '' };
    case 'model': return { modelId: '', versionId: '', modelName: '', versionName: '', question: '', maxTokens: 0, temperature: null };
    case 'condition': return { field: 'confidence', op: 'gte', value: '0.8' };
    case 'switch': return { field: 'label', cases: [] };
    case 'crop': return { which: 'all', minConfidence: 0, labels: '', padding: 0.05, folder: '' };
    case 'template': return { template: '{{input}}' };
    case 'output.result': return {};
    case 'output.table': return { path: '', format: 'csv', append: false };
    case 'output.sort': return { folder: '', by: '' };
  }
}

// ── Namen ────────────────────────────────────────────────────────────────

const UMLAUT: Record<string, string> = { ä: 'ae', ö: 'oe', ü: 'ue', ß: 'ss', Ä: 'ae', Ö: 'oe', Ü: 'ue' };
const PY_RESERVED = new Set(['input', 'inputs', 'ctx', 'v', 'app', 'run', 'and', 'or', 'not', 'if', 'else', 'for', 'in', 'is', 'def', 'class', 'return', 'import', 'from', 'as', 'with', 'try', 'except', 'lambda', 'none', 'true', 'false']);

/** Name eines Bausteins als Python-tauglicher Schluessel: "Früchte 2" → "fruechte_2" */
export function slugKey(label: string): string {
  let s = label.replace(/[äöüßÄÖÜ]/g, c => UMLAUT[c]).normalize('NFKD').replace(/[̀-ͯ]/g, '');
  s = s.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 32).replace(/_+$/, '');
  if (!s) s = 'schritt';
  if (/^[0-9]/.test(s)) s = `s_${s}`;
  if (PY_RESERVED.has(s)) s = `${s}_1`;
  return s;
}

export function uniqueKey(base: string, taken: Iterable<string>): string {
  const set = new Set(taken);
  if (!set.has(base)) return base;
  for (let i = 2; ; i++) {
    const k = `${base}_${i}`;
    if (!set.has(k)) return k;
  }
}

export function newId(prefix = 'n'): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 9)}${Date.now().toString(36).slice(-3)}`;
}

/** Benennt einen Baustein um und zieht Vorlagen/Verweise auf den neuen Schluessel nach. */
export function renameNode(doc: AppDoc, id: string, label: string): AppDoc {
  const node = doc.nodes.find(n => n.id === id);
  if (!node) return doc;
  const oldKey = node.key;
  const newKey = uniqueKey(slugKey(label), doc.nodes.filter(n => n.id !== id).map(n => n.key));
  const swap = (s: string) => s.replace(new RegExp(`\\{\\{\\s*${oldKey}(?=[.\\s}])`, 'g'), `{{${newKey}`);
  return {
    ...doc,
    nodes: doc.nodes.map(n => {
      if (n.id === id) return { ...n, label, key: newKey };
      if (oldKey === newKey) return n;
      const config = { ...n.config };
      if (typeof config.template === 'string') config.template = swap(config.template);
      if (typeof config.question === 'string') config.question = swap(config.question);
      if (config.by === oldKey) config.by = newKey;
      return { ...n, config };
    }),
  };
}

// ── Graph ────────────────────────────────────────────────────────────────

export function incoming(doc: Pick<AppDoc, 'edges'>, id: string): AppEdge[] {
  return doc.edges.filter(e => e.target === id);
}

/** Reihenfolge, in der die Bausteine laufen (Kahn). null bei einem Kreis. */
export function topoOrder(doc: Pick<AppDoc, 'nodes' | 'edges'>): AppNode[] | null {
  const ids = new Set(doc.nodes.map(n => n.id));
  const indeg = new Map<string, number>(doc.nodes.map(n => [n.id, 0]));
  for (const e of doc.edges) if (ids.has(e.source) && ids.has(e.target)) indeg.set(e.target, (indeg.get(e.target) ?? 0) + 1);
  // Stabil: gleich weit vorne laufen Bausteine von oben nach unten, links nach rechts.
  const byPos = (a: AppNode, b: AppNode) => a.y - b.y || a.x - b.x || a.id.localeCompare(b.id);
  const ready = doc.nodes.filter(n => indeg.get(n.id) === 0).sort(byPos);
  const out: AppNode[] = [];
  while (ready.length) {
    const n = ready.shift()!;
    out.push(n);
    const next: AppNode[] = [];
    for (const e of doc.edges) {
      if (e.source !== n.id || !ids.has(e.target)) continue;
      const d = (indeg.get(e.target) ?? 0) - 1;
      indeg.set(e.target, d);
      if (d === 0) next.push(doc.nodes.find(x => x.id === e.target)!);
    }
    ready.push(...next);
    ready.sort(byPos);
  }
  return out.length === doc.nodes.length ? out : null;
}

/** Vorgaenger in Breitensuche (naechste zuerst) */
export function ancestors(doc: Pick<AppDoc, 'nodes' | 'edges'>, id: string): AppNode[] {
  const seen = new Set<string>([id]);
  const queue = [id];
  const out: AppNode[] = [];
  while (queue.length) {
    const cur = queue.shift()!;
    for (const e of doc.edges) {
      if (e.target !== cur || seen.has(e.source)) continue;
      seen.add(e.source);
      const n = doc.nodes.find(x => x.id === e.source);
      if (n) { out.push(n); queue.push(n.id); }
    }
  }
  return out;
}

/** Welcher Baustein liefert die Datei, die "Nach Klasse sortieren" kopiert? */
export function fileSourceKey(doc: Pick<AppDoc, 'nodes' | 'edges'>, id: string): string | null {
  const a = ancestors(doc, id).find(n => n.type === 'input.file' || n.type === 'input.folder' || n.type === 'crop');
  return a?.key ?? null;
}

/** Alle Bausteine hinter `id` (ohne ihn selbst) */
export function descendants(doc: Pick<AppDoc, 'nodes' | 'edges'>, id: string): Set<string> {
  const out = new Set<string>();
  const queue = [id];
  while (queue.length) {
    const cur = queue.shift()!;
    for (const e of doc.edges) if (e.source === cur && !out.has(e.target)) { out.add(e.target); queue.push(e.target); }
  }
  return out;
}

/** Nach welchem Ergebnis sortiert wird: eingestellt oder das naechste Modell (oder der naechste Ausschnitt) davor */
export function sortByKey(doc: Pick<AppDoc, 'nodes' | 'edges'>, node: AppNode): string | null {
  const by = String(node.config.by ?? '').trim();
  if (by && doc.nodes.some(n => n.key === by)) return by;
  // Hinter einem Ausschnitt zaehlt dessen Klasse, nicht die des ganzen Bildes
  return ancestors(doc, node.id).find(n => n.type === 'model' || n.type === 'crop')?.key ?? null;
}

// ── Pruefung ─────────────────────────────────────────────────────────────

export interface Issue {
  nodeId: string | null;
  level: 'error' | 'warn';
  /** i18n-Schluessel unter applications.issue.* */
  code: string;
}

export function validateApp(doc: Pick<AppDoc, 'nodes' | 'edges'>): Issue[] {
  const issues: Issue[] = [];
  const add = (nodeId: string | null, level: Issue['level'], code: string) => issues.push({ nodeId, level, code });
  if (doc.nodes.length === 0) { add(null, 'error', 'empty'); return issues; }
  const inputs = doc.nodes.filter(n => isInput(n.type));
  if (inputs.length === 0) add(null, 'error', 'noInput');
  if (inputs.filter(n => isBatchInput(n.type)).length > 1) add(null, 'error', 'twoBatches');
  if (!doc.nodes.some(n => isOutput(n.type))) add(null, 'warn', 'noOutput');
  if (!topoOrder(doc)) add(null, 'error', 'cycle');

  for (const n of doc.nodes) {
    const c = n.config;
    if (!isInput(n.type) && incoming(doc, n.id).length === 0) add(n.id, 'warn', 'unconnected');
    switch (n.type) {
      case 'input.folder': if (!String(c.path ?? '').trim()) add(n.id, 'error', 'folderPath'); break;
      case 'input.table':
        if (!String(c.path ?? '').trim()) add(n.id, 'error', 'tablePath');
        else if (!String(c.column ?? '').trim()) add(n.id, 'error', 'tableColumn');
        break;
      case 'model': if (!c.versionId) add(n.id, 'error', 'noModel'); break;
      case 'switch':
        if (!switchCases(n).length) add(n.id, 'error', 'switchNoCases');
        else if (switchCases(n).some(k => !k.value.trim())) add(n.id, 'warn', 'switchEmptyCase');
        break;
      case 'crop':
        if (!ancestors(doc, n.id).some(a => a.type === 'model')) add(n.id, 'error', 'cropNoModel');
        if (!fileSourceKey(doc, n.id)) add(n.id, 'error', 'cropNoFile');
        break;
      case 'template': if (!String(c.template ?? '').trim()) add(n.id, 'error', 'emptyTemplate'); break;
      case 'output.table': if (!String(c.path ?? '').trim()) add(n.id, 'error', 'outputPath'); break;
      case 'output.sort':
        if (!String(c.folder ?? '').trim()) add(n.id, 'error', 'sortFolder');
        if (!fileSourceKey(doc, n.id)) add(n.id, 'error', 'sortNoFile');
        if (!sortByKey(doc, n)) add(n.id, 'error', 'sortNoModel');
        break;
    }
  }
  return issues;
}

// ── Werte ────────────────────────────────────────────────────────────────

/** Zahl so formatieren, wie es der exportierte Python-Code auch tut */
export function fmtValue(v: unknown): string {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return String(v);
    if (Number.isInteger(v)) return String(v);
    return String(Math.round(v * 10000) / 10000);
  }
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (typeof v === 'string') return v;
  return JSON.stringify(v);
}

/** Haupttext eines Werts: Text, sonst Label, sonst Dateiname */
export function mainText(v: Val | undefined): string {
  if (!v) return '';
  for (const k of ['text', 'label', 'name']) {
    const x = v[k];
    if (x !== undefined && x !== null && x !== '') return fmtValue(x);
  }
  return '';
}

/**
 * Vorlage fuellen: {{key.feld}}, {{key}} (Haupttext) und {{input}} fuer den
 * direkten Vorgaenger. Unbekanntes wird leer.
 */
export function renderTemplate(tpl: string, values: Record<string, Val>, input?: Val): string {
  return tpl.replace(/\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\.([a-zA-Z_][a-zA-Z0-9_]*))?\s*\}\}/g, (_m, key: string, field?: string) => {
    const v = key === 'input' ? input : values[key];
    if (!v) return '';
    return field ? fmtValue(v[field]) : mainText(v);
  });
}

export type CondOp = 'eq' | 'neq' | 'contains' | 'gt' | 'gte' | 'lt' | 'lte' | 'empty' | 'notempty';
export const COND_OPS: CondOp[] = ['eq', 'neq', 'contains', 'gt', 'gte', 'lt', 'lte', 'empty', 'notempty'];
export const COND_FIELDS = ['label', 'confidence', 'text', 'count', 'name'] as const;

function toNum(x: unknown): number | null {
  if (typeof x === 'number') return Number.isFinite(x) ? x : null;
  if (typeof x !== 'string') return null;
  const s = x.trim().replace(',', '.');
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

export function compare(actual: unknown, op: CondOp, expected: string): boolean {
  const a = fmtValue(actual).trim();
  const e = String(expected ?? '').trim();
  switch (op) {
    case 'empty': return a === '';
    case 'notempty': return a !== '';
    case 'eq': return a.toLowerCase() === e.toLowerCase();
    case 'neq': return a.toLowerCase() !== e.toLowerCase();
    case 'contains': return a.toLowerCase().includes(e.toLowerCase());
    default: {
      const x = toNum(actual), y = toNum(e);
      if (x === null || y === null) return false;
      if (op === 'gt') return x > y;
      if (op === 'gte') return x >= y;
      if (op === 'lt') return x < y;
      return x <= y;
    }
  }
}

/** Ergebnis eines Modells (Hosting/API) in einen Wert uebersetzen */
export function modelValue(r: {
  predicted?: unknown; confidence?: number | null; top_predictions?: { label?: string; class?: string; score?: number; confidence?: number }[] | null;
  boxes?: Record<string, unknown>[] | null; inference_ms?: number; extra?: Record<string, unknown> | null;
}): Val {
  const predicted = r.predicted === undefined || r.predicted === null ? '' : String(r.predicted);
  const top = (r.top_predictions ?? []).map(p => ({ label: String(p.label ?? p.class ?? ''), score: Number(p.score ?? p.confidence ?? 0) }));
  const v: Val = { label: predicted, text: predicted };
  if (typeof r.confidence === 'number') v.confidence = r.confidence;
  else if (top.length) v.confidence = top[0].score;
  if (top.length) v.top = top;
  if (Array.isArray(r.boxes)) {
    // Erkennung: Label = beste Klasse, Text = Kurzfassung; ohne Treffer beides leer
    // (der Server meldet dann eine interne Kennung statt eines Labels)
    v.boxes = r.boxes;
    v.count = r.boxes.length;
    v.label = r.boxes.length && top.length ? top[0].label : '';
    // Leere Felder statt fehlender: so bleibt jede CSV-Zeile gleich aufgebaut (wichtig beim Anhaengen)
    if (!r.boxes.length) { v.text = ''; v.confidence = ''; }
  }
  const extra = r.extra ?? {};
  const outFile = (extra.audio_path ?? extra.image_path ?? null) as string | null;
  if (outFile) v.file = outFile;
  if (typeof r.inference_ms === 'number') v.ms = r.inference_ms;
  return v;
}

/** Eine Zeile fuer CSV/JSON: alle Werte des Laufs als key.feld */
export const ROW_FIELDS = ['name', 'file', 'text', 'label', 'confidence', 'count'] as const;
export function flattenRow(order: string[], values: Record<string, Val>): Record<string, string | number> {
  const row: Record<string, string | number> = {};
  for (const key of order) {
    const v = values[key];
    if (!v) continue;
    // Zeile aus einer CSV-Eingabe: die Original-Spalten unveraendert uebernehmen
    if (v.row && typeof v.row === 'object') {
      for (const [c, x] of Object.entries(v.row as Record<string, unknown>)) row[c] = fmtValue(x);
      continue;
    }
    for (const f of ROW_FIELDS) {
      const x = v[f];
      if (x === undefined || x === null) continue;
      row[`${key}.${f}`] = typeof x === 'number' ? x : fmtValue(x);
    }
  }
  return row;
}

export function csvCell(x: unknown): string {
  const s = fmtValue(x);
  return /[",\n\r;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(rows: Record<string, unknown>[], withHeader = true, columns?: string[]): string {
  const cols = columns ?? Array.from(rows.reduce((set, r) => { Object.keys(r).forEach(k => set.add(k)); return set; }, new Set<string>()));
  const lines = rows.map(r => cols.map(c => csvCell(r[c])).join(','));
  return (withHeader ? [cols.map(csvCell).join(','), ...lines] : lines).join('\n') + '\n';
}

/** Ordnername aus einem Label: ohne Pfadzeichen, nie leer */
export function safeFolderName(label: string): string {
  const s = label.replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').trim().replace(/^\.+/, '').trim().slice(0, 80).trim();
  return s || 'unlabeled';
}

// ── Neues Dokument ───────────────────────────────────────────────────────

export function newNode(type: NodeType, label: string, taken: string[], x = 0, y = 0, config?: Record<string, any>): AppNode {
  return { id: newId('n'), type, key: uniqueKey(slugKey(label), taken), label, x, y, config: { ...defaultConfig(type), ...(config ?? {}) } };
}

export function emptyDoc(name: string): AppDoc {
  const now = Date.now();
  return { id: newId('app'), name, description: '', version: 1, nodes: [], edges: [], created_at: now, updated_at: now, last_run: null };
}

/** Kurzform fuer die Karte: "Ordner → Modell → Bedingung → …" */
export function chainSummary(doc: Pick<AppDoc, 'nodes' | 'edges'>, max = 5): string[] {
  const order = topoOrder(doc) ?? doc.nodes;
  return order.slice(0, max).map(n => n.label);
}

// ── Nach Klasse verzweigen ───────────────────────────────────────────────

export interface SwitchCase { id: string; value: string }

export function switchCases(node: Pick<AppNode, 'config'>): SwitchCase[] {
  const raw = Array.isArray(node.config.cases) ? node.config.cases : [];
  return raw.filter((c: unknown): c is SwitchCase => !!c && typeof (c as SwitchCase).id === 'string')
    .map((c: SwitchCase) => ({ id: c.id, value: String(c.value ?? '') }));
}

/** Ausgaenge eines Verzweigungs-Bausteins: je Fall einer, dazu "Sonst" */
export function switchHandles(node: Pick<AppNode, 'config'>): string[] {
  return [...switchCases(node).map(c => c.id), 'other'];
}

/** Welcher Ausgang passt zum Wert? Erster Fall mit gleichem Text (ohne Gross/Klein), sonst 'other'. */
export function switchCase(node: Pick<AppNode, 'config'>, input: Val | undefined): string {
  const actual = fmtValue(input?.[String(node.config.field ?? 'label')]).trim().toLowerCase();
  const hit = switchCases(node).find(c => c.value.trim() && c.value.trim().toLowerCase() === actual);
  return hit?.id ?? 'other';
}

// ── Treffer ausschneiden ─────────────────────────────────────────────────

/** Rechteck zum Ausschneiden: Pixel (YOLO: x1..y2) oder 0..1 (Synapse: Mitte + Groesse) */
export interface CropRect { x1: number; y1: number; x2: number; y2: number; normalized: boolean; label: string; confidence: number | null }

export function boxRect(b: Record<string, unknown>): CropRect | null {
  const num = (x: unknown) => (typeof x === 'number' && Number.isFinite(x) ? x : null);
  const label = String(b.label ?? b.class ?? b.name ?? '');
  const confidence = num(b.confidence) ?? num(b.score);
  if ([b.x1, b.y1, b.x2, b.y2].every(x => num(x) !== null)) {
    return { x1: b.x1 as number, y1: b.y1 as number, x2: b.x2 as number, y2: b.y2 as number, normalized: false, label, confidence };
  }
  if (Array.isArray(b.box) && b.box.length === 4 && b.box.every(x => num(x) !== null)) {
    const [cx, cy, w, h] = b.box as number[];
    return { x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, normalized: true, label, confidence };
  }
  if ([b.xmin, b.ymin, b.xmax, b.ymax].every(x => num(x) !== null)) {
    return { x1: b.xmin as number, y1: b.ymin as number, x2: b.xmax as number, y2: b.ymax as number, normalized: false, label, confidence };
  }
  return null;
}

/** Welche Treffer ausgeschnitten werden (Filter nach Klasse und Sicherheit, dann alle/bester/groesster) */
export function cropRects(value: Val | undefined, config: Record<string, any>): CropRect[] {
  const boxes = Array.isArray(value?.boxes) ? (value!.boxes as Record<string, unknown>[]) : [];
  const min = Number(config.minConfidence) || 0;
  const wanted = String(config.labels ?? '').split(',').map(x => x.trim().toLowerCase()).filter(Boolean);
  const rects = boxes.map(b => boxRect(b ?? {})).filter((r): r is CropRect => !!r)
    .filter(r => (r.confidence ?? 1) >= min)
    .filter(r => !wanted.length || wanted.includes(r.label.toLowerCase()));
  if (!rects.length) return [];
  const area = (r: CropRect) => Math.abs((r.x2 - r.x1) * (r.y2 - r.y1));
  if (config.which === 'best') return [rects.reduce((a, b) => ((b.confidence ?? 0) > (a.confidence ?? 0) ? b : a))];
  if (config.which === 'largest') return [rects.reduce((a, b) => (area(b) > area(a) ? b : a))];
  return rects;
}
