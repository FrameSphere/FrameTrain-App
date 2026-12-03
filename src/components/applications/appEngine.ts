// Fuehrt einen Workflow in der App aus. Alles, was nach aussen greift
// (Modelle, Dateien), kommt ueber AppRuntime herein — so laufen die Tests ohne
// Tauri, und der exportierte Python-Code (ft_app.py) folgt denselben Regeln.

import { joinQuotedLines, splitDelimitedLine } from '../csvRows';
import {
  ACCEPT_EXT, compare, cropRects, descendants, fileSourceKey, switchCase, type CropRect, flattenRow, incoming, isBatchInput, isInput, mainText, modelValue,
  renderTemplate, sortByKey, toCsv, topoOrder, validateApp,
  type AppDoc, type AppNode, type CondOp, type FileAccept, type Handle, type Val,
} from './appModel';

export interface InferRequest {
  text?: string;
  file?: string;
  question?: string;
  params?: Record<string, unknown>;
}

export interface InferResultLike {
  predicted?: unknown;
  confidence?: number | null;
  top_predictions?: { label?: string; class?: string; score?: number; confidence?: number }[] | null;
  boxes?: Record<string, unknown>[] | null;
  inference_ms?: number;
  extra?: Record<string, unknown> | null;
}

export interface AppRuntime {
  infer(node: AppNode, req: InferRequest): Promise<InferResultLike>;
  listFolder(path: string, extensions: string[], recursive: boolean): Promise<string[]>;
  readText(path: string): Promise<string>;
  /** append: anhaengen; header wird nur in eine neue/leere Datei geschrieben */
  writeText(path: string, content: string, append: boolean, header?: string): Promise<void>;
  /** Kopiert src nach folder/sub und liefert den Zielpfad */
  copyFile(src: string, folder: string, sub: string): Promise<string>;
  /** Schneidet Rechtecke als JPEG aus (leerer Ordner: Zwischenablage); null = zu klein */
  cropImage(src: string, rects: CropRect[], folder: string, padding: number): Promise<(string | null)[]>;
}

/** Eingaben eines Laufs je Baustein-Schluessel (Text, Datei oder Pfad-Override) */
export type RunInputs = Record<string, { text?: string; file?: string }>;

export interface ItemResult {
  index: number;
  name: string;
  values: Record<string, Val>;
  /** Bausteine, die in diesem Durchgang gelaufen sind */
  ran: string[];
  errors: Record<string, string>;
  results: { key: string; label: string; text: string }[];
  ms: number;
}

export interface RunSummary {
  total: number;
  done: number;
  stopped: boolean;
  items: ItemResult[];
  written: { key: string; path: string; rows: number }[];
  sorted: number;
  errors: number;
  fatal?: string;
}

export interface RunOptions {
  signal?: { aborted: boolean };
  maxItems?: number;
  /** Nur so viele Durchgaenge im Ergebnis behalten (Stapel mit tausenden Dateien) */
  keepItems?: number;
  onStart?: (total: number) => void;
  onNode?: (itemIndex: number, key: string, state: 'running' | 'done' | 'error') => void;
  onItem?: (item: ItemResult, done: number, total: number) => void;
  /** Nur diese Dateien statt des ganzen Ordners (Ordner beobachten) */
  files?: string[];
}

interface Item { name: string; value: Val }

export function basename(p: string): string {
  return p.split(/[\\/]/).pop() || p;
}

/** CSV/TSV mit Kopfzeile in Zeilen-Objekte (Trennzeichen aus der Kopfzeile) */
export function parseTable(content: string): { columns: string[]; rows: Record<string, string>[] } {
  const lines = joinQuotedLines(content.replace(/^﻿/, ''));
  if (!lines.length) return { columns: [], rows: [] };
  const head = lines[0];
  const sep = [',', ';', '\t'].map(s => [s, splitDelimitedLine(head, s).length] as const).sort((a, b) => b[1] - a[1])[0][0];
  const columns = splitDelimitedLine(head, sep);
  const rows = lines.slice(1).map(l => {
    const f = splitDelimitedLine(l, sep);
    return Object.fromEntries(columns.map((c, i) => [c, f[i] ?? '']));
  });
  return { columns, rows };
}

export function tableColumn(columns: string[], wanted: string): string | null {
  const w = wanted.trim();
  if (!w) return null;
  return columns.find(c => c === w) ?? columns.find(c => c.toLowerCase() === w.toLowerCase())
    ?? (/^\d+$/.test(w) ? columns[Number(w) - 1] ?? null : null);
}

async function batchItems(node: AppNode, inputs: RunInputs, rt: AppRuntime, given?: string[]): Promise<Item[]> {
  const override = inputs[node.key]?.text?.trim() || inputs[node.key]?.file?.trim();
  if (node.type === 'input.folder') {
    const path = override || String(node.config.path ?? '');
    const exts = ACCEPT_EXT[(node.config.accept ?? 'any') as FileAccept] ?? [];
    let files = given ?? await rt.listFolder(path, exts, !!node.config.recursive);
    const limit = Number(node.config.limit) || 0;
    if (limit > 0) files = files.slice(0, limit);
    return files.map(f => ({ name: basename(f), value: { file: f, name: basename(f) } }));
  }
  const path = override || String(node.config.path ?? '');
  const { columns, rows } = parseTable(await rt.readText(path));
  const col = tableColumn(columns, String(node.config.column ?? ''));
  if (!col) throw new Error(`column:${node.config.column}`);
  return rows.map((row, i) => ({ name: `#${i + 1}`, value: { text: row[col], row, name: `#${i + 1}` } }));
}

function singleValue(node: AppNode, inputs: RunInputs): Val {
  const given = inputs[node.key] ?? {};
  if (node.type === 'input.file') {
    const file = (given.file ?? given.text ?? node.config.default ?? '').trim();
    return file ? { file, name: basename(file) } : {};
  }
  return { text: given.text ?? String(node.config.default ?? '') };
}

function errorText(e: unknown): string {
  const s = e instanceof Error ? e.message : String(e);
  return s.length > 600 ? `${s.slice(0, 600)}…` : s;
}

export async function runApp(doc: AppDoc, inputs: RunInputs, rt: AppRuntime, opts: RunOptions = {}): Promise<RunSummary> {
  const summary: RunSummary = { total: 0, done: 0, stopped: false, items: [], written: [], sorted: 0, errors: 0 };
  const blocking = validateApp(doc).filter(i => i.level === 'error');
  const order = topoOrder(doc);
  if (blocking.length || !order) {
    summary.fatal = `invalid:${blocking.map(i => i.code).join(',') || 'cycle'}`;
    return summary;
  }
  const orderKeys = order.map(n => n.key);
  const batchNode = order.find(n => isBatchInput(n.type)) ?? null;

  let items: Item[];
  try {
    items = batchNode ? await batchItems(batchNode, inputs, rt, opts.files) : [{ name: '', value: {} }];
  } catch (e) {
    summary.fatal = errorText(e);
    return summary;
  }
  if (opts.maxItems && opts.maxItems > 0) items = items.slice(0, opts.maxItems);
  summary.total = items.length;
  opts.onStart?.(items.length);

  // Feste Eingaben (Text, Datei) gelten fuer alle Durchgaenge
  const fixed: Record<string, Val> = {};
  for (const n of order) if (isInput(n.type) && !isBatchInput(n.type)) fixed[n.key] = singleValue(n, inputs);

  const tables = new Map<string, Record<string, unknown>[]>();
  const cropSource = new Map<string, string | null>();
  const cropBelow = new Map<string, Set<string>>();
  for (const n of order) if (n.type === 'crop') { cropSource.set(n.key, fileSourceKey(doc, n.id)); cropBelow.set(n.id, descendants(doc, n.id)); }
  const sortFile = new Map<string, { fileKey: string | null; byKey: string | null }>();
  for (const n of order) {
    if (n.type === 'output.table') tables.set(n.key, []);
    if (n.type === 'output.sort') sortFile.set(n.key, { fileKey: fileSourceKey(doc, n.id), byKey: sortByKey(doc, n) });
  }

  for (let idx = 0; idx < items.length; idx++) {
    if (opts.signal?.aborted) { summary.stopped = true; break; }
    const t0 = Date.now();
    const item = items[idx];
    const values: Record<string, Val> = {};
    const flags = new Map<string, Set<Handle>>();
    const res: ItemResult = { index: idx, name: item.name, values, ran: [], errors: {}, results: [], ms: 0 };

    // Ein Durchgang ab Position `from`. Hinter "Treffer ausschneiden" laeuft der
    // Rest einmal je Ausschnitt (Teil "#1", "#2" …); Bausteine, die nicht hinter
    // dem Ausschnitt liegen, laufen dabei nicht noch einmal.
    const exec = async (from: number, values: Record<string, Val>, flags: Map<string, Set<Handle>>, part: string, only: Set<string> | null) => {
      const skip = new Set<string>();
      for (let i = from; i < order.length; i++) {
        const node = order[i];
        if (opts.signal?.aborted) break;
        if (skip.has(node.id) || (only && !only.has(node.id))) continue;
        let input: Val | undefined;
        if (!isInput(node.type)) {
          const edge = incoming(doc, node.id).find(e => flags.get(e.source)?.has(e.sourceHandle));
          if (!edge) continue;
          input = values[doc.nodes.find(n => n.id === edge.source)!.key];
        }
        opts.onNode?.(idx, node.key, 'running');
        try {
          const c = node.config;
          let out: Handle = 'out';
          switch (node.type) {
            case 'input.text':
            case 'input.file':
              values[node.key] = fixed[node.key];
              break;
            case 'input.folder':
            case 'input.table':
              values[node.key] = item.value;
              break;
            case 'model': {
              const req: InferRequest = {};
              const file = typeof input?.file === 'string' ? input.file : '';
              if (file) req.file = file; else req.text = typeof input?.text === 'string' ? input.text : mainText(input);
              const q = String(c.question ?? '').trim();
              if (q) req.question = renderTemplate(q, values, input);
              const params: Record<string, unknown> = {};
              if (Number(c.maxTokens) > 0) params.max_new_tokens = Number(c.maxTokens);
              if (typeof c.temperature === 'number') params.temperature = c.temperature;
              if (Object.keys(params).length) req.params = params;
              values[node.key] = modelValue(await rt.infer(node, req));
              break;
            }
            case 'condition': {
              const pass = compare(input?.[String(c.field ?? 'label')], (c.op ?? 'eq') as CondOp, String(c.value ?? ''));
              values[node.key] = { ...(input ?? {}), passed: pass };
              out = pass ? 'yes' : 'no';
              break;
            }
            case 'switch': {
              out = switchCase(node, input);
              values[node.key] = { ...(input ?? {}), branch: out === 'other' ? '' : String(input?.[String(c.field ?? 'label')] ?? '') };
              break;
            }
            case 'crop': {
              const srcKey = cropSource.get(node.key) ?? null;
              const src = srcKey ? values[srcKey]?.file : undefined;
              if (typeof src !== 'string' || !src) throw new Error('no-file');
              const rects = cropRects(input, c);
              const paths = rects.length ? await rt.cropImage(src, rects, String(c.folder ?? ''), Number(c.padding) || 0) : [];
              const parts = rects.map((r, k) => ({ r, path: paths[k], k })).filter(p => typeof p.path === 'string');
              values[node.key] = { count: parts.length, text: String(parts.length) };
              flags.set(node.id, new Set());
              res.ran.push(node.key);
              opts.onNode?.(idx, node.key, 'done');
              const below = cropBelow.get(node.id)!;
              for (const id of below) skip.add(id);
              for (const p of parts) {
                if (opts.signal?.aborted) break;
                const name = basename(p.path as string);
                const v2: Record<string, Val> = { ...values, [node.key]: {
                  file: p.path, name, label: p.r.label, text: p.r.label,
                  ...(p.r.confidence !== null ? { confidence: p.r.confidence } : {}), index: p.k + 1, count: parts.length,
                } };
                const f2 = new Map(flags);
                f2.set(node.id, new Set(['out']));
                await exec(i + 1, v2, f2, `${part}#${p.k + 1}`, below);
                Object.assign(values, Object.fromEntries([...below].map(id => {
                  const key = doc.nodes.find(n => n.id === id)!.key;
                  return [key, v2[key]];
                }).filter(([, v]) => v !== undefined)));
              }
              continue;
            }
            case 'template':
              values[node.key] = { text: renderTemplate(String(c.template ?? ''), values, input) };
              break;
            case 'output.result': {
              const text = mainText(input);
              values[node.key] = { text };
              res.results.push({ key: node.key, label: part ? `${node.label} ${part}` : node.label, text });
              break;
            }
            case 'output.table': {
              const row = { item: item.name + (part ? ` ${part}` : ''), ...flattenRow(orderKeys, values) };
              tables.get(node.key)!.push(row);
              values[node.key] = { text: String(c.path ?? '') };
              break;
            }
            case 'output.sort': {
              const { fileKey, byKey } = sortFile.get(node.key)!;
              const src = fileKey ? values[fileKey]?.file : undefined;
              if (typeof src !== 'string' || !src) throw new Error('no-file');
              const label = mainText(byKey ? { label: values[byKey]?.label } : undefined) || 'unlabeled';
              const dest = await rt.copyFile(src, String(c.folder ?? ''), label);
              summary.sorted++;
              values[node.key] = { file: dest, text: label };
              break;
            }
          }
          flags.set(node.id, new Set([out]));
          res.ran.push(node.key);
          opts.onNode?.(idx, node.key, 'done');
        } catch (e) {
          res.errors[node.key] = (res.errors[node.key] ? `${res.errors[node.key]}; ` : '') + (part ? `${part}: ` : '') + errorText(e);
          opts.onNode?.(idx, node.key, 'error');
        }
      }
    };
    await exec(0, values, flags, '', null);

    res.ms = Date.now() - t0;
    if (!res.name) res.name = mainText(Object.values(fixed)[0]).slice(0, 60);
    if (Object.keys(res.errors).length) summary.errors++;
    summary.done = idx + 1;
    summary.items.push(res);
    const keep = opts.keepItems ?? 500;
    if (summary.items.length > keep) summary.items.shift();
    opts.onItem?.(res, idx + 1, items.length);
  }

  // Tabellen am Ende schreiben (auch nach Stopp: was fertig ist, bleibt erhalten)
  for (const node of order) {
    if (node.type !== 'output.table') continue;
    const rows = tables.get(node.key)!;
    const path = String(node.config.path ?? '');
    const append = !!node.config.append;
    const fmt = String(node.config.format ?? 'csv');
    try {
      if (fmt === 'json') {
        await rt.writeText(path, JSON.stringify(rows, null, 2) + '\n', false);
      } else if (fmt === 'jsonl') {
        await rt.writeText(path, rows.map(r => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), append);
      } else {
        const columns = Array.from(rows.reduce((s, r) => { Object.keys(r).forEach(k => s.add(k)); return s; }, new Set<string>(['item'])));
        const header = toCsv([], true, columns);
        const body = rows.length ? toCsv(rows, false, columns) : '';
        await rt.writeText(path, append ? body : header + body, append, append ? header : undefined);
      }
      summary.written.push({ key: node.key, path, rows: rows.length });
    } catch (e) {
      summary.fatal = `write:${path}: ${errorText(e)}`;
    }
  }
  return summary;
}
