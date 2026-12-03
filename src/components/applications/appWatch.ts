// Ordner beobachten: Applications mit einer Ordner-Eingabe, bei der
// "Ordner beobachten" an ist, laufen fuer jede neue Datei. Laeuft in der
// Webview, solange FrameTrain offen ist (AppWatcher in Dashboard).
//
// Regeln:
//  * Beim Einschalten zaehlt alles, was schon im Ordner liegt, als gesehen.
//  * Eine neue Datei laeuft erst beim naechsten Nachsehen, wenn sie dann noch
//    da ist (halb kopierte Dateien nicht anfassen).
//  * Was gesehen wurde, bleibt im localStorage: Dateien, die bei geschlossener
//    App dazukamen, laufen beim naechsten Start.

import { ACCEPT_EXT, validateApp, type AppDoc, type AppNode, type FileAccept } from './appModel';
import { runApp, type AppRuntime, type RunSummary } from './appEngine';

export interface WatchStatus {
  appId: string;
  folder: string;
  processed: number;
  lastAt: number | null;
  lastError: string | null;
  running: boolean;
  /** Fehler-Code aus validateApp, solange die Application nicht laufen kann */
  blocked: string | null;
}

interface Stored { since: number; seen: string[]; processed: number }

export interface WatchDeps {
  rt: AppRuntime;
  storage: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;
  now: () => number;
  onStatus?: (s: WatchStatus) => void;
  onRun?: (doc: AppDoc, summary: RunSummary) => void;
}

const MAX_SEEN = 20000;
const key = (appId: string) => `ft_app_watch_${appId}`;

export function watchNode(doc: AppDoc): AppNode | null {
  return doc.nodes.find(n => n.type === 'input.folder' && n.config.watch && String(n.config.path ?? '').trim()) ?? null;
}

export class FolderWatcher {
  private pending = new Map<string, Set<string>>();
  private lastCheck = new Map<string, number>();
  private status = new Map<string, WatchStatus>();
  private busy = new Set<string>();

  constructor(private deps: WatchDeps) {}

  getStatus(appId: string): WatchStatus | undefined { return this.status.get(appId); }
  allStatus(): WatchStatus[] { return [...this.status.values()]; }

  private load(appId: string): Stored | null {
    try { return JSON.parse(this.deps.storage.getItem(key(appId)) ?? 'null'); } catch { return null; }
  }
  private save(appId: string, s: Stored) {
    try { this.deps.storage.setItem(key(appId), JSON.stringify({ ...s, seen: s.seen.slice(-MAX_SEEN) })); } catch { /* voll */ }
  }
  private emit(s: WatchStatus) { this.status.set(s.appId, s); this.deps.onStatus?.(s); }

  /** Ein Durchgang ueber alle Applications. `docs` ist die aktuelle Liste. */
  async tick(docs: AppDoc[]): Promise<void> {
    const active = new Set<string>();
    for (const doc of docs) {
      const node = watchNode(doc);
      if (!node) continue;
      active.add(doc.id);
      const interval = Math.max(5, Number(node.config.interval) || 15) * 1000;
      const last = this.lastCheck.get(doc.id) ?? 0;
      if (this.busy.has(doc.id) || this.deps.now() - last < interval) continue;
      this.lastCheck.set(doc.id, this.deps.now());
      await this.check(doc, node);
    }
    // Abgeschaltete Applications vergessen (Status und Zwischenstand)
    for (const id of [...this.status.keys()]) {
      if (!active.has(id)) { this.status.delete(id); this.pending.delete(id); this.lastCheck.delete(id); }
    }
  }

  private async check(doc: AppDoc, node: AppNode) {
    const folder = String(node.config.path);
    const prev = this.status.get(doc.id);
    const base: WatchStatus = prev ?? { appId: doc.id, folder, processed: 0, lastAt: null, lastError: null, running: false, blocked: null };
    const blocking = validateApp(doc).find(i => i.level === 'error');
    if (blocking) { this.emit({ ...base, folder, blocked: blocking.code }); return; }

    let files: string[];
    try {
      files = await this.deps.rt.listFolder(folder, ACCEPT_EXT[(node.config.accept ?? 'any') as FileAccept] ?? [], !!node.config.recursive);
    } catch (e) {
      this.emit({ ...base, folder, blocked: null, lastError: String(e instanceof Error ? e.message : e) });
      return;
    }
    const since = Number(node.config.watchSince) || 0;
    let stored = this.load(doc.id);
    if (!stored || stored.since !== since) {
      // Gerade eingeschaltet: was schon da ist, gilt als gesehen
      stored = { since, seen: files, processed: 0 };
      this.save(doc.id, stored);
      this.pending.set(doc.id, new Set());
      this.emit({ ...base, folder, processed: 0, blocked: null });
      return;
    }
    const seen = new Set(stored.seen);
    const fresh = files.filter(f => !seen.has(f));
    const waiting = this.pending.get(doc.id) ?? new Set<string>();
    const ready = fresh.filter(f => waiting.has(f));
    this.pending.set(doc.id, new Set(fresh.filter(f => !waiting.has(f))));
    if (!ready.length) { this.emit({ ...base, folder, processed: stored.processed, blocked: null }); return; }

    this.busy.add(doc.id);
    this.emit({ ...base, folder, processed: stored.processed, running: true, blocked: null });
    let lastError: string | null = null;
    try {
      const summary = await runApp(doc, {}, this.deps.rt, { files: ready });
      if (summary.fatal) lastError = summary.fatal;
      else {
        const errItem = summary.items.find(i => Object.keys(i.errors).length);
        if (errItem) lastError = `${errItem.name}: ${Object.values(errItem.errors)[0]}`;
      }
      this.deps.onRun?.(doc, summary);
    } catch (e) {
      lastError = String(e instanceof Error ? e.message : e);
    } finally {
      this.busy.delete(doc.id);
    }
    // Auch Dateien mit Fehler gelten als gesehen: sonst liefe ein kaputtes Bild endlos
    const next: Stored = { since, seen: [...stored.seen, ...ready], processed: stored.processed + ready.length };
    this.save(doc.id, next);
    this.emit({ ...base, folder, processed: next.processed, lastAt: this.deps.now(), lastError, running: false, blocked: null });
  }
}
