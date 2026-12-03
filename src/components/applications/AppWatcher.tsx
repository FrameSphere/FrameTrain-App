// Unsichtbar im Dashboard: sieht alle paar Sekunden nach, ob beobachtete
// Ordner neue Dateien haben, und laesst die Application dafuer laufen.

import { useEffect, useSyncExternalStore } from 'react';
import { FolderWatcher, type WatchStatus } from './appWatch';
import { appsApi, tauriRuntime } from './appRuntime';
import type { AppDoc } from './appModel';

const TICK_MS = 5000;
const listeners = new Set<() => void>();
let snapshot: Record<string, WatchStatus> = {};

function publish(s: WatchStatus | null, appId?: string) {
  const next = { ...snapshot };
  if (s) next[s.appId] = s; else if (appId) delete next[appId];
  snapshot = next;
  listeners.forEach(l => l());
}

/** Zustand des Beobachtens je Application (fuer Karten und Editor) */
export function useWatchStatus(appId: string | undefined): WatchStatus | undefined {
  const all = useSyncExternalStore(
    cb => { listeners.add(cb); return () => { listeners.delete(cb); }; },
    () => snapshot,
  );
  return appId ? all[appId] : undefined;
}

export default function AppWatcher() {
  useEffect(() => {
    const watcher = new FolderWatcher({
      rt: tauriRuntime(),
      storage: localStorage,
      now: () => Date.now(),
      onStatus: s => publish(s),
      onRun: (doc: AppDoc, summary) => {
        window.dispatchEvent(new CustomEvent('ft-apps-watch-run', { detail: { appId: doc.id, done: summary.done, errors: summary.errors } }));
      },
    });
    let alive = true;
    let running = false;
    const tick = async () => {
      if (running || !alive) return;
      running = true;
      try {
        const docs = await appsApi.list().catch(() => [] as AppDoc[]);
        await watcher.tick(docs);
        // Nicht mehr beobachtete Applications aus der Anzeige nehmen
        const live = new Set(watcher.allStatus().map(s => s.appId));
        for (const id of Object.keys(snapshot)) if (!live.has(id)) publish(null, id);
      } finally {
        running = false;
      }
    };
    const timer = window.setInterval(() => { void tick(); }, TICK_MS);
    void tick();
    return () => { alive = false; window.clearInterval(timer); };
  }, []);
  return null;
}
