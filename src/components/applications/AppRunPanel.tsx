// Testlauf: Eingaben angeben, ausfuehren, Ergebnisse je Durchgang ansehen.
// Der Zustand des laufenden Durchgangs geht an die Flaeche (onLive).

import { useEffect, useMemo, useRef, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, ChevronDown, ChevronRight, FolderOpen, Loader2, Play, Square, X } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { ACCEPT_EXT, isBatchInput, isInput, mainText, topoOrder, type AppDoc, type FileAccept, type Issue, type Val } from './appModel';
import { runApp, type AppRuntime, type ItemResult, type RunInputs, type RunSummary } from './appEngine';

export interface LiveState {
  states: Record<string, 'running' | 'done' | 'error'>;
  previews: Record<string, string>;
}

const SAMPLE = 3;

function preview(v: Val | undefined): string {
  if (!v) return '';
  const main = mainText(v);
  const conf = typeof v.confidence === 'number' ? ` · ${(v.confidence * 100).toFixed(0)} %` : '';
  const count = typeof v.count === 'number' ? ` · ${v.count}` : '';
  return `${main.replace(/\s+/g, ' ').slice(0, 80)}${conf}${count}`;
}

function ItemRow({ item, keys }: { item: ItemResult; keys: { key: string; label: string; type: string }[] }) {
  const { t } = useLanguage();
  const [openRow, setOpen] = useState(false);
  const errs = Object.entries(item.errors);
  // Tabellen-Ausgaben zeigen nur den Dateipfad; aussagekraeftiger ist der Schritt davor
  const shown = item.ran.filter(k => keys.find(x => x.key === k)?.type !== 'output.table');
  const lastKey = shown[shown.length - 1] ?? item.ran[item.ran.length - 1];
  return (
    <div className="border-b" style={{ borderColor: 'var(--ft-line)' }}>
      <button type="button" onClick={() => setOpen(o => !o)} className="w-full flex items-start gap-2 px-3 py-2 text-left hover:bg-white/[0.03]">
        {openRow ? <ChevronDown className="w-3.5 h-3.5 mt-0.5 text-gray-500 flex-none" /> : <ChevronRight className="w-3.5 h-3.5 mt-0.5 text-gray-500 flex-none" />}
        <span className="text-[12px] text-gray-400 w-40 truncate flex-none" title={item.name}>{item.name || `#${item.index + 1}`}</span>
        <span className="flex-1 min-w-0 text-[12.5px]">
          {item.results.map(r => (
            <span key={r.key} className="block truncate"><span className="text-gray-500">{r.label}: </span><span className="text-white">{r.text}</span></span>
          ))}
          {errs.map(([k, e]) => <span key={k} className="block truncate" style={{ color: 'var(--ft-bad)' }}>{k}: {e}</span>)}
          {!item.results.length && !errs.length && lastKey && (
            <span className="block truncate"><span className="text-gray-500">{keys.find(k => k.key === lastKey)?.label ?? lastKey}: </span><span className="text-white">{preview(item.values[lastKey])}</span></span>
          )}
        </span>
        <span className="text-[11px] text-gray-600 tabular-nums flex-none">{item.ms} ms</span>
      </button>
      {openRow && (
        <div className="px-9 pb-3">
          <div className="text-[11px] text-gray-500 mb-1">{t('applications.run.values')}</div>
          <table className="w-full text-[11.5px] font-mono">
            <tbody>
              {keys.filter(k => item.values[k.key] || item.errors[k.key]).map(k => (
                <tr key={k.key} className="align-top">
                  <td className="pr-3 py-0.5 text-gray-500 whitespace-nowrap">{k.key}</td>
                  <td className="py-0.5 break-all" style={{ color: item.errors[k.key] ? 'var(--ft-bad)' : 'var(--ft-muted)' }}>
                    {item.errors[k.key] ?? JSON.stringify(Object.fromEntries(Object.entries(item.values[k.key]).filter(([f]) => f !== 'row' && f !== 'boxes' && f !== 'top')))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default function AppRunPanel({ doc, issues, runtime, onLive, onClose, onFinished, runRequest }: {
  /** Startwunsch von aussen (Tastenkuerzel, Rechtsklick-Menue); n zaehlt hoch */
  runRequest?: { n: number; max?: number };
  doc: AppDoc;
  issues: Issue[];
  runtime: AppRuntime;
  onLive: (s: LiveState | null) => void;
  onClose: () => void;
  onFinished: (summary: RunSummary) => void;
}) {
  const { t } = useLanguage();
  const order = useMemo(() => topoOrder(doc) ?? doc.nodes, [doc]);
  const singles = order.filter(n => isInput(n.type) && !isBatchInput(n.type));
  const batch = order.find(n => isBatchInput(n.type)) ?? null;
  const blocked = issues.some(i => i.level === 'error');
  const [inputs, setInputs] = useState<RunInputs>({});
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [items, setItems] = useState<ItemResult[]>([]);
  const [summary, setSummary] = useState<RunSummary | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const signal = useRef({ aborted: false });

  const start = async (max?: number) => {
    signal.current = { aborted: false };
    setRunning(true);
    setItems([]);
    setSummary(null);
    setProgress(null);
    const t0 = Date.now();
    const live: LiveState = { states: {}, previews: {} };
    onLive({ ...live });
    const s = await runApp(doc, inputs, runtime, {
      signal: signal.current,
      maxItems: max,
      onStart: total => setProgress({ done: 0, total }),
      onNode: (_i, key, state) => {
        if (state === 'running') { for (const k of Object.keys(live.states)) if (live.states[k] !== 'running') delete live.states[k]; }
        live.states[key] = state;
        onLive({ states: { ...live.states }, previews: { ...live.previews } });
      },
      onItem: (item, done, total) => {
        for (const [k, v] of Object.entries(item.values)) live.previews[k] = preview(v);
        onLive({ states: { ...live.states }, previews: { ...live.previews } });
        setItems(list => [...list.slice(-499), item]);
        setProgress({ done, total });
      },
    });
    setElapsed((Date.now() - t0) / 1000);
    setSummary(s);
    setRunning(false);
    onLive({ states: {}, previews: live.previews });
    onFinished(s);
  };

  const handledRun = useRef(0);
  useEffect(() => {
    if (!runRequest || runRequest.n === handledRun.current) return;
    handledRun.current = runRequest.n;
    if (!running && !blocked) void start(runRequest.max);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runRequest?.n]);

  const keys = order.map(n => ({ key: n.key, label: n.label, type: n.type as string }));
  const pct = progress && progress.total ? Math.round((progress.done / progress.total) * 100) : 0;
  const folderOf = (p: string) => p.replace(/[\\/][^\\/]*$/, '');

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center gap-3 px-4 py-2.5 border-b" style={{ borderColor: 'var(--ft-line)' }}>
        <h3 className="text-[13px] font-semibold text-white">{t('applications.run.title')}</h3>
        {progress && (
          <div className="flex items-center gap-2 flex-1 max-w-md">
            <div className="flex-1 h-1 rounded-full overflow-hidden" style={{ background: 'var(--ft-sel)' }}>
              <div className="h-full transition-[width] duration-300" style={{ width: `${pct}%`, background: 'var(--ft-out)' }} />
            </div>
            <span className="text-[11.5px] text-gray-400 tabular-nums">{t('applications.run.progress', { done: progress.done, total: progress.total })}</span>
          </div>
        )}
        <span className="flex-1" />
        <button onClick={onClose} className="p-1 rounded-md text-gray-500 hover:text-white" aria-label={t('applications.run.close')} title={t('applications.run.close')}><X className="w-4 h-4" /></button>
      </div>

      <div className="flex-1 min-h-0 grid grid-cols-[300px_minmax(0,1fr)]">
        <div className="p-4 border-r overflow-y-auto" style={{ borderColor: 'var(--ft-line)' }}>
          {singles.map(n => (
            <div key={n.id} className="mb-3">
              <label className="block text-[11.5px] text-gray-400 mb-1">{n.label}</label>
              {n.type === 'input.text' ? (
                <textarea
                  rows={n.config.multiline ? 4 : 1}
                  value={inputs[n.key]?.text ?? n.config.default ?? ''}
                  onChange={e => setInputs(s => ({ ...s, [n.key]: { text: e.target.value } }))}
                  className="w-full rounded-lg bg-white/[0.05] border border-white/10 text-[13px] text-white px-2.5 py-1.5 outline-none focus:border-white/25 resize-y"
                />
              ) : (
                <button type="button" onClick={async () => {
                  const exts = ACCEPT_EXT[(n.config.accept ?? 'any') as FileAccept];
                  const r = await open({ multiple: false, filters: exts.length ? [{ name: exts.join(', '), extensions: exts }] : undefined });
                  if (typeof r === 'string') setInputs(s => ({ ...s, [n.key]: { file: r } }));
                }} className="w-full text-left rounded-lg bg-white/[0.05] border border-white/10 text-[12.5px] px-2.5 py-1.5 hover:border-white/25 truncate">
                  <span className={inputs[n.key]?.file || n.config.default ? 'text-white font-mono text-[12px]' : 'text-gray-500'}>
                    {inputs[n.key]?.file || n.config.default || t('applications.run.chooseFile')}
                  </span>
                </button>
              )}
            </div>
          ))}
          {batch && (
            <p className="text-[12px] text-gray-400 mb-3 break-all">
              {t('applications.run.batchFrom', { path: String(batch.config.path || '–') })}
            </p>
          )}
          {blocked && (
            <div className="flex items-start gap-1.5 text-[12px] mb-3" style={{ color: 'var(--ft-warn)' }}>
              <AlertTriangle className="w-3.5 h-3.5 mt-0.5 flex-none" />{t('applications.run.blocked')}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            {running ? (
              <button onClick={() => { signal.current.aborted = true; }} className="ft-btn ft-btn-ghost"><Square className="w-3.5 h-3.5" />{t('applications.run.stop')}</button>
            ) : (
              <>
                <button onClick={() => void start()} disabled={blocked} className="ft-btn ft-btn-primary" data-testid="app-run-start"><Play className="w-3.5 h-3.5" />{t('applications.run.start')}</button>
                {batch && <button onClick={() => void start(SAMPLE)} disabled={blocked} className="ft-btn ft-btn-ghost">{t('applications.run.sample', { count: SAMPLE })}</button>}
              </>
            )}
          </div>
          {running && doc.nodes.some(n => n.type === 'model') && (progress?.done ?? 0) === 0 && (
            <p className="flex items-center gap-1.5 text-[11.5px] text-gray-500 mt-3"><Loader2 className="w-3.5 h-3.5 animate-spin" />{t('applications.run.loadingModels')}</p>
          )}
          {summary && (
            <div className="mt-4 space-y-1.5 text-[12px]">
              {summary.fatal ? (
                <p style={{ color: 'var(--ft-bad)' }}>{t('applications.run.fatal', { error: summary.fatal })}</p>
              ) : summary.total === 0 ? (
                <p className="text-gray-400">{t('applications.run.noItems')}</p>
              ) : summary.stopped ? (
                <p className="text-gray-400">{t('applications.run.stopped', { done: summary.done, total: summary.total })}</p>
              ) : (
                <p className="text-gray-400">{t('applications.run.finished', { seconds: elapsed.toFixed(1) })}</p>
              )}
              {summary.errors > 0 && <p style={{ color: 'var(--ft-warn)' }}>{t('applications.run.errors', { count: summary.errors })}</p>}
              {summary.sorted > 0 && <p className="text-gray-300">{t('applications.run.sorted', { count: summary.sorted })}</p>}
              {summary.written.map(w => (
                <div key={w.key} className="flex items-center gap-2">
                  <span className="text-gray-300 break-all flex-1">{t('applications.run.written', { rows: w.rows, path: w.path })}</span>
                  <button onClick={() => { void invoke('open_path_in_finder', { path: folderOf(w.path) }).catch(() => {}); }} className="p-1 rounded text-gray-500 hover:text-white flex-none" title={t('applications.run.showFolder')} aria-label={t('applications.run.showFolder')}>
                    <FolderOpen className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
        <div className="overflow-y-auto min-h-0" data-testid="app-run-items">
          {items.length === 0 ? (
            <p className="text-[12.5px] text-gray-500 p-6 text-center">{t('applications.run.noResults')}</p>
          ) : items.map(it => <ItemRow key={it.index} item={it} keys={keys} />)}
        </div>
      </div>
    </div>
  );
}
