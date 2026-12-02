// Export als Python-Projekt: ueber die FrameTrain-API oder eigenstaendig mit
// mitkopierten Modellen.

import { useEffect, useMemo, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { homeDir } from '@tauri-apps/api/path';
import { open } from '@tauri-apps/plugin-dialog';
import { Check, Download, FolderOpen, Loader2, Package, Plug, X } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import ModalPortal from '../ui/ModalPortal';
import { useEscapeKey } from '../../hooks/useEscapeKey';
import { slugKey, type AppDoc, type Issue } from './appModel';
import { exportFiles, type ExportMode } from './appCodegen';

interface Estimate { version_id: string; server: string; bytes: number; error: string | null }
interface ApiInfo { enabled: boolean; port: number; url: string; running: boolean }

export function fmtBytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} KB`;
}

export default function AppExportDialog({ doc, issues, onClose }: { doc: AppDoc; issues: Issue[]; onClose: () => void }) {
  const { t } = useLanguage();
  const [mode, setMode] = useState<ExportMode>('api');
  const [api, setApi] = useState<ApiInfo | null>(null);
  const [estimates, setEstimates] = useState<Estimate[]>([]);
  const [parent, setParent] = useState('');
  const [folder, setFolder] = useState(() => slugKey(doc.name).replace(/_/g, '-'));
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<{ step: string; done: number; total: number } | null>(null);
  const [done, setDone] = useState<{ dir: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEscapeKey(() => { if (!busy) onClose(); });

  const models = useMemo(() => doc.nodes.filter(n => n.type === 'model' && n.config.versionId), [doc]);
  const blocked = issues.some(i => i.level === 'error');

  useEffect(() => {
    invoke<ApiInfo>('apps_api_info').then(setApi).catch(() => {});
    homeDir().then(h => setParent(p => p || `${h.replace(/[\\/]+$/, '')}/FrameTrain Apps`)).catch(() => setParent(p => p || '~/FrameTrain Apps'));
    const ids = Array.from(new Set(models.map(m => String(m.config.versionId))));
    invoke<Estimate[]>('apps_export_estimate', { versionIds: ids }).then(setEstimates).catch(() => {});
  }, [models]);

  useEffect(() => {
    let un: (() => void) | undefined;
    let disposed = false;
    listen<{ step: string; done: number; total: number }>('apps-export-progress', e => setProgress(e.payload))
      .then(fn => { if (disposed) fn(); else un = fn; }).catch(() => {});
    return () => { disposed = true; un?.(); };
  }, []);

  const localBytes = estimates.reduce((s, e) => s + e.bytes, 0) + 4e6;
  const modelErrors = estimates.filter(e => e.error);
  const dest = `${parent.replace(/[\\/]+$/, '')}/${folder.trim() || 'app'}`;

  const enableApi = async () => {
    try {
      const s = await invoke<Record<string, unknown>>('hosting_get_settings');
      await invoke('hosting_save_settings', { settings: { ...s, api_enabled: true } });
      setApi(await invoke<ApiInfo>('apps_api_info'));
    } catch (e) { setError(String(e)); }
  };

  const run = async () => {
    setBusy(true);
    setError(null);
    setProgress(null);
    try {
      const apiUrl = api?.url ?? 'http://127.0.0.1:47860/v1';
      const files = exportFiles(doc, mode, apiUrl);
      const servers = estimates.map(e => e.server);
      if (mode === 'local') {
        const req = files.find(f => f.path === 'requirements.txt');
        if (req && servers.includes('yolo') && !req.content.includes('ultralytics')) req.content += 'ultralytics\n';
      }
      const res = await invoke<{ dir: string }>('apps_export', {
        dest,
        files,
        mode,
        models: models.map(m => ({ key: m.key, version_id: m.config.versionId, model_id: m.config.modelId, name: m.config.modelName || m.label })),
      });
      setDone(res);
    } catch (e) {
      setError(String(e));
    }
    setBusy(false);
  };

  const stepText = (s: string) => s.startsWith('model:') ? t('applications.export.copying', { name: s.slice(6) }) : s === 'runtime' ? t('applications.export.runtime') : t('applications.export.working');
  const firstInput = doc.nodes.find(n => n.type.startsWith('input.'));

  return (
    <ModalPortal>
      <div className="fixed inset-0 z-[9000] flex items-center justify-center p-6" style={{ background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(6px)' }} onMouseDown={e => { if (e.target === e.currentTarget && !busy) onClose(); }}>
        <div className="w-full max-w-2xl max-h-[88vh] flex flex-col rounded-2xl border border-white/10 bg-slate-900 shadow-2xl overflow-hidden" role="dialog" aria-label={t('applications.export.title')}>
          <div className="flex items-center justify-between px-5 py-4 border-b border-white/10">
            <div className="flex items-center gap-2.5">
              <Download className="w-5 h-5 text-gray-300" />
              <h2 className="text-white font-semibold">{t('applications.export.title')}</h2>
            </div>
            <button onClick={onClose} disabled={busy} className="text-gray-500 hover:text-white disabled:opacity-40" aria-label={t('applications.export.cancel')}><X className="w-5 h-5" /></button>
          </div>

          {done ? (
            <div className="px-5 py-5 overflow-y-auto">
              <div className="flex items-start gap-2 text-sm text-white">
                <Check className="w-4 h-4 mt-0.5 flex-none" style={{ color: 'var(--ft-ok)' }} />
                <span className="break-all">{t('applications.export.done', { dir: done.dir })}</span>
              </div>
              <div className="mt-4 text-[12px] text-gray-400">{t('applications.export.howTo')}</div>
              <pre className="mt-1.5 rounded-xl bg-white/[0.06] border border-white/10 p-3 text-[12px] font-mono text-gray-200 whitespace-pre-wrap">{[
                `cd "${done.dir}"`,
                ...(mode === 'local' ? ['pip install -r requirements.txt'] : []),
                firstInput ? `python3 app.py --${firstInput.key} "<${firstInput.label}>"` : 'python3 app.py',
                'python3 app.py --serve',
              ].join('\n')}</pre>
              <div className="flex justify-end gap-2 mt-5">
                <button onClick={() => { void invoke('open_path_in_finder', { path: done.dir }).catch(() => {}); }} className="ft-btn ft-btn-ghost"><FolderOpen className="w-4 h-4" />{t('applications.export.open')}</button>
                <button onClick={onClose} className="ft-btn ft-btn-primary">{t('applications.export.close')}</button>
              </div>
            </div>
          ) : (
            <>
              <div className="px-5 py-4 overflow-y-auto space-y-4">
                <p className="text-[13px] text-gray-400 leading-relaxed">{t('applications.export.intro')}</p>
                <div className="grid grid-cols-2 gap-3">
                  {(['api', 'local'] as ExportMode[]).map(m => {
                    const Icon = m === 'api' ? Plug : Package;
                    const active = mode === m;
                    return (
                      <button key={m} type="button" onClick={() => setMode(m)} disabled={busy}
                        className={`text-left rounded-xl border px-3.5 py-3 transition-colors ${active ? 'border-white/30 bg-white/10' : 'border-white/10 bg-white/[0.03] hover:bg-white/[0.06]'}`}>
                        <div className="flex items-center gap-2 text-sm text-white font-medium"><Icon className="w-4 h-4" />{t(`applications.export.${m}`)}</div>
                        <p className="text-[12px] text-gray-400 mt-1 leading-snug">{t(`applications.export.${m}Text`)}</p>
                        {m === 'local' && estimates.length > 0 && <p className="text-[11.5px] text-gray-500 mt-1.5">{t('applications.export.size', { size: fmtBytes(localBytes) })}</p>}
                      </button>
                    );
                  })}
                </div>

                {mode === 'api' && api && (
                  <div className="flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-white/[0.03] px-3.5 py-2.5 text-[12.5px]">
                    <span className="flex items-center gap-2" style={{ color: api.enabled ? 'var(--ft-ok)' : 'var(--ft-warn)' }}>
                      <Plug className="w-4 h-4" />
                      {api.enabled ? t('applications.export.apiOn', { url: api.url }) : t('applications.export.apiOff')}
                    </span>
                    {!api.enabled && <button onClick={() => void enableApi()} className="ft-btn ft-btn-ghost">{t('applications.export.enableApi')}</button>}
                  </div>
                )}

                {modelErrors.map(e => {
                  const n = models.find(m => m.config.versionId === e.version_id);
                  return <p key={e.version_id} className="text-[12px]" style={{ color: 'var(--ft-bad)' }}>{t('applications.export.modelError', { name: n?.label ?? e.version_id, error: e.error ?? '' })}</p>;
                })}

                <div className="grid grid-cols-[1fr_200px] gap-3">
                  <div>
                    <label className="block text-[11.5px] text-gray-400 mb-1">{t('applications.export.target')}</label>
                    <div className="flex gap-1.5">
                      <input value={parent} onChange={e => setParent(e.target.value)} className="w-full rounded-lg bg-white/[0.05] border border-white/10 text-[12px] font-mono text-white px-2.5 py-1.5 outline-none" />
                      <button type="button" onClick={async () => { const r = await open({ directory: true, multiple: false }); if (typeof r === 'string') setParent(r); }}
                        className="px-2 rounded-lg border border-white/10 text-gray-300 hover:bg-white/5" title={t('applications.export.choose')} aria-label={t('applications.export.choose')}>
                        <FolderOpen className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                  <div>
                    <label className="block text-[11.5px] text-gray-400 mb-1">{t('applications.export.folderName')}</label>
                    <input value={folder} onChange={e => setFolder(e.target.value.replace(/[\\/]/g, '-'))} className="w-full rounded-lg bg-white/[0.05] border border-white/10 text-[12px] font-mono text-white px-2.5 py-1.5 outline-none" />
                  </div>
                </div>

                {blocked && <p className="text-[12px]" style={{ color: 'var(--ft-warn)' }}>{t('applications.export.blocked')}</p>}
                {busy && (
                  <div className="space-y-1.5">
                    <div className="flex items-center gap-2 text-[12px] text-gray-400"><Loader2 className="w-3.5 h-3.5 animate-spin" />{stepText(progress?.step ?? '')}</div>
                    {progress && progress.total > 0 && (
                      <div className="h-1 rounded-full overflow-hidden" style={{ background: 'var(--ft-sel)' }}>
                        <div className="h-full" style={{ width: `${Math.min(100, Math.round((progress.done / progress.total) * 100))}%`, background: 'var(--ft-out)' }} />
                      </div>
                    )}
                  </div>
                )}
                {error && <p className="text-[12px] break-words" style={{ color: 'var(--ft-bad)' }}>{error}</p>}
              </div>
              <div className="flex justify-end gap-2 px-5 py-3.5 border-t border-white/10 bg-white/[0.02]">
                <button onClick={onClose} disabled={busy} className="ft-btn ft-btn-ghost">{t('applications.export.cancel')}</button>
                <button onClick={() => void run()} disabled={busy || blocked || !parent.trim() || modelErrors.length > 0} className="ft-btn ft-btn-primary" data-testid="app-export-start">
                  {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}{t('applications.export.start')}
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </ModalPortal>
  );
}
