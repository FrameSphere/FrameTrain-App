// Applications: Liste der eigenen Workflows, neu aus Vorlage, Import aus
// workflow.json, Oeffnen im Editor.

import { useCallback, useEffect, useState } from 'react';
import { open } from '@tauri-apps/plugin-dialog';
import { invoke } from '@tauri-apps/api/core';
import { AudioLines, Copy, Eye, EyeOff, FileUp, FolderInput, FolderOpen, Plus, Split, Table, Trash2, Workflow, X, type LucideIcon } from 'lucide-react';
import { useContextMenuActions, type ContextMenuAction } from '../../ui/contextMenuRegistry';
import { usePageShortcuts } from '../../ui/usePageShortcuts';
import { useLanguage } from '../../contexts/LanguageContext';
import ModalPortal from '../ui/ModalPortal';
import { useEscapeKey } from '../../hooks/useEscapeKey';
import { chainSummary, newId, type AppDoc } from './appModel';
import { TEMPLATES, createFromTemplate, type TemplateId } from './appTemplates';
import { appsApi } from './appRuntime';
import AppEditor from './AppEditor';
import { useWatchStatus } from './AppWatcher';

const TEMPLATE_ICON: Record<string, LucideIcon> = { Plus, FolderInput, Split, AudioLines, Table };

function relTime(ms: number, lang: string): string {
  const diff = (Date.now() - ms) / 1000;
  const rtf = new Intl.RelativeTimeFormat(lang, { numeric: 'auto' });
  if (diff < 60) return rtf.format(0, 'second');
  if (diff < 3600) return rtf.format(-Math.round(diff / 60), 'minute');
  if (diff < 86400) return rtf.format(-Math.round(diff / 3600), 'hour');
  return rtf.format(-Math.round(diff / 86400), 'day');
}

function NewDialog({ onClose, onCreate }: { onClose: () => void; onCreate: (doc: AppDoc) => void }) {
  const { t } = useLanguage();
  useEscapeKey(onClose);
  const [tpl, setTpl] = useState<TemplateId>('sortImages');
  const [name, setName] = useState('');
  const create = () => {
    const title = name.trim() || (tpl === 'blank' ? t('applications.untitled') : t(`applications.templates.${tpl}.name`));
    onCreate(createFromTemplate(tpl, title, k => t(k)));
  };
  return (
    <ModalPortal>
      <div className="fixed inset-0 z-[9000] flex items-center justify-center p-6" style={{ background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(6px)' }} onMouseDown={e => { if (e.target === e.currentTarget) onClose(); }}>
        <div className="w-full max-w-2xl rounded-2xl border border-white/10 bg-slate-900 shadow-2xl overflow-hidden" role="dialog" aria-label={t('applications.new')}>
          <div className="flex items-center justify-between px-5 py-4 border-b border-white/10">
            <h2 className="text-white font-semibold">{t('applications.templates.title')}</h2>
            <button onClick={onClose} className="text-gray-500 hover:text-white" aria-label={t('applications.export.cancel')}><X className="w-5 h-5" /></button>
          </div>
          <div className="p-5 grid grid-cols-2 gap-2.5">
            {TEMPLATES.map(x => {
              const Icon = TEMPLATE_ICON[x.icon] ?? Plus;
              const active = tpl === x.id;
              return (
                <button key={x.id} type="button" onClick={() => setTpl(x.id)} onDoubleClick={() => { setTpl(x.id); create(); }}
                  data-testid={`app-template-${x.id}`}
                  className={`text-left rounded-xl border px-3.5 py-3 transition-colors ${active ? 'border-white/30 bg-white/10' : 'border-white/5 bg-white/[0.03] hover:bg-white/[0.06]'}`}>
                  <div className="flex items-center gap-2 text-sm text-white font-medium"><Icon className="w-4 h-4 text-gray-400" />{t(`applications.templates.${x.id}.name`)}</div>
                  <p className="text-[12px] text-gray-400 mt-1 leading-snug">{t(`applications.templates.${x.id}.text`)}</p>
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-2 px-5 py-3.5 border-t border-white/10 bg-white/[0.02]">
            <input autoFocus value={name} onChange={e => setName(e.target.value)} onKeyDown={e => { if (e.key === 'Enter') create(); }}
              placeholder={t('applications.templates.namePlaceholder')}
              className="flex-1 rounded-lg bg-white/[0.05] border border-white/10 text-sm text-white px-3 py-2 outline-none focus:border-white/25" />
            <button onClick={create} className="ft-btn ft-btn-primary" data-testid="app-create">{t('applications.templates.create')}</button>
          </div>
        </div>
      </div>
    </ModalPortal>
  );
}

export default function ApplicationsPanel() {
  const { t, language } = useLanguage();
  const [apps, setApps] = useState<AppDoc[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [editing, setEditing] = useState<AppDoc | null>(null);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try { setApps(await appsApi.list()); } catch (e) { setError(String(e)); }
    setLoaded(true);
  }, []);
  useEffect(() => { void refresh(); }, [refresh]);

  const openNew = async (doc: AppDoc) => {
    setCreating(false);
    try {
      const saved = await appsApi.save(doc);
      setApps(list => [saved, ...list]);
      setEditing(saved);
    } catch (e) { setError(String(e)); }
  };

  const duplicate = async (a: AppDoc) => {
    const now = Date.now();
    await openNew({ ...structuredClone(a), id: newId('app'), name: t('applications.copyOf', { name: a.name }), created_at: now, updated_at: now, last_run: null });
  };

  const importFile = async () => {
    const p = await open({ multiple: false, filters: [{ name: 'workflow.json', extensions: ['json'] }] });
    if (typeof p !== 'string') return;
    try {
      const d = JSON.parse(await invoke<string>('apps_read_text', { path: p })) as AppDoc;
      if (!Array.isArray(d.nodes) || !Array.isArray(d.edges)) throw new Error('format');
      const now = Date.now();
      await openNew({ ...d, id: newId('app'), version: 1, description: d.description ?? '', name: d.name || t('applications.untitled'), created_at: now, updated_at: now, last_run: null });
    } catch {
      setError(t('applications.importError'));
    }
  };

  const removeApp = async (a: AppDoc) => {
    if (!window.confirm(t('applications.deleteConfirm', { name: a.name }))) return;
    await appsApi.remove(a.id).catch(e => setError(String(e)));
    setApps(list => list.filter(x => x.id !== a.id));
  };

  // Ordner beobachten an/aus (erste Ordner-Eingabe der Application)
  const setWatch = async (a: AppDoc, on: boolean) => {
    const folder = a.nodes.find(n => n.type === 'input.folder');
    if (!folder) return;
    const next: AppDoc = { ...a, nodes: a.nodes.map(n => (n.id === folder.id ? { ...n, config: { ...n.config, watch: on, watchSince: on ? Date.now() : null } } : n)) };
    try {
      const saved = await appsApi.save(next);
      setApps(list => list.map(x => (x.id === saved.id ? saved : x)));
    } catch (e) { setError(String(e)); }
  };

  // Rechtsklick: auf einer Karte deren Aktionen, sonst Neu und Import
  useContextMenuActions(ctx => {
    if (editing) return [];
    const group = t('applications.title');
    const id = (ctx.target?.closest('[data-app-id]') as HTMLElement | null)?.getAttribute('data-app-id');
    const a = id ? apps.find(x => x.id === id) : null;
    const out: ContextMenuAction[] = [];
    if (a) {
      out.push(
        { id: 'apps-open', group: a.name, label: t('applications.menu.open'), icon: FolderOpen, onSelect: () => setEditing(a) },
        { id: 'apps-dup', group: a.name, label: t('applications.duplicate'), icon: Copy, onSelect: () => { void duplicate(a); } },
        ...(a.nodes.some(n => n.type === 'input.folder') ? [
          a.nodes.some(n => n.type === 'input.folder' && n.config.watch)
            ? { id: 'apps-watch', group: a.name, label: t('applications.watch.menuStop'), icon: EyeOff, onSelect: () => { void setWatch(a, false); } }
            : { id: 'apps-watch', group: a.name, label: t('applications.watch.menuStart'), icon: Eye, onSelect: () => { void setWatch(a, true); } },
        ] : []),
        { id: 'apps-del', group: a.name, label: t('applications.delete'), icon: Trash2, danger: true, onSelect: () => { void removeApp(a); } },
      );
    }
    out.push(
      { id: 'apps-new', group, label: t('applications.menu.newApp'), icon: Plus, shortcut: '⌘N', onSelect: () => setCreating(true) },
      { id: 'apps-import', group, label: t('applications.menu.import'), icon: FileUp, onSelect: () => { void importFile(); } },
    );
    return out;
  });
  usePageShortcuts({ n: () => setCreating(true) }, !editing && !creating);

  if (editing) {
    return (
      <AppEditor
        key={editing.id}
        initial={editing}
        onBack={() => { setEditing(null); void refresh(); }}
        onSaved={d => setApps(list => list.map(a => (a.id === d.id ? d : a)))}
      />
    );
  }

  return (
    <div className="h-full overflow-auto">
      <div className="max-w-7xl mx-auto px-8 pt-7 pb-28 space-y-5">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h1 className="ft-h1">{t('applications.title')}</h1>
            <p className="text-gray-400 mt-1">{t('applications.subtitle')}</p>
          </div>
          <div className="flex items-center gap-2 flex-shrink-0">
            <button onClick={() => void importFile()} className="ft-btn ft-btn-ghost"><FileUp className="w-4 h-4" />{t('applications.import')}</button>
            <button onClick={() => setCreating(true)} className="ft-btn ft-btn-primary" data-testid="app-new"><Plus className="w-4 h-4" />{t('applications.new')}</button>
          </div>
        </div>

        {error && (
          <div className="flex items-center justify-between gap-3 rounded-xl px-3.5 py-2.5 text-[12.5px] border" style={{ color: 'var(--ft-bad)', borderColor: 'color-mix(in srgb, var(--ft-bad) 30%, transparent)' }}>
            <span>{error}</span>
            <button onClick={() => setError(null)} aria-label={t('applications.run.close')}><X className="w-4 h-4" /></button>
          </div>
        )}

        {loaded && apps.length === 0 ? (
          <div className="rounded-2xl border border-white/10 bg-white/[0.03] px-8 py-14 text-center">
            <Workflow className="w-10 h-10 text-gray-600 mx-auto" />
            <h2 className="text-white font-semibold mt-3">{t('applications.emptyTitle')}</h2>
            <p className="text-sm text-gray-400 mt-1.5 max-w-xl mx-auto leading-relaxed">{t('applications.emptyText')}</p>
            <button onClick={() => setCreating(true)} className="ft-btn ft-btn-primary mt-5 mx-auto"><Plus className="w-4 h-4" />{t('applications.new')}</button>
          </div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-3">
            {apps.map(a => {
              const chain = chainSummary(a, 6);
              return (
                <div key={a.id} data-app-id={a.id} className="group rounded-2xl border border-white/10 bg-white/[0.03] hover:bg-white/[0.05] transition-colors flex flex-col" data-testid="app-card">
                  <button type="button" onClick={() => setEditing(a)} className="text-left px-4 pt-3.5 pb-3 flex-1">
                    <div className="flex items-center gap-2">
                      <Workflow className="w-4 h-4 text-gray-500 flex-none" />
                      <h3 className="text-[14px] font-semibold text-white truncate">{a.name}</h3>
                    </div>
                    {a.description && <p className="text-[12.5px] text-gray-400 mt-1 line-clamp-2">{a.description}</p>}
                    <p className="text-[12px] text-gray-500 mt-2 truncate">{chain.join(' → ')}{a.nodes.length > chain.length ? ' → …' : ''}</p>
                  </button>
                  <div className="flex items-center gap-2 px-4 py-2 border-t" style={{ borderColor: 'var(--ft-line)' }}>
                    <WatchBadge appId={a.id} />
                    <span className="text-[11.5px] text-gray-500 flex-1 truncate">
                      {t('applications.steps', { count: a.nodes.length })} · {a.last_run ? t('applications.lastRun', { when: relTime(a.last_run.at, language), items: a.last_run.items }) : t('applications.neverRun')}
                    </span>
                    <button onClick={() => void duplicate(a)} className="p-1 rounded-md text-gray-500 hover:text-white opacity-0 group-hover:opacity-100 focus:opacity-100" title={t('applications.duplicate')} aria-label={t('applications.duplicate')}><Copy className="w-3.5 h-3.5" /></button>
                    <button onClick={() => { void removeApp(a); }} className="p-1 rounded-md text-gray-500 hover:text-red-300 opacity-0 group-hover:opacity-100 focus:opacity-100" title={t('applications.delete')} aria-label={t('applications.delete')}><Trash2 className="w-3.5 h-3.5" /></button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
      {creating && <NewDialog onClose={() => setCreating(false)} onCreate={d => void openNew(d)} />}
    </div>
  );
}

/** Kleines Zeichen auf der Karte, solange ein Ordner beobachtet wird */
function WatchBadge({ appId }: { appId: string }) {
  const { t } = useLanguage();
  const st = useWatchStatus(appId);
  if (!st) return null;
  const color = st.blocked || st.lastError ? 'var(--ft-warn)' : 'var(--ft-ok)';
  const title = [
    st.folder,
    t('applications.watch.processed', { n: st.processed }),
    st.blocked ? t('applications.watch.blocked', { issue: t(`applications.issue.${st.blocked}`) }) : null,
    st.lastError ? t('applications.watch.lastError', { error: st.lastError }) : null,
  ].filter(Boolean).join('\n');
  return (
    <span className="flex items-center gap-1 text-[11px] flex-none" style={{ color }} title={title} data-testid="app-watch-badge">
      <Eye className={`w-3.5 h-3.5 ${st.running ? 'animate-pulse' : ''}`} />
      {t('applications.watch.badge')}{st.processed ? ` · ${st.processed}` : ''}
    </span>
  );
}
