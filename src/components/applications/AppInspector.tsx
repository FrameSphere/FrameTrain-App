// Einstellungen des gewaehlten Bausteins (oder der Application selbst).

import { useEffect, useMemo, useRef, useState } from 'react';
import { open, save } from '@tauri-apps/plugin-dialog';
import { invoke } from '@tauri-apps/api/core';
import { AlertTriangle, FolderOpen, Trash2 } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import {
  ACCEPT_EXT, COND_FIELDS, COND_OPS, ancestors, renameNode, type AppDoc, type AppNode, type FileAccept, type Issue,
} from './appModel';
import { parseTable } from './appEngine';
import { versionLabel, type ModelChoice } from './appRuntime';
import { NODE_ICON } from './AppNodeView';

const inputCls = 'w-full rounded-lg bg-white/[0.05] border border-white/10 text-[13px] text-white px-2.5 py-1.5 outline-none focus:border-white/25 placeholder-gray-600';
const labelCls = 'block text-[11.5px] text-gray-400 mb-1';

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="mb-3.5">
      <label className={labelCls}>{label}</label>
      {children}
      {hint && <p className="text-[11px] text-gray-500 mt-1 leading-snug">{hint}</p>}
    </div>
  );
}

function PathInput({ value, onChange, pick, placeholder }: { value: string; onChange: (v: string) => void; pick: () => Promise<string | null>; placeholder?: string }) {
  const { t } = useLanguage();
  return (
    <div className="flex gap-1.5">
      <input value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder} className={`${inputCls} font-mono text-[12px]`} spellCheck={false} />
      <button type="button" onClick={async () => { const p = await pick(); if (p) onChange(p); }}
        className="px-2 rounded-lg border border-white/10 text-gray-300 hover:bg-white/5 flex-none" title={t('applications.inspector.choose')} aria-label={t('applications.inspector.choose')}>
        <FolderOpen className="w-4 h-4" />
      </button>
    </div>
  );
}

const pickDir = async () => { const r = await open({ directory: true, multiple: false }); return typeof r === 'string' ? r : null; };
const pickFile = (exts: string[]) => async () => {
  const r = await open({ multiple: false, filters: exts.length ? [{ name: exts.join(', '), extensions: exts }] : undefined });
  return typeof r === 'string' ? r : null;
};

/** Spaltenkoepfe der gewaehlten CSV, damit man nicht raten muss */
function useColumns(path: string): string[] {
  const [cols, setCols] = useState<string[]>([]);
  useEffect(() => {
    if (!path.trim()) { setCols([]); return; }
    let alive = true;
    invoke<string>('apps_read_text', { path }).then(txt => { if (alive) setCols(parseTable(txt.split('\n').slice(0, 2).join('\n')).columns); }).catch(() => { if (alive) setCols([]); });
    return () => { alive = false; };
  }, [path]);
  return cols;
}

function ValueChips({ doc, node, onInsert }: { doc: AppDoc; node: AppNode; onInsert: (s: string) => void }) {
  const { t } = useLanguage();
  const before = ancestors(doc, node.id);
  const chips = ['{{input}}', ...before.flatMap(n => (n.type === 'model' ? [`{{${n.key}.label}}`, `{{${n.key}.confidence}}`] : [`{{${n.key}}}`]))];
  return (
    <div className="mt-1.5">
      <div className="text-[11px] text-gray-500 mb-1">{t('applications.inspector.available')}</div>
      <div className="flex flex-wrap gap-1">
        {chips.map(c => (
          <button key={c} type="button" onClick={() => onInsert(c)} className="px-1.5 py-0.5 rounded-md text-[11px] font-mono border border-white/10 text-gray-300 hover:bg-white/10">{c}</button>
        ))}
      </div>
    </div>
  );
}

export default function AppInspector({ doc, node, issues, models, onChange, onDelete }: {
  doc: AppDoc;
  node: AppNode | null;
  issues: Issue[];
  models: ModelChoice[];
  onChange: (doc: AppDoc) => void;
  onDelete: (id: string) => void;
}) {
  const { t, language } = useLanguage();
  const tplRef = useRef<HTMLTextAreaElement | null>(null);
  const [labelDraft, setLabelDraft] = useState(node?.label ?? '');
  useEffect(() => { setLabelDraft(node?.label ?? ''); }, [node?.id, node?.label]);
  const columns = useColumns(node?.type === 'input.table' ? String(node.config.path ?? '') : '');
  const nodeIssues = useMemo(() => issues.filter(i => node && i.nodeId === node.id), [issues, node]);

  if (!node) {
    return (
      <div className="p-4">
        <h3 className="text-[13px] font-semibold text-white mb-3">{t('applications.inspector.app')}</h3>
        <Field label={t('applications.inspector.name')}>
          <input value={doc.name} onChange={e => onChange({ ...doc, name: e.target.value })} className={inputCls} />
        </Field>
        <Field label={t('applications.inspector.description')}>
          <textarea value={doc.description} rows={3} onChange={e => onChange({ ...doc, description: e.target.value })}
            placeholder={t('applications.inspector.descriptionPlaceholder')} className={`${inputCls} resize-none`} />
        </Field>
        <p className="text-[12px] text-gray-500 leading-relaxed">{t('applications.inspector.nothingSelected')}</p>
        {issues.length > 0 && (
          <div className="mt-4">
            <div className="text-[11.5px] text-gray-400 mb-1.5">{t('applications.inspector.issuesTitle')}</div>
            <ul className="space-y-1">
              {issues.map((i, k) => {
                const n = doc.nodes.find(x => x.id === i.nodeId);
                return (
                  <li key={k} className="flex items-start gap-1.5 text-[12px]" style={{ color: i.level === 'error' ? 'var(--ft-warn)' : 'var(--ft-muted)' }}>
                    <AlertTriangle className="w-3.5 h-3.5 mt-0.5 flex-none" />
                    <span>{n ? `${n.label}: ` : ''}{t(`applications.issue.${i.code}`)}</span>
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
    );
  }

  const c = node.config;
  const set = (patch: Record<string, unknown>) => onChange({ ...doc, nodes: doc.nodes.map(n => (n.id === node.id ? { ...n, config: { ...n.config, ...patch } } : n)) });
  const Icon = NODE_ICON[node.type];
  const insertTpl = (field: 'template' | 'question', s: string) => {
    const el = tplRef.current;
    const cur = String(c[field] ?? '');
    if (el && field === 'template') {
      const a = el.selectionStart ?? cur.length, b = el.selectionEnd ?? cur.length;
      set({ [field]: cur.slice(0, a) + s + cur.slice(b) });
    } else set({ [field]: cur + s });
  };
  const model = models.find(m => m.id === c.modelId) ?? null;

  return (
    <div className="p-4">
      <div className="flex items-center gap-2 mb-3">
        <Icon className="w-4 h-4 text-gray-400" />
        <h3 className="text-[13px] font-semibold text-white flex-1">{t(`applications.node.${node.type.replace(".", "_")}`)}</h3>
        <button onClick={() => onDelete(node.id)} className="p-1 rounded-md text-gray-500 hover:text-red-300 hover:bg-red-500/10" title={t('applications.editor.deleteNode')} aria-label={t('applications.editor.deleteNode')}>
          <Trash2 className="w-4 h-4" />
        </button>
      </div>

      <Field label={t('applications.inspector.stepName')} hint={t('applications.inspector.key', { key: node.key })}>
        <input value={labelDraft} onChange={e => setLabelDraft(e.target.value)}
          onBlur={() => { if (labelDraft.trim() && labelDraft !== node.label) onChange(renameNode(doc, node.id, labelDraft.trim())); else setLabelDraft(node.label); }}
          onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); }}
          className={inputCls} />
      </Field>

      {nodeIssues.length > 0 && (
        <div className="mb-3.5 px-2.5 py-2 rounded-lg text-[12px] border" style={{ color: 'var(--ft-warn)', borderColor: 'color-mix(in srgb, var(--ft-warn) 30%, transparent)', background: 'color-mix(in srgb, var(--ft-warn) 8%, transparent)' }}>
          {nodeIssues.map((i, k) => <div key={k}>{t(`applications.issue.${i.code}`)}</div>)}
        </div>
      )}

      {node.type === 'input.text' && (
        <>
          <Field label={t('applications.inspector.defaultText')}>
            <textarea value={c.default ?? ''} rows={3} onChange={e => set({ default: e.target.value })} className={`${inputCls} resize-y`} />
          </Field>
          <label className="flex items-center gap-2 text-[12px] text-gray-300"><input type="checkbox" checked={!!c.multiline} onChange={e => set({ multiline: e.target.checked })} />{t('applications.inspector.multiline')}</label>
        </>
      )}

      {node.type === 'input.file' && (
        <>
          <Field label={t('applications.inspector.accept')}>
            <select value={c.accept ?? 'any'} onChange={e => set({ accept: e.target.value })} className={inputCls}>
              {(Object.keys(ACCEPT_EXT) as FileAccept[]).map(a => <option key={a} value={a}>{t(`applications.accept.${a}`)}</option>)}
            </select>
          </Field>
          <Field label={t('applications.inspector.defaultFile')}>
            <PathInput value={c.default ?? ''} onChange={v => set({ default: v })} pick={pickFile(ACCEPT_EXT[(c.accept ?? 'any') as FileAccept])} />
          </Field>
        </>
      )}

      {node.type === 'input.folder' && (
        <>
          <Field label={t('applications.inspector.folder')}>
            <PathInput value={c.path ?? ''} onChange={v => set({ path: v })} pick={pickDir} placeholder={language === 'de' ? '~/Bilder/Eingang' : '~/Pictures/Inbox'} />
          </Field>
          <Field label={t('applications.inspector.accept')}>
            <select value={c.accept ?? 'any'} onChange={e => set({ accept: e.target.value })} className={inputCls}>
              {(Object.keys(ACCEPT_EXT) as FileAccept[]).map(a => <option key={a} value={a}>{t(`applications.accept.${a}`)}</option>)}
            </select>
          </Field>
          <Field label={t('applications.inspector.limit')}>
            <input type="number" min={0} value={c.limit ?? 0} onChange={e => set({ limit: Math.max(0, Number(e.target.value) || 0) })} className={inputCls} />
          </Field>
          <label className="flex items-center gap-2 text-[12px] text-gray-300"><input type="checkbox" checked={!!c.recursive} onChange={e => set({ recursive: e.target.checked })} />{t('applications.inspector.recursive')}</label>
        </>
      )}

      {node.type === 'input.table' && (
        <>
          <Field label={t('applications.inspector.table')}>
            <PathInput value={c.path ?? ''} onChange={v => set({ path: v })} pick={pickFile(['csv', 'tsv', 'txt'])} />
          </Field>
          <Field label={t('applications.inspector.column')} hint={columns.length ? t('applications.inspector.columnsFound', { columns: columns.join(', ') }) : undefined}>
            {columns.length ? (
              <select value={c.column ?? ''} onChange={e => set({ column: e.target.value })} className={inputCls}>
                <option value="">–</option>
                {columns.map(col => <option key={col} value={col}>{col}</option>)}
              </select>
            ) : (
              <input value={c.column ?? ''} onChange={e => set({ column: e.target.value })} placeholder={t('applications.inspector.columnPlaceholder')} className={inputCls} />
            )}
          </Field>
        </>
      )}

      {node.type === 'model' && (
        <>
          {models.length === 0 ? (
            <p className="text-[12px] text-gray-400 mb-3">{t('applications.inspector.noModels')}</p>
          ) : (
            <>
              <Field label={t('applications.inspector.model')}>
                <select value={c.modelId ?? ''} className={inputCls} onChange={e => {
                  const m = models.find(x => x.id === e.target.value);
                  const v = m?.versions[0];
                  set({ modelId: m?.id ?? '', modelName: m?.name ?? '', versionId: v?.id ?? '', versionName: v ? versionLabel(v, t('applications.inspector.original')) : '' });
                }}>
                  <option value="">–</option>
                  {models.map(m => <option key={m.id} value={m.id}>{m.name}{m.model_type ? ` · ${m.model_type}` : ''}</option>)}
                </select>
              </Field>
              {model && (
                <Field label={t('applications.inspector.version')}>
                  <select value={c.versionId ?? ''} className={inputCls} onChange={e => {
                    const v = model.versions.find(x => x.id === e.target.value);
                    set({ versionId: v?.id ?? '', versionName: v ? versionLabel(v, t('applications.inspector.original')) : '' });
                  }}>
                    {model.versions.map(v => <option key={v.id} value={v.id}>{versionLabel(v, t('applications.inspector.original'))}</option>)}
                  </select>
                </Field>
              )}
            </>
          )}
          <p className="text-[11.5px] text-gray-500 mb-3.5 leading-snug">{t('applications.inspector.inputRule')}</p>
          <Field label={t('applications.inspector.question')} hint={t('applications.inspector.questionHint', { example: language === 'de' ? '{{schritt.text}}' : '{{step.text}}' })}>
            <input value={c.question ?? ''} onChange={e => set({ question: e.target.value })} className={`${inputCls} font-mono text-[12px]`} />
          </Field>
          <div className="grid grid-cols-2 gap-2">
            <Field label={t('applications.inspector.maxTokens')}>
              <input type="number" min={0} value={c.maxTokens ?? 0} onChange={e => set({ maxTokens: Math.max(0, Number(e.target.value) || 0) })} className={inputCls} />
            </Field>
            <Field label={t('applications.inspector.temperature')}>
              <input type="number" min={0} max={2} step={0.1} value={c.temperature ?? ''} onChange={e => set({ temperature: e.target.value === '' ? null : Number(e.target.value) })} className={inputCls} />
            </Field>
          </div>
          <div className="text-[11.5px] text-gray-400">{t('applications.inspector.produces')}</div>
          <div className="mt-1 font-mono text-[11.5px] text-gray-500 leading-relaxed">label · text · confidence · top · count · boxes</div>
        </>
      )}

      {node.type === 'condition' && (
        <>
          <Field label={t('applications.inspector.field')}>
            <select value={c.field ?? 'label'} onChange={e => set({ field: e.target.value })} className={inputCls}>
              {COND_FIELDS.map(f => <option key={f} value={f}>{t(`applications.field.${f}`)}</option>)}
            </select>
          </Field>
          <Field label={t('applications.inspector.operator')}>
            <select value={c.op ?? 'eq'} onChange={e => set({ op: e.target.value })} className={inputCls}>
              {COND_OPS.map(o => <option key={o} value={o}>{t(`applications.op.${o}`)}</option>)}
            </select>
          </Field>
          {c.op !== 'empty' && c.op !== 'notempty' && (
            <Field label={t('applications.inspector.compareWith')}>
              <input value={c.value ?? ''} onChange={e => set({ value: e.target.value })} className={inputCls} />
            </Field>
          )}
          <p className="text-[11.5px] text-gray-500 leading-snug">{t('applications.inspector.branches')}</p>
        </>
      )}

      {node.type === 'template' && (
        <Field label={t('applications.inspector.template')} hint={t('applications.inspector.templateHint', { tplInput: '{{input}}', tplField: language === 'de' ? '{{name.feld}}' : '{{name.field}}' })}>
          <textarea ref={tplRef} value={c.template ?? ''} rows={6} onChange={e => set({ template: e.target.value })} className={`${inputCls} font-mono text-[12px] resize-y`} spellCheck={false} />
          <ValueChips doc={doc} node={node} onInsert={s => insertTpl('template', s)} />
        </Field>
      )}

      {node.type === 'output.result' && <p className="text-[12px] text-gray-500 leading-relaxed">{t('applications.inspector.resultHint')}</p>}

      {node.type === 'output.table' && (
        <>
          <Field label={t('applications.inspector.format')}>
            <select value={c.format ?? 'csv'} onChange={e => set({ format: e.target.value })} className={inputCls}>
              <option value="csv">CSV</option><option value="json">JSON</option><option value="jsonl">JSON Lines</option>
            </select>
          </Field>
          <Field label={t('applications.inspector.outPath')} hint={t('applications.inspector.tableCols')}>
            <PathInput value={c.path ?? ''} onChange={v => set({ path: v })} pick={async () => {
              const ext = c.format === 'json' ? 'json' : c.format === 'jsonl' ? 'jsonl' : 'csv';
              const r = await save({ defaultPath: `${node.key}.${ext}`, filters: [{ name: ext.toUpperCase(), extensions: [ext] }] });
              return r ?? null;
            }} />
          </Field>
          {c.format !== 'json' && <label className="flex items-center gap-2 text-[12px] text-gray-300"><input type="checkbox" checked={!!c.append} onChange={e => set({ append: e.target.checked })} />{t('applications.inspector.append')}</label>}
        </>
      )}

      {node.type === 'output.sort' && (
        <>
          <Field label={t('applications.inspector.sortFolder')}>
            <PathInput value={c.folder ?? ''} onChange={v => set({ folder: v })} pick={pickDir} />
          </Field>
          <Field label={t('applications.inspector.sortBy')}>
            <select value={c.by ?? ''} onChange={e => set({ by: e.target.value })} className={inputCls}>
              <option value="">{t('applications.inspector.sortByAuto')}</option>
              {ancestors(doc, node.id).filter(n => n.type === 'model').map(n => <option key={n.key} value={n.key}>{n.label}</option>)}
            </select>
          </Field>
          <p className="text-[11.5px] text-gray-500 leading-snug">{t('applications.inspector.sortHint')}</p>
        </>
      )}
    </div>
  );
}
