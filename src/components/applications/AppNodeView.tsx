// Ein Baustein auf der Flaeche: Symbol, Name, Kurzfassung der Einstellung,
// im Testlauf Zustand und letzter Wert.

import { memo, useEffect } from 'react';
import { Handle, Position, useUpdateNodeInternals, type NodeProps } from '@xyflow/react';
import {
  Braces, Crop, File, FileSpreadsheet, GitFork, FolderInput, FolderTree, Layers, Loader2, MessageSquareText, Split, Table, Type,
  type LucideIcon,
} from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { NODE_GROUP, isInput, switchCases, type AppNode, type NodeType } from './appModel';
import { basename } from './appEngine';

export const NODE_ICON: Record<NodeType, LucideIcon> = {
  'input.text': Type,
  'input.file': File,
  'input.folder': FolderInput,
  'input.table': Table,
  model: Layers,
  condition: Split,
  switch: GitFork,
  crop: Crop,
  template: Braces,
  'output.result': MessageSquareText,
  'output.table': FileSpreadsheet,
  'output.sort': FolderTree,
};

/** Farbe je Gruppe, gedaempft: nur Symbol und Rand */
export const GROUP_TINT: Record<string, string> = {
  input: 'var(--ft-series-1)',
  model: 'var(--ft-accent-text)',
  logic: 'var(--ft-series-4)',
  output: 'var(--ft-ok)',
};

const OP_SYMBOL: Record<string, string> = { eq: '=', neq: '≠', contains: '∋', gt: '>', gte: '≥', lt: '<', lte: '≤', empty: '= ∅', notempty: '≠ ∅' };

export function nodeSummary(n: AppNode, t: (k: string, p?: Record<string, string | number> | string) => string): string {
  const c = n.config;
  switch (n.type) {
    case 'input.text': return t('applications.summary.textInput');
    case 'input.file': return c.default ? basename(c.default) : (c.accept && c.accept !== 'any' ? t(`applications.accept.${c.accept}`) : t('applications.summary.anyFile'));
    case 'input.folder': return c.path ? `${basename(c.path)} · ${t(`applications.accept.${c.accept ?? 'any'}`)}` : t('applications.summary.chooseFolder');
    case 'input.table': return c.path ? `${basename(c.path)}${c.column ? ` · ${t('applications.summary.column', { column: c.column })}` : ''}` : t('applications.summary.chooseTable');
    case 'model': return c.modelName ? `${c.modelName}${c.versionName ? ` · ${c.versionName}` : ''}` : t('applications.summary.chooseModel');
    case 'condition': return `${c.field ?? 'label'} ${OP_SYMBOL[c.op] ?? c.op}${c.op === 'empty' || c.op === 'notempty' ? '' : ` ${c.value ?? ''}`}`;
    case 'switch': return switchCases(n).length ? `${c.field ?? 'label'}: ${switchCases(n).map(k => k.value || '?').join(' · ')}` : t('applications.summary.addCases');
    case 'crop': {
      const which = t(`applications.crop.which_${c.which ?? 'all'}`);
      return c.labels ? `${which} · ${c.labels}` : which;
    }
    case 'template': return String(c.template ?? '').replace(/\s+/g, ' ').slice(0, 42);
    case 'output.result': return t('applications.summary.everything');
    case 'output.table': return c.path ? basename(c.path) : t('applications.summary.choosePath');
    case 'output.sort': return c.folder ? `${basename(c.folder)}/<label>/` : t('applications.summary.choosePath');
  }
}

export interface NodeData extends Record<string, unknown> {
  node: AppNode;
  state?: 'running' | 'done' | 'error' | null;
  preview?: string | null;
  issue?: boolean;
}

function AppNodeViewImpl({ data, selected }: NodeProps) {
  const { t } = useLanguage();
  const { node, state, preview, issue } = data as NodeData;
  const Icon = NODE_ICON[node.type];
  const tint = GROUP_TINT[NODE_GROUP[node.type]];
  const ring = state === 'running' ? 'var(--ft-out)' : state === 'error' ? 'var(--ft-bad)' : selected ? 'var(--ft-accent)' : issue ? 'var(--ft-warn)' : 'var(--ft-line-strong)';
  const isCond = node.type === 'condition';
  const cases = node.type === 'switch' ? switchCases(node) : [];
  const outs = node.type === 'switch' ? [...cases.map(k => ({ id: k.id, label: k.value || '?' })), { id: 'other', label: t('applications.summary.other') }] : [];
  const width = Math.max(220, outs.length * 72);
  const updateInternals = useUpdateNodeInternals();
  const handleKey = outs.map(o => o.id).join('|');
  useEffect(() => { if (node.type === 'switch') updateInternals(node.id); }, [handleKey, node.id, node.type, updateInternals]);

  return (
    <div
      className="rounded-[12px] px-3 py-2.5 transition-[border-color] duration-150"
      style={{ width, background: 'var(--ft-panel-2)', border: `1px solid ${ring}`, boxShadow: selected ? '0 0 0 3px color-mix(in srgb, var(--ft-accent) 22%, transparent)' : undefined }}
      data-testid={`app-node-${node.key}`}
    >
      {!isInput(node.type) && <Handle type="target" position={Position.Top} className="ft-app-handle" />}
      <div className="flex items-center gap-2 min-w-0">
        <span className="w-6 h-6 rounded-md flex items-center justify-center flex-none" style={{ background: `color-mix(in srgb, ${tint} 16%, transparent)` }}>
          <Icon className="w-3.5 h-3.5" style={{ color: tint }} strokeWidth={2} />
        </span>
        <span className="text-[13px] font-medium text-white truncate flex-1">{node.label}</span>
        {state === 'running' && <Loader2 className="w-3.5 h-3.5 animate-spin flex-none" style={{ color: 'var(--ft-out-text)' }} />}
        {state === 'done' && <span className="text-[11px] flex-none" style={{ color: 'var(--ft-ok)' }}>✓</span>}
        {state === 'error' && <span className="text-[11px] flex-none" style={{ color: 'var(--ft-bad)' }}>⚠</span>}
        {!state && issue && <span className="text-[11px] flex-none" style={{ color: 'var(--ft-warn)' }} aria-label="!">●</span>}
      </div>
      <div className="mt-1 text-[11.5px] text-gray-500 truncate" title={nodeSummary(node, t)}>{nodeSummary(node, t)}</div>
      {preview ? (
        <div className="mt-1.5 text-[11.5px] font-mono truncate rounded px-1.5 py-0.5" style={{ color: 'var(--ft-out-text)', background: 'color-mix(in srgb, var(--ft-out) 9%, transparent)' }} title={preview}>
          {preview}
        </div>
      ) : null}
      {isCond ? (
        <>
          <Handle id="yes" type="source" position={Position.Bottom} className="ft-app-handle ft-app-handle-yes" style={{ left: '28%' }} />
          <Handle id="no" type="source" position={Position.Bottom} className="ft-app-handle ft-app-handle-no" style={{ left: '72%' }} />
          <div className="flex justify-between text-[10.5px] mt-1 px-[17%]">
            <span style={{ color: 'var(--ft-ok)' }}>{t('applications.summary.yes')}</span>
            <span style={{ color: 'var(--ft-warn)' }}>{t('applications.summary.no')}</span>
          </div>
        </>
      ) : node.type === 'switch' ? (
        <>
          {outs.map((o, i) => (
            <Handle key={o.id} id={o.id} type="source" position={Position.Bottom} className="ft-app-handle" style={{ left: `${((i + 0.5) / outs.length) * 100}%` }} />
          ))}
          <div className="flex text-[10.5px] mt-1">
            {outs.map(o => (
              <span key={o.id} className="flex-1 text-center truncate px-0.5" style={{ color: o.id === 'other' ? 'var(--ft-warn)' : 'var(--ft-series-4)' }} title={o.label}>{o.label}</span>
            ))}
          </div>
        </>
      ) : node.type.startsWith('output.') ? null : (
        <Handle id="out" type="source" position={Position.Bottom} className="ft-app-handle" />
      )}
    </div>
  );
}

export const AppNodeView = memo(AppNodeViewImpl);
