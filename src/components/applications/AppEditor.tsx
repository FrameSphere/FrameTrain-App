// Editor einer Application: Bausteine links, Flaeche in der Mitte,
// Einstellungen rechts, Testlauf unten, Code-Ansicht und Export oben.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background, BackgroundVariant, Controls, ReactFlow, ReactFlowProvider, applyNodeChanges, useReactFlow,
  type Connection, type Edge, type EdgeChange, type Node, type NodeChange,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { ArrowLeft, Check, Copy, Download, Loader2, Play, Redo2, Undo2 } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import {
  NODE_GROUP, PALETTE, isInput, isOutput, newId, newNode, validateApp,
  type AppDoc, type AppEdge, type Handle as HandleId, type NodeType,
} from './appModel';
import { exportFiles } from './appCodegen';
import { appsApi, tauriRuntime, useModelChoices } from './appRuntime';
import { AppNodeView, GROUP_TINT, NODE_ICON, type NodeData } from './AppNodeView';
import AppInspector from './AppInspector';
import AppRunPanel, { type LiveState } from './AppRunPanel';
import AppExportDialog from './AppExportDialog';

const nodeTypes = { app: AppNodeView };
const DND = 'application/ft-app-node';

function CodeView({ doc }: { doc: AppDoc }) {
  const { t } = useLanguage();
  const files = useMemo(() => exportFiles(doc, 'api', 'http://127.0.0.1:47860/v1').filter(f => ['app.py', 'README.md', 'ft_app.py'].includes(f.path)), [doc]);
  const [file, setFile] = useState('app.py');
  const [copied, setCopied] = useState(false);
  const cur = files.find(f => f.path === file) ?? files[0];
  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="flex items-center gap-3 px-4 py-2 border-b" style={{ borderColor: 'var(--ft-line)' }}>
        <div className="ft-seg">
          {files.map(f => (
            <button key={f.path} onClick={() => setFile(f.path)} className={`ft-seg-item font-mono text-[12px] ${f.path === cur.path ? 'is-active' : ''}`}>{f.path}</button>
          ))}
        </div>
        <span className="text-[12px] text-gray-500 flex-1 truncate">{t('applications.code.hint')}</span>
        <button onClick={() => { void navigator.clipboard?.writeText(cur.content).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); }).catch(() => {}); }} className="ft-btn ft-btn-ghost">
          {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}{copied ? t('applications.code.copied') : t('applications.code.copy')}
        </button>
      </div>
      <pre className="flex-1 min-h-0 overflow-auto p-4 text-[12px] leading-[1.55] font-mono text-gray-200 whitespace-pre" data-testid="app-code">{cur.content}</pre>
    </div>
  );
}

function EditorInner({ initial, onBack, onSaved }: { initial: AppDoc; onBack: () => void; onSaved: (doc: AppDoc) => void }) {
  const { t } = useLanguage();
  const rf = useReactFlow();
  const [doc, setDoc] = useState<AppDoc>(initial);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [view, setView] = useState<'build' | 'code'>('build');
  const [runOpen, setRunOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [live, setLive] = useState<LiveState | null>(null);
  const [saveState, setSaveState] = useState<{ kind: 'saved' | 'saving' | 'error'; error?: string }>({ kind: 'saved' });
  const { models } = useModelChoices();
  const runtime = useMemo(() => tauriRuntime(), []);
  const issues = useMemo(() => validateApp(doc), [doc]);
  const issueNodes = useMemo(() => new Set(issues.map(i => i.nodeId).filter(Boolean) as string[]), [issues]);

  // ── Speichern (verzoegert, beim Verlassen sofort) ──
  const pending = useRef<AppDoc | null>(null);
  const timer = useRef<number | null>(null);
  const flush = useCallback(async () => {
    if (timer.current) { window.clearTimeout(timer.current); timer.current = null; }
    const d = pending.current;
    if (!d) return;
    pending.current = null;
    setSaveState({ kind: 'saving' });
    try {
      const saved = await appsApi.save(d);
      setSaveState({ kind: 'saved' });
      onSaved(saved);
    } catch (e) {
      setSaveState({ kind: 'error', error: String(e) });
    }
  }, [onSaved]);
  // Rueckgaengig: Zustaende vor einer Aenderung; schnelle Folgen (Tippen, Ziehen)
  // landen als ein Schritt im Verlauf.
  const docRef = useRef(doc);
  const undoStack = useRef<AppDoc[]>([]);
  const redoStack = useRef<AppDoc[]>([]);
  const lastPush = useRef(0);
  const [, setHistoryTick] = useState(0);
  const commit = useCallback((d: AppDoc) => {
    docRef.current = d;
    setDoc(d);
    pending.current = d;
    if (timer.current) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => { void flush(); }, 500);
  }, [flush]);
  const update = useCallback((next: AppDoc | ((d: AppDoc) => AppDoc)) => {
    const prev = docRef.current;
    const d = typeof next === 'function' ? next(prev) : next;
    if (d === prev) return;
    const now = Date.now();
    if (now - lastPush.current > 800) {
      undoStack.current = [...undoStack.current.slice(-99), prev];
      redoStack.current = [];
      setHistoryTick(x => x + 1);
    }
    lastPush.current = now;
    commit(d);
  }, [commit]);
  const undo = useCallback(() => {
    const prev = undoStack.current.pop();
    if (!prev) return;
    redoStack.current = [...redoStack.current, docRef.current];
    lastPush.current = 0;
    setHistoryTick(x => x + 1);
    commit({ ...prev, last_run: docRef.current.last_run });
  }, [commit]);
  const redo = useCallback(() => {
    const next = redoStack.current.pop();
    if (!next) return;
    undoStack.current = [...undoStack.current, docRef.current];
    lastPush.current = 0;
    setHistoryTick(x => x + 1);
    commit({ ...next, last_run: docRef.current.last_run });
  }, [commit]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.key.toLowerCase() !== 'z') return;
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return;
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, redo]);
  useEffect(() => () => { void flush(); }, [flush]);

  // ── Flaeche: Knoten behalten Groesse/Auswahl, Inhalte kommen aus doc ──
  const [rfNodes, setRfNodes] = useState<Node[]>([]);
  useEffect(() => {
    setRfNodes(prev => doc.nodes.map(n => {
      const p = prev.find(x => x.id === n.id);
      const data: NodeData = { node: n, state: live?.states[n.key] ?? null, preview: live?.previews[n.key] ?? null, issue: issueNodes.has(n.id) };
      return { ...(p ?? {}), id: n.id, type: 'app', position: p?.dragging ? p.position : { x: n.x, y: n.y }, data, selected: n.id === selectedId };
    }));
  }, [doc.nodes, live, issueNodes, selectedId]);

  const rfEdges: Edge[] = useMemo(() => doc.edges.map(e => {
    const color = e.sourceHandle === 'yes' ? 'var(--ft-ok)' : e.sourceHandle === 'no' ? 'var(--ft-warn)' : 'var(--ft-line-strong)';
    const target = doc.nodes.find(n => n.id === e.target);
    const active = live && target && live.states[target.key];
    return {
      id: e.id, source: e.source, target: e.target, sourceHandle: e.sourceHandle,
      animated: !!active && live.states[target!.key] === 'running',
      style: { stroke: active ? 'var(--ft-out)' : color, strokeWidth: 1.6 },
    };
  }), [doc.edges, doc.nodes, live]);

  const onNodesChange = useCallback((changes: NodeChange[]) => {
    setRfNodes(nds => applyNodeChanges(changes, nds));
    const moved = changes.filter(c => c.type === 'position' && c.position && !c.dragging) as { id: string; position: { x: number; y: number } }[];
    const removed = changes.filter(c => c.type === 'remove').map(c => (c as { id: string }).id);
    const sel = changes.filter(c => c.type === 'select') as { id: string; selected: boolean }[];
    if (sel.length) {
      const on = sel.find(s => s.selected);
      if (on) setSelectedId(on.id);
      else if (sel.some(s => s.id === selectedId)) setSelectedId(null);
    }
    if (moved.length || removed.length) {
      update(d => ({
        ...d,
        nodes: d.nodes.filter(n => !removed.includes(n.id)).map(n => {
          const m = moved.find(x => x.id === n.id);
          return m ? { ...n, x: Math.round(m.position.x), y: Math.round(m.position.y) } : n;
        }),
        edges: d.edges.filter(e => !removed.includes(e.source) && !removed.includes(e.target)),
      }));
      if (removed.includes(selectedId ?? '')) setSelectedId(null);
    }
  }, [update, selectedId]);

  const onEdgesChange = useCallback((changes: EdgeChange[]) => {
    const removed = changes.filter(c => c.type === 'remove').map(c => (c as { id: string }).id);
    if (removed.length) update(d => ({ ...d, edges: d.edges.filter(e => !removed.includes(e.id)) }));
  }, [update]);

  const canConnect = useCallback((d: AppDoc, source: string, target: string, handle: HandleId) => {
    if (source === target) return false;
    const s = d.nodes.find(n => n.id === source), tg = d.nodes.find(n => n.id === target);
    if (!s || !tg || isOutput(s.type) || isInput(tg.type)) return false;
    return !d.edges.some(e => e.source === source && e.target === target && e.sourceHandle === handle);
  }, []);

  const onConnect = useCallback((c: Connection) => {
    if (!c.source || !c.target) return;
    const handle = (c.sourceHandle ?? 'out') as HandleId;
    update(d => (canConnect(d, c.source!, c.target!, handle)
      ? { ...d, edges: [...d.edges, { id: newId('e'), source: c.source!, target: c.target!, sourceHandle: handle }] }
      : d));
  }, [update, canConnect]);

  /** Baustein hinzufuegen: frei an `pos` oder unter den ausgewaehlten, dann verbunden */
  const addNode = useCallback((type: NodeType, pos?: { x: number; y: number }) => {
    const d = doc;
    const sel = d.nodes.find(n => n.id === selectedId) ?? null;
    let x = 0, y = 0;
    if (pos) { x = pos.x; y = pos.y; }
    else if (sel) {
      x = sel.x; y = sel.y + 140;
      while (d.nodes.some(n => Math.abs(n.x - x) < 200 && Math.abs(n.y - y) < 80)) x += 250;
    } else if (d.nodes.length) {
      const low = d.nodes.reduce((a, b) => (b.y > a.y ? b : a));
      x = low.x; y = low.y + 140;
    }
    const node = newNode(type, t(`applications.node.${type.replace(".", "_")}`), d.nodes.map(n => n.key), Math.round(x), Math.round(y));
    const edges: AppEdge[] = [...d.edges];
    if (!pos && sel && !isOutput(sel.type) && !isInput(type)) {
      const handle: HandleId = sel.type === 'condition' ? (d.edges.some(e => e.source === sel.id && e.sourceHandle === 'yes') ? 'no' : 'yes') : 'out';
      edges.push({ id: newId('e'), source: sel.id, target: node.id, sourceHandle: handle });
    }
    update({ ...d, nodes: [...d.nodes, node], edges });
    setSelectedId(node.id);
  }, [doc, update, selectedId, t]);

  const deleteNode = useCallback((id: string) => {
    update(d => ({ ...d, nodes: d.nodes.filter(n => n.id !== id), edges: d.edges.filter(e => e.source !== id && e.target !== id) }));
    setSelectedId(null);
  }, [update]);

  const didFit = useRef(false);
  useEffect(() => {
    if (didFit.current || !rfNodes.length || !rfNodes.every(n => n.measured)) return;
    didFit.current = true;
    requestAnimationFrame(() => rf.fitView({ padding: 0.25, maxZoom: 1 }));
  }, [rfNodes, rf]);

  const prevRunOpen = useRef(runOpen);
  useEffect(() => {
    if (prevRunOpen.current === runOpen) return;
    prevRunOpen.current = runOpen;
    const id = window.setTimeout(() => rf.fitView({ padding: 0.25, maxZoom: 1, duration: 200 }), 60);
    return () => window.clearTimeout(id);
  }, [runOpen, rf]);

  const selected = doc.nodes.find(n => n.id === selectedId) ?? null;
  const errors = issues.filter(i => i.level === 'error').length;

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* Kopfzeile */}
      <div className="flex items-center gap-3 px-4 py-2.5 border-b flex-none" style={{ borderColor: 'var(--ft-line)' }}>
        <button onClick={() => { void flush().then(onBack); }} className="ft-icon-btn" title={t('applications.editor.back')} aria-label={t('applications.editor.back')}>
          <ArrowLeft className="w-[17px] h-[17px]" />
        </button>
        <input value={doc.name} onChange={e => update({ ...doc, name: e.target.value })} aria-label={t('applications.inspector.name')}
          className="bg-transparent text-[15px] font-semibold text-white outline-none min-w-0 w-[min(340px,30vw)] rounded px-1 hover:bg-white/5 focus:bg-white/5" />
        <span className="text-[11.5px] flex items-center gap-1.5" style={{ color: saveState.kind === 'error' ? 'var(--ft-bad)' : 'var(--ft-faint)' }}>
          {saveState.kind === 'saving' && <Loader2 className="w-3 h-3 animate-spin" />}
          {saveState.kind === 'saved' ? t('applications.editor.saved') : saveState.kind === 'saving' ? t('applications.editor.saving') : t('applications.editor.saveError', { error: saveState.error ?? '' })}
        </span>
        <span className="flex-1" />
        <button onClick={undo} disabled={!undoStack.current.length} className="ft-icon-btn disabled:opacity-30" title={t('applications.editor.undo')} aria-label={t('applications.editor.undo')} data-testid="app-undo">
          <Undo2 className="w-[16px] h-[16px]" />
        </button>
        <button onClick={redo} disabled={!redoStack.current.length} className="ft-icon-btn disabled:opacity-30" title={t('applications.editor.redo')} aria-label={t('applications.editor.redo')}>
          <Redo2 className="w-[16px] h-[16px]" />
        </button>
        <span className="text-[12px]" style={{ color: errors ? 'var(--ft-warn)' : 'var(--ft-ok)' }}>
          {errors ? t('applications.editor.issues', { count: errors }) : t('applications.editor.ready')}
        </span>
        <div className="ft-seg">
          <button onClick={() => setView('build')} className={`ft-seg-item ${view === 'build' ? 'is-active' : ''}`}>{t('applications.editor.build')}</button>
          <button onClick={() => setView('code')} className={`ft-seg-item ${view === 'code' ? 'is-active' : ''}`} data-testid="app-view-code">{t('applications.editor.code')}</button>
        </div>
        <button onClick={() => setRunOpen(o => !o)} className={`ft-btn ft-btn-ghost ${runOpen ? 'is-active' : ''}`} data-testid="app-open-run"><Play className="w-3.5 h-3.5" />{t('applications.editor.run')}</button>
        <button onClick={() => { void flush(); setExportOpen(true); }} className="ft-btn ft-btn-primary" data-testid="app-open-export"><Download className="w-3.5 h-3.5" />{t('applications.editor.export')}</button>
      </div>

      <div className="flex-1 min-h-0 flex flex-col">
        <div className={`min-h-0 grid grid-cols-[188px_minmax(0,1fr)_300px] ${runOpen ? 'flex-[1_1_58%]' : 'flex-1'}`}>
          {/* Bausteine */}
          <aside className="border-r overflow-y-auto px-2.5 py-3" style={{ borderColor: 'var(--ft-line)' }}>
            {PALETTE.map(g => (
              <div key={g.group} className="mb-3">
                <div className="ft-nav-group !px-1.5 !pt-0">{t(`applications.group.${g.group}`)}</div>
                {g.types.map(type => {
                  const Icon = NODE_ICON[type];
                  return (
                    <button key={type} type="button" draggable
                      onDragStart={e => { e.dataTransfer.setData(DND, type); e.dataTransfer.effectAllowed = 'move'; }}
                      onClick={() => addNode(type)}
                      title={t(`applications.nodeHint.${type.replace(".", "_")}`)}
                      data-testid={`app-palette-${type}`}
                      className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-[12.5px] text-gray-300 hover:bg-white/[0.06] hover:text-white text-left cursor-grab active:cursor-grabbing">
                      <Icon className="w-3.5 h-3.5 flex-none" style={{ color: GROUP_TINT[NODE_GROUP[type]] }} />
                      <span className="truncate">{t(`applications.node.${type.replace(".", "_")}`)}</span>
                    </button>
                  );
                })}
              </div>
            ))}
            <p className="text-[11px] text-gray-600 leading-snug px-1.5">{t('applications.editor.paletteHint')}</p>
          </aside>

          {/* Flaeche oder Code */}
          <div className="relative min-h-0 min-w-0">
            {view === 'code' ? <CodeView doc={doc} /> : (
              <ReactFlow
                nodes={rfNodes}
                edges={rfEdges}
                nodeTypes={nodeTypes}
                onNodesChange={onNodesChange}
                onEdgesChange={onEdgesChange}
                onConnect={onConnect}
                onPaneClick={() => setSelectedId(null)}
                onDragOver={e => { e.preventDefault(); e.dataTransfer.dropEffect = 'move'; }}
                onDrop={e => {
                  e.preventDefault();
                  const type = e.dataTransfer.getData(DND) as NodeType;
                  if (!type) return;
                  const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY });
                  addNode(type, { x: p.x - 110, y: p.y - 30 });
                }}
                deleteKeyCode={['Backspace', 'Delete']}
                proOptions={{ hideAttribution: true }}
                minZoom={0.3}
                maxZoom={1.6}
                className="ft-app-flow"
              >
                <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="var(--ft-line-strong)" />
                <Controls showInteractive={false} />
              </ReactFlow>
            )}
            {view === 'build' && doc.nodes.length === 0 && (
              <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                <p className="text-[13px] text-gray-500">{t('applications.editor.emptyCanvas')}</p>
              </div>
            )}
          </div>

          {/* Einstellungen */}
          <aside className="border-l overflow-y-auto" style={{ borderColor: 'var(--ft-line)' }}>
            <AppInspector doc={doc} node={selected} issues={issues} models={models} onChange={update} onDelete={deleteNode} />
          </aside>
        </div>

        {runOpen && (
          <div className="flex-[1_1_42%] min-h-[220px] border-t" style={{ borderColor: 'var(--ft-line-strong)' }}>
            <AppRunPanel
              doc={doc}
              issues={issues}
              runtime={runtime}
              onLive={setLive}
              onClose={() => { setRunOpen(false); setLive(null); }}
              onFinished={s => commit({ ...docRef.current, last_run: { at: Date.now(), items: s.done, errors: s.errors } })}
            />
          </div>
        )}
      </div>

      {exportOpen && <AppExportDialog doc={doc} issues={issues} onClose={() => setExportOpen(false)} />}
    </div>
  );
}

export default function AppEditor(props: { initial: AppDoc; onBack: () => void; onSaved: (doc: AppDoc) => void }) {
  return (
    <ReactFlowProvider>
      <EditorInner {...props} />
    </ReactFlowProvider>
  );
}
