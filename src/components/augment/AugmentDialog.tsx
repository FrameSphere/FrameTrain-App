// Augmentieren: abgewandelte Kopien von Bildern erzeugen.
//
// Derselbe Dialog fuer den Dataset Builder (Kopien als Samples im Projekt)
// und fuer fertige Datasets (neues Dataset, nur train bekommt Kopien). Die
// Vorschau rechnet mit der echten Engine im Backend, nicht mit CSS-Filtern —
// was hier zu sehen ist, landet so im Dataset.

import { useEffect, useMemo, useRef, useState } from 'react';
import { invoke, convertFileSrc } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { Loader2, RefreshCw, Images, Trash2, AlertTriangle, Info } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { useNotification } from '../../contexts/NotificationContext';
import ModalPortal from '../ui/ModalPortal';
import { CLASS_COLORS } from '../labGroundTruth';
import { useEscape } from '../studio/useEscape';
import {
  OPS, estimate, loadState, riskyOps, saveState, toRecipe, type AugOp, type RecipeState,
} from './augmentRecipe';

export interface PreviewBox { cls: number; x: number; y: number; w: number; h: number }
export interface PreviewItem { data_url: string; boxes: PreviewBox[]; ops: string[]; width: number; height: number }
interface SampleRef { image_path: string; boxes: PreviewBox[] }

export interface StudioAugmentReport {
  originals: number; created: number; removed: number; dropped_boxes: number;
  unreadable: number; identical: number; skipped_unlabeled: number;
  /** Mit Ausgleich: alle Klassen schon gleich gross, nichts erzeugt. */
  nothing_to_balance?: boolean;
  per_class: [string, number][]; total_copies: number;
}
export interface DatasetAugmentReport {
  dataset: { id: string; name: string };
  train_images: number; created: number; dropped_boxes: number; unreadable: number; identical?: number;
}
interface DatasetProbe {
  kind: 'boxes' | 'classes' | ''; train_images: number; total_images: number;
  samples: SampleRef[]; problem: string | null;
  /** mask, coco_voc, not_image, keypoints, no_images, not_split */
  problem_code?: string | null;
}

export type AugmentTarget =
  | { kind: 'studio'; projectId: string; projectName: string; task: string; classes: string[];
      /** Bestaetigte Originale. */ confirmed: number; augmented: number; selection: string[] }
  | { kind: 'dataset'; datasetId: string; datasetName: string };

const GROUPS: { key: 'geometry' | 'color' | 'quality' }[] = [{ key: 'geometry' }, { key: 'color' }, { key: 'quality' }];

function BoxedImage({ src, boxes, classes, label }: { src: string; boxes: PreviewBox[]; classes?: string[]; label?: string }) {
  return (
    <figure className="min-w-0">
      <div className="relative rounded-lg overflow-hidden border border-white/10 bg-white/[0.03] aspect-[4/3] flex items-center justify-center">
        <div className="relative max-w-full max-h-full">
          <img src={src} alt="" className="block max-w-full max-h-[150px] object-contain" />
          {boxes.map((b, i) => (
            <div key={i} className="absolute border-2 rounded-[2px] pointer-events-none"
              style={{
                left: `${(b.x - b.w / 2) * 100}%`, top: `${(b.y - b.h / 2) * 100}%`,
                width: `${b.w * 100}%`, height: `${b.h * 100}%`,
                // Gleiche Farbe wie im Workbench: Position in der Klassenliste.
                borderColor: CLASS_COLORS[b.cls % CLASS_COLORS.length],
              }}
              title={classes?.[b.cls] ?? `#${b.cls}`} />
          ))}
        </div>
      </div>
      {label !== undefined && <figcaption className="text-[11px] text-gray-500 mt-1 truncate" title={label}>{label}</figcaption>}
    </figure>
  );
}

export default function AugmentDialog({ target, onClose, onDone }: {
  target: AugmentTarget;
  onClose: () => void;
  /** Nach einem Lauf oder nach dem Entfernen von Kopien. */
  onDone: () => void;
}) {
  const { t } = useLanguage();
  const { success, error, warning } = useNotification();
  const [state, setState] = useState<RecipeState>(() => loadState());
  const [copies, setCopies] = useState(3);
  const [balance, setBalance] = useState(false);
  const [onlySelection, setOnlySelection] = useState(target.kind === 'studio' && target.selection.length > 0);
  const [name, setName] = useState(target.kind === 'dataset' ? `${target.datasetName} (${t('augment.suffix')})` : '');
  const [samples, setSamples] = useState<SampleRef[]>([]);
  const [probe, setProbe] = useState<DatasetProbe | null>(null);
  const [loadingSamples, setLoadingSamples] = useState(true);
  const [sampleIdx, setSampleIdx] = useState(0);
  const [seed, setSeed] = useState(1);
  const [preview, setPreview] = useState<PreviewItem[] | null>(null);
  const [previewErr, setPreviewErr] = useState<string | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [running, setRunning] = useState<{ done: number; total: number } | null>(null);
  const [studioReport, setStudioReport] = useState<StudioAugmentReport | null>(null);
  const [datasetReport, setDatasetReport] = useState<DatasetAugmentReport | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const recipe = useMemo(() => toRecipe(state), [state]);
  const leer = state.on.length === 0;
  const busy = running !== null;
  useEscape(onClose, !busy);
  useEffect(() => { saveState(state); }, [state]);

  // Bilder fuer die Vorschau holen.
  useEffect(() => {
    let weg = false;
    (async () => {
      try {
        if (target.kind === 'studio') {
          const page = await invoke<{ items: { id: string; abs_path: string; mime: string; ann: { boxes: PreviewBox[] } }[] }>(
            'studio_list_samples', { projectId: target.projectId, status: 'confirmed', offset: 0, limit: 200 });
          const bilder = page.items.filter(s => s.mime.startsWith('image/'));
          const gewaehlt = new Set(target.selection);
          bilder.sort((a, b) => Number(gewaehlt.has(b.id)) - Number(gewaehlt.has(a.id)));
          if (!weg) setSamples(bilder.slice(0, 12).map(s => ({ image_path: s.abs_path, boxes: s.ann.boxes ?? [] })));
        } else {
          const p = await invoke<DatasetProbe>('dataset_augment_probe', { datasetId: target.datasetId });
          if (!weg) { setProbe(p); setSamples(p.samples); }
        }
      } catch (e) {
        if (!weg) setPreviewErr(String(e));
      } finally {
        if (!weg) setLoadingSamples(false);
      }
    })();
    return () => { weg = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Vorschau neu rechnen, wenn sich Rezept, Bild oder Seed aendern — kurz
  // verzoegert, damit ein gezogener Regler nicht fuer jeden Zwischenwert rechnet.
  const sample = samples.length ? samples[sampleIdx % samples.length] : null;
  const lauf = useRef(0);
  useEffect(() => {
    if (!sample || leer) { setPreview(null); return; }
    const nr = ++lauf.current;
    setPreviewBusy(true);
    const timer = setTimeout(async () => {
      try {
        const items = await invoke<PreviewItem[]>('augment_preview', {
          imagePath: sample.image_path, boxes: sample.boxes, recipe, count: 4, seed,
        });
        if (nr === lauf.current) { setPreview(items); setPreviewErr(null); }
      } catch (e) {
        if (nr === lauf.current) { setPreview(null); setPreviewErr(String(e)); }
      } finally {
        if (nr === lauf.current) setPreviewBusy(false);
      }
    }, 250);
    return () => clearTimeout(timer);
  }, [sample, recipe, seed, leer]);

  const toggle = (k: AugOp) => setState(s => ({
    ...s, on: s.on.includes(k) ? s.on.filter(x => x !== k) : [...s.on, k],
  }));
  const setStrength = (k: AugOp, v: number) => setState(s => ({ ...s, strength: { ...s.strength, [k]: v } }));

  const basis = target.kind === 'studio'
    ? (onlySelection ? target.selection.length : target.confirmed)
    : (probe?.train_images ?? 0);
  const neu = estimate(basis, copies);
  const problem = target.kind === 'dataset' && probe?.problem
    ? (probe.problem_code ? t(`augment.problem_${probe.problem_code}`) : probe.problem)
    : null;
  const classes = target.kind === 'studio' ? target.classes : undefined;
  const risky = riskyOps(state);

  const run = async () => {
    setRunning({ done: 0, total: 0 });
    const un = await listen<{ scope: string; id: string; done: number; total: number }>('augment-progress', ev => {
      const p = ev.payload;
      if (p.scope !== target.kind) return;
      if (target.kind === 'studio' && p.id !== target.projectId) return;
      setRunning({ done: p.done, total: p.total });
    });
    try {
      if (target.kind === 'studio') {
        const r = await invoke<StudioAugmentReport>('studio_augment', {
          projectId: target.projectId, recipe, copies, balance,
          sampleIds: onlySelection ? target.selection : null, includeSuggested: false, replace: true, seed,
        });
        if (r.nothing_to_balance) {
          warning(t('augment.nothingToBalanceTitle'), t('augment.nothingToBalance'));
          return;
        }
        setStudioReport(r);
        success(t('augment.doneTitle'), t('augment.studioDone', { created: r.created, originals: r.originals }));
      } else {
        const r = await invoke<DatasetAugmentReport>('dataset_augment', {
          datasetId: target.datasetId, recipe, copies, name: name.trim() || null, seed,
        });
        setDatasetReport(r);
        success(t('augment.doneTitle'), t('augment.datasetDone', { created: r.created, name: r.dataset.name }));
      }
      onDone();
    } catch (e) {
      error(t('augment.errorTitle'), String(e));
    } finally {
      un();
      setRunning(null);
    }
  };

  const clearCopies = async () => {
    if (target.kind !== 'studio') return;
    setRunning({ done: 0, total: 0 });
    try {
      const n = await invoke<number>('studio_augment_clear', { projectId: target.projectId, sampleIds: null });
      success(t('augment.clearedTitle'), t('augment.clearedDetail', { count: n }));
      onDone();
      onClose();
    } catch (e) {
      error(t('augment.errorTitle'), String(e));
    } finally {
      setRunning(null);
      setConfirmClear(false);
    }
  };

  const fertig = studioReport ?? datasetReport;

  return (
    <ModalPortal><div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-6"
      onClick={busy ? undefined : onClose}>
      <div role="dialog" aria-label={t('augment.title')}
        className="w-full max-w-4xl rounded-2xl border border-white/10 bg-[#101218] p-6 space-y-4 max-h-[90vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-4">
          <div className="min-w-0">
            <h3 className="text-white font-semibold">{t('augment.title')}</h3>
            <p className="text-gray-500 text-xs mt-1">
              {target.kind === 'studio' ? t('augment.subtitleStudio') : t('augment.subtitleDataset')}
            </p>
          </div>
          <span className="text-gray-500 text-xs truncate max-w-[40%]" title={target.kind === 'studio' ? target.projectName : target.datasetName}>
            {target.kind === 'studio' ? target.projectName : target.datasetName}
          </span>
        </div>

        {problem ? (
          <p className="text-amber-300/90 text-sm flex items-start gap-2 rounded-lg border border-amber-500/20 bg-amber-500/5 p-3">
            <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" /> {problem}
          </p>
        ) : fertig ? (
          <div className="space-y-2 text-sm">
            {studioReport && (
              <>
                <p className="text-emerald-300/90">{t('augment.studioDone', { created: studioReport.created, originals: studioReport.originals })}</p>
                <p className="text-gray-400 text-xs">{t('augment.studioTotal', { count: studioReport.total_copies })}</p>
                {studioReport.removed > 0 && <p className="text-gray-500 text-xs">{t('augment.replaced', { count: studioReport.removed })}</p>}
                {studioReport.per_class.length > 0 && (
                  <p className="text-gray-500 text-xs">{studioReport.per_class.map(([k, n]) => `${k}: +${n}`).join(' · ')}</p>
                )}
              </>
            )}
            {datasetReport && (
              <>
                <p className="text-emerald-300/90">{t('augment.datasetDone', { created: datasetReport.created, name: datasetReport.dataset.name })}</p>
                <p className="text-gray-400 text-xs">{t('augment.datasetDetail', { train: datasetReport.train_images })}</p>
              </>
            )}
            {(fertig.dropped_boxes > 0) && <p className="text-gray-500 text-xs">{t('augment.droppedBoxes', { count: fertig.dropped_boxes })}</p>}
            {(fertig.unreadable > 0) && <p className="text-amber-300/80 text-xs">{t('augment.unreadable', { count: fertig.unreadable })}</p>}
            {(fertig.identical ?? 0) > 0 && <p className="text-amber-300/80 text-xs">{t('augment.identical', { count: fertig.identical ?? 0 })}</p>}
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] gap-5">
            {/* Abwandlungen */}
            <div className="space-y-4">
              {GROUPS.map(g => (
                <div key={g.key} className="space-y-1.5">
                  <p className="text-gray-500 text-[11px] uppercase tracking-wide">{t(`augment.group_${g.key}`)}</p>
                  {OPS.filter(o => o.group === g.key).map(o => {
                    const an = state.on.includes(o.key);
                    const v = state.strength[o.key] ?? o.range?.def ?? 0;
                    return (
                      <div key={o.key} className="flex items-center gap-2 text-sm">
                        <label className="flex items-center gap-2 cursor-pointer min-w-0 flex-1">
                          <input type="checkbox" checked={an} onChange={() => toggle(o.key)} disabled={busy} />
                          <span className={an ? 'text-gray-200' : 'text-gray-500'}>{t(`augment.op_${o.key}`)}</span>
                        </label>
                        {o.range && (
                          <>
                            <input type="range" min={o.range.step} max={o.range.max} step={o.range.step} value={v}
                              disabled={!an || busy} aria-label={t(`augment.op_${o.key}`)}
                              onChange={e => setStrength(o.key, Number(e.target.value))}
                              className="w-24 disabled:opacity-30" />
                            <span className={`w-16 text-right text-xs tabular-nums ${an ? 'text-gray-300' : 'text-gray-600'}`}>{o.range.show(v)}</span>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              ))}
              {risky.length > 0 && (
                <p className="text-gray-500 text-[11px] flex items-start gap-1.5">
                  <Info className="w-3 h-3 flex-shrink-0 mt-0.5" /> {t('augment.riskHint')}
                </p>
              )}
            </div>

            {/* Vorschau */}
            <div className="space-y-2 min-w-0">
              <div className="flex items-center justify-between">
                <p className="text-gray-500 text-[11px] uppercase tracking-wide">{t('augment.preview')}</p>
                <button onClick={() => { setSampleIdx(i => i + 1); setSeed(s => s + 1); }}
                  disabled={samples.length === 0 || busy}
                  className="px-2 py-1 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-[11px] inline-flex items-center gap-1 disabled:opacity-40">
                  <RefreshCw className={`w-3 h-3 ${previewBusy ? 'animate-spin' : ''}`} /> {t('augment.otherExamples')}
                </button>
              </div>
              {loadingSamples ? (
                <p className="text-gray-500 text-xs inline-flex items-center gap-2"><Loader2 className="w-4 h-4 animate-spin" /> {t('augment.loading')}</p>
              ) : !sample ? (
                <p className="text-gray-500 text-xs">{previewErr ?? t('augment.noSamples')}</p>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  <BoxedImage src={convertFileSrc(sample.image_path)} boxes={sample.boxes} classes={classes} label={t('augment.original')} />
                  {leer ? (
                    <p className="text-gray-500 text-xs col-span-2 self-center">{t('augment.pickOne')}</p>
                  ) : preview ? preview.map((p, i) => (
                    <BoxedImage key={i} src={p.data_url} boxes={p.boxes} classes={classes} label={p.ops.join(' · ')} />
                  )) : previewErr ? (
                    <p className="text-red-300/80 text-xs col-span-2">{previewErr}</p>
                  ) : (
                    <p className="text-gray-500 text-xs col-span-2 self-center inline-flex items-center gap-2"><Loader2 className="w-4 h-4 animate-spin" /></p>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {!problem && !fertig && (
          <div className="border-t border-white/10 pt-4 space-y-3">
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
              <label className="flex items-center gap-2 text-gray-300">
                {t('augment.copies')}
                <input type="range" min={1} max={10} step={1} value={copies} disabled={busy}
                  onChange={e => setCopies(Number(e.target.value))} className="w-28" aria-label={t('augment.copies')} />
                <span className="w-5 tabular-nums text-white">{copies}</span>
              </label>
              {target.kind === 'studio' && (
                <label className="flex items-center gap-2 text-gray-300 cursor-pointer" title={t('augment.balanceHint')}>
                  <input type="checkbox" checked={balance} onChange={e => setBalance(e.target.checked)} disabled={busy} />
                  {t('augment.balance')}
                </label>
              )}
              {target.kind === 'studio' && target.selection.length > 0 && (
                <label className="flex items-center gap-2 text-gray-300 cursor-pointer">
                  <input type="checkbox" checked={onlySelection} onChange={e => setOnlySelection(e.target.checked)} disabled={busy} />
                  {t('augment.onlySelection', { count: target.selection.length })}
                </label>
              )}
              {target.kind === 'dataset' && (
                <label className="flex items-center gap-2 text-gray-300 min-w-0 flex-1">
                  {t('augment.newName')}
                  <input value={name} onChange={e => setName(e.target.value)} disabled={busy}
                    className="flex-1 min-w-0 px-2 py-1 rounded-lg bg-white/5 border border-white/10 text-white text-sm" />
                </label>
              )}
            </div>
            <p className="text-gray-500 text-xs">
              {target.kind === 'studio'
                ? t(balance ? 'augment.estimateBalance' : 'augment.estimateStudio', { images: basis, count: neu })
                : t('augment.estimateDataset', { images: basis, count: neu })}
              {' '}{t(target.kind === 'studio' ? 'augment.trainOnlyStudio' : 'augment.trainOnlyDataset')}
            </p>
            {target.kind === 'studio' && target.augmented > 0 && (
              <p className="text-gray-500 text-xs">{t('augment.existing', { count: target.augmented })}</p>
            )}
          </div>
        )}

        <div className="flex flex-wrap gap-2">
          {target.kind === 'studio' && target.augmented > 0 && !fertig && (
            confirmClear ? (
              <button onClick={() => void clearCopies()} disabled={busy}
                className="py-2.5 px-4 rounded-xl bg-red-500/15 hover:bg-red-500/25 border border-red-500/30 text-red-200 text-sm inline-flex items-center gap-2 disabled:opacity-40">
                <Trash2 className="w-4 h-4" /> {t('augment.clearConfirm', { count: target.augmented })}
              </button>
            ) : (
              <button onClick={() => setConfirmClear(true)} disabled={busy}
                className="py-2.5 px-4 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-sm inline-flex items-center gap-2 disabled:opacity-40">
                <Trash2 className="w-4 h-4" /> {t('augment.clear')}
              </button>
            )
          )}
          <div className="flex-1" />
          <button onClick={onClose} disabled={busy}
            className="py-2.5 px-5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-white text-sm disabled:opacity-40">
            {fertig || problem ? t('augment.close') : t('augment.cancel')}
          </button>
          {!fertig && !problem && (
            <button onClick={() => void run()} disabled={busy || leer || basis === 0 || loadingSamples}
              className="py-2.5 px-5 rounded-xl bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-200 text-sm inline-flex items-center gap-2 disabled:opacity-40">
              {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Images className="w-4 h-4" />}
              {busy && running && running.total > 0
                ? t('augment.progress', { done: running.done, total: running.total })
                : busy ? t('augment.working') : t('augment.run')}
            </button>
          )}
        </div>
      </div>
    </div></ModalPortal>
  );
}
