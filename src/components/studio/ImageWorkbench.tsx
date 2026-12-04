// Bild-Werkbank des Dataset Studio: Boxen setzen, bestaetigen, exportieren.
//
// Die Geometrie (Bildschirmpunkt -> Bildpunkt, Box aus zwei Punkten) kommt aus
// labCorrection.ts, die Klassenfarben aus labGroundTruth.ts — beides ist im
// Labor bereits im Einsatz. Neu ist hier nur der Editor drumherum.
//
// Bedienung ist auf Tastatur ausgelegt: wer 1500 Bilder labelt, greift nicht
// 1500-mal zur Maus. Zahlen waehlen die Klasse, Enter bestaetigt und springt
// zum naechsten offenen Bild.

import { useState, useEffect, useRef, useCallback } from 'react';
import { invoke, convertFileSrc } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { open } from '@tauri-apps/plugin-dialog';
import {
  ArrowLeft, FolderOpen, Download, Loader2, Check, SkipForward,
  Trash2, Plus, AlertTriangle, ImageOff, Info, Wand2, ShieldQuestion, Copy, Undo2, Film, Database,
  ChevronDown, Globe, Tag, CopyPlus, ClipboardPaste, SquarePlus, Eye, EyeOff, ZoomOut, ListEnd, CopyCheck, Images,
} from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { useNotification } from '../../contexts/NotificationContext';
import { clientToImagePoint, boxFromPoints } from '../labCorrection';
import { classColor } from '../labGroundTruth';
import {
  toPixel, toNormalized, isUsable, hitTest, handleAt, resizeTo, movedBy,
  boxInDerMitte, resizedBy, duplicated, cycleSelection, nudgeStep,
  boxesToClipboardText, boxesFromClipboardText, type StudioBox,
  classLabel, summarize, nextOpenIndex,
  type PixelBox, type Handle,
} from './studioBoxes';
import { useStudioModels, StudioModelSelect } from './studioModels';
import { statsNachAenderung, balanceWarnungen } from './studioStats';
import type {
  StudioProject, StudioSample, SamplePage, ImportReport, StudioStats, SampleStatus,
  SampleFilter, ExportResult,
} from './studioTypes';
import NearDupDialog from './NearDupDialog';
import AugmentDialog from '../augment/AugmentDialog';
import ExportReportView from './ExportReportView';
import { BalanceHinweise } from './MediaWorkbench';
import ModelRunDialog, { type ModelWithVersionTree } from './ModelRunDialog';
import FetchDialog from './FetchDialog';
import DateiAblage, { type Ablage } from './DateiAblage';
import EditableName from './EditableName';
import AuswahlLeiste from './AuswahlLeiste';
import DatasetImportDialog from './DatasetImportDialog';
import type { DatasetImportReport } from './datasetImport';
import { filterListe, herkunftText, useMcpAbgleich, useMehrfachauswahl, useSichtbareAuswahl } from './werkbankHilfen';
import ModalPortal from '../ui/ModalPortal';
import RemoveSampleButton from './RemoveSampleButton';
import { useEscape } from './useEscape';
import { useContextMenuActions, type ContextMenuAction } from '../../ui/contextMenuRegistry';

const PAGE = 200;

type Drag =
  | { kind: 'draw'; from: { x: number; y: number }; to: { x: number; y: number } }
  | { kind: 'move'; idx: number; start: PixelBox; from: { x: number; y: number } }
  | { kind: 'resize'; idx: number; handle: Handle; start: PixelBox };

interface Props {
  project: StudioProject;
  onBack: () => void;
  onProjectChanged: (p: StudioProject) => void;
}

interface FolderInspection {
  images:           number;
  with_labels:      number;
  source_classes:   string[];
  max_class_id:     number | null;
  needs_class_list: boolean;
}

export default function ImageWorkbench({ project, onBack, onProjectChanged }: Props) {
  const { t, language } = useLanguage();
  const { success, error, warning, info } = useNotification();

  const [samples, setSamples]   = useState<StudioSample[]>([]);
  const [total, setTotal]       = useState(0);
  const [loading, setLoading]   = useState(true);
  const [index, setIndex]       = useState(0);
  const [filter, setFilter]     = useState<SampleFilter>('all');
  const [showNearDup, setShowNearDup] = useState(false);
  const [showAugment, setShowAugment] = useState(false);
  const [boxes, setBoxes]       = useState<PixelBox[]>([]);
  const [selected, setSelected] = useState(-1);
  const [activeClass, setActiveClass] = useState(0);
  // H blendet die Boxen aus, um zu sehen, was darunter liegt.
  const [boxenAus, setBoxenAus] = useState(false);
  // "Bild entfernen …" aus dem Rechtsklick-Menue schaltet den Knopf scharf,
  // statt selbst zu loeschen — der zweite Klick bleibt beim Nutzer.
  const [entfernenScharf, setEntfernenScharf] = useState(0);
  // Zuletzt kopierte Boxen, falls die System-Zwischenablage nicht erreichbar ist.
  const letzteKopie = useRef<StudioBox[]>([]);
  // Box unter dem Zeiger beim Rechtsklick — das Menue wird im selben Moment
  // gebaut, in dem die Auswahl gesetzt wird, und sieht den neuen State noch nicht.
  const rechtsklickBox = useRef(-1);
  const [drag, setDrag]         = useState<Drag | null>(null);
  const [stats, setStats]       = useState<StudioStats | null>(null);
  const [importing, setImporting] = useState<{ cur: number; total: number } | null>(null);
  const [newClass, setNewClass] = useState('');
  const [showExport, setShowExport] = useState(false);
  const [modelRun, setModelRun] = useState<'suggest' | 'review' | null>(null);
  const [importPlan, setImportPlan] = useState<{ path: string; inspection: FolderInspection } | null>(null);
  const [videoPath, setVideoPath] = useState<string | null>(null);
  const [showSource, setShowSource] = useState(false);
  const [showFetch, setShowFetch] = useState(false);
  const [showDataset, setShowDataset] = useState(false);
  // Die Tastaturhilfe hat man nach dem zweiten Bild verinnerlicht; zugeklappt
  // bleibt die Spalte kurz genug, dass die Seite gar nicht erst scrollt.
  const [showKeys, setShowKeys] = useState(false);
  const [running, setRunning] = useState<{ cur: number; total: number } | null>(null);

  const [zoom, setZoom] = useState(1);
  const imgRef    = useRef<HTMLImageElement>(null);
  const saveTimer = useRef<number | null>(null);
  /// Boxen-Staende dieses Bildes, juengster zuletzt. Wird beim Bildwechsel geleert.
  const undoStack = useRef<PixelBox[][]>([]);

  const classes = project.classes;
  const current = samples[index];
  // Masse aus dem Dateikopf bekannt -> das Bild kann die Flaeche fuellen.
  const fuellt = zoom <= 1 && !!current && current.meta.w > 0 && current.meta.h > 0;
  const imgW    = current?.meta?.w ?? 0;
  const imgH    = current?.meta?.h ?? 0;

  // ── Laden ───────────────────────────────────────────────────────────────
  const loadSamples = useCallback(async (offset: number, replace: boolean) => {
    const page = await invoke<SamplePage>('studio_list_samples', {
      projectId: project.id, status: filter, offset, limit: PAGE,
    });
    setTotal(page.total);
    setSamples(prev => (replace ? page.items : [...prev, ...page.items]));
  }, [project.id, filter]);

  const loadStats = useCallback(async () => {
    try { setStats(await invoke<StudioStats>('studio_stats', { projectId: project.id })); }
    catch { /* Zahlen sind Beiwerk, kein Grund die Werkbank zu blockieren */ }
  }, [project.id]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setIndex(0);
    loadSamples(0, true)
      .catch(err => { if (active) error(t('studio.notifications.loadError'), String(err)); })
      .finally(() => { if (active) setLoading(false); });
    void loadStats();
    return () => { active = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loadSamples, loadStats]);

  // Nachladen, bevor das Ende der geladenen Seite erreicht ist.
  useEffect(() => {
    if (samples.length >= total) return;
    if (index < samples.length - 20) return;
    void loadSamples(samples.length, false).catch(() => { /* still */ });
  }, [index, samples.length, total, loadSamples]);

  // Beim Bildwechsel die gespeicherten Boxen in Bildpixel umrechnen.
  //
  // Waehrend des Renderns, nicht in einem Effekt: ein Effekt laeuft erst nach
  // dem Zeichnen, und in diesem Fenster war `boxes` noch leer. Wer Enter
  // gedrueckt haelt, um durch die Bilder zu rauschen, konnte genau dort landen
  // und ein Bild mit leeren Boxen bestaetigen — die Labels waeren weg gewesen.
  //
  // Nur beim echten Wechsel: nach jedem Speichern kommt dasselbe Sample als
  // neues Objekt zurueck. Wuerde hier auch dann zurueckgesetzt, verliert die
  // gerade gezeichnete Box 400 ms spaeter ihre Auswahl — und die Klassentaste
  // greift ins Leere.
  // Was gezeigt wird, haengt an Sample *und* Ladestand. Die ID allein reicht
  // nicht: nach einem Modelllauf oder Import kommt dasselbe Sample mit neuen
  // Boxen oder Labels zurueck. Wurde vorher nur zurueckgesetzt und dann
  // geladen, rendert React dazwischen mit den alten Daten, merkt sich die ID —
  // und uebernimmt die neuen nie. Ein Enter bestaetigte dann leere Boxen und
  // loeschte den Vorschlag. Der Zaehler steigt erst, wenn die Daten da sind.
  const [ladeStand, setLadeStand] = useState(0);
  const shownKey = current ? `${current.id}#${ladeStand}` : null;
  const [shownId, setShownId] = useState<string | null>(null);
  if (!current && shownId !== null) {
    setShownId(null);
    setBoxes([]);
    setSelected(-1);
  }
  if (current && shownId !== shownKey) {
    setShownId(shownKey);
    setBoxes(current.ann.boxes.map(b => toPixel(b, current.meta.w, current.meta.h)));
    setSelected(-1);
    setDrag(null);
    undoStack.current = [];
  }

  // ── Speichern ───────────────────────────────────────────────────────────
  const persist = useCallback(async (status: SampleStatus, px: PixelBox[], sample: StudioSample) => {
    const norm = px.map(b => toNormalized(b, sample.meta.w, sample.meta.h)).filter(isUsable);
    try {
      await invoke('studio_set_annotation', {
        projectId: project.id, sampleId: sample.id, boxes: norm, status,
      });
      // Alle Zahlen nachfuehren, nicht nur den Status — sonst stand "Boxen 0"
      // neben einem Bild mit Box, bis man das Projekt neu oeffnete.
      setStats(prev => prev ? statsNachAenderung(prev, project.classes,
        { status: sample.status, boxes: sample.ann.boxes },
        { status, boxes: norm }, true) : prev);
      setSamples(prev => prev.map(s => s.id === sample.id
        ? { ...s, status, ann: { boxes: norm } } : s));
    } catch (err: unknown) {
      error(t('studio.notifications.saveError'), String(err));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, project.classes, t]);

  /** Jede Box-Aenderung landet verzoegert auf der Platte — kein Speichern-Knopf. */
  const commitBoxes = (next: PixelBox[], merken = true) => {
    // Fuer Rueckgaengig: der Stand vor dieser Aenderung.
    if (merken) undoStack.current.push(boxes);
    setBoxes(next);
    const sample = current;
    if (!sample) return;
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    saveTimer.current = window.setTimeout(() => { saveTimer.current = null; void persist(sample.status, next, sample); }, 400);
  };

  useEffect(() => () => { if (saveTimer.current) window.clearTimeout(saveTimer.current); }, []);

  const undo = () => {
    const vorher = undoStack.current.pop();
    if (!vorher) return;
    commitBoxes(vorher, false);
    setSelected(-1);
  };

  /// Boxen des vorigen Bildes uebernehmen.
  ///
  /// Bei aufeinanderfolgenden Aufnahmen steht fast dasselbe im Bild; eine
  /// verschobene Box ist schneller als eine neu gezogene.
  const copyFromPrevious = () => {
    const vorheriges = samples[index - 1];
    if (!vorheriges || !current || vorheriges.ann.boxes.length === 0) return;
    commitBoxes([
      ...boxes,
      ...vorheriges.ann.boxes.map(b => toPixel(b, current.meta.w, current.meta.h)),
    ]);
  };

  // ── Navigation ──────────────────────────────────────────────────────────
  // ── Entfernen ───────────────────────────────────────────────────────────
  const removeCurrent = async () => {
    if (!current) return;
    const warLetztes = index >= samples.length - 1;
    try {
      await invoke('studio_delete_samples', { projectId: project.id, sampleIds: [current.id] });
      // Das naechste Sample rueckt auf denselben Platz; nur am Ende der Liste
      // muss der Zeiger einen Schritt zurueck.
      if (warLetztes) setIndex(i => Math.max(0, i - 1));
      await loadSamples(0, true);
      setLadeStand(n => n + 1);
      await loadStats();
    } catch (err: unknown) {
      error(t('studio.remove.errorTitle'), String(err));
    }
  };

  const goTo = (i: number) => {
    if (samples.length === 0) return;
    setIndex(Math.min(Math.max(i, 0), samples.length - 1));
  };

  const advance = (statusOfCurrent: SampleStatus) => {
    const statuses = samples.map((s, i) => (i === index ? statusOfCurrent : s.status));
    const next = nextOpenIndex(statuses, index);
    goTo(next >= 0 ? next : index + 1);
  };

  const confirmAndNext = async () => {
    if (!current) return;
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    saveTimer.current = null;
    await persist('confirmed', boxes, current);
    advance('confirmed');
  };

  const skipAndNext = async () => {
    if (!current) return;
    if (saveTimer.current) window.clearTimeout(saveTimer.current);
    saveTimer.current = null;
    await persist('skipped', boxes, current);
    advance('skipped');
  };

  // ── Zeichnen ────────────────────────────────────────────────────────────
  const point = (e: React.PointerEvent) => {
    const el = imgRef.current;
    if (!el) return { x: 0, y: 0 };
    return clientToImagePoint(el.getBoundingClientRect(), imgW, imgH, e.clientX, e.clientY);
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (!current || imgW <= 0 || classes.length === 0) return;
    e.preventDefault();
    (e.target as Element).setPointerCapture?.(e.pointerId);
    const p = point(e);
    const tol = Math.max(6, Math.min(imgW, imgH) * 0.02);
    if (selected >= 0 && boxes[selected]) {
      const h = handleAt(boxes[selected], p.x, p.y, tol);
      if (h) { setDrag({ kind: 'resize', idx: selected, handle: h, start: boxes[selected] }); return; }
    }
    const hit = hitTest(boxes, p.x, p.y);
    if (hit >= 0) {
      setSelected(hit);
      setActiveClass(boxes[hit].cls);
      setDrag({ kind: 'move', idx: hit, start: boxes[hit], from: p });
      return;
    }
    setSelected(-1);
    setDrag({ kind: 'draw', from: p, to: p });
  };

  const onPointerMove = (e: React.PointerEvent) => {
    if (!drag) return;
    const p = point(e);
    if (drag.kind === 'draw') { setDrag({ ...drag, to: p }); return; }
    if (drag.kind === 'move') {
      setBoxes(prev => prev.map((b, i) => i === drag.idx
        ? movedBy(drag.start, p.x - drag.from.x, p.y - drag.from.y, imgW, imgH) : b));
      return;
    }
    setBoxes(prev => prev.map((b, i) => i === drag.idx
      ? resizeTo(drag.start, drag.handle, p.x, p.y) : b));
  };

  const onPointerUp = () => {
    if (!drag) return;
    if (drag.kind === 'draw') {
      const r = boxFromPoints(drag.from, drag.to, '');
      const px: PixelBox = { cls: activeClass, x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2 };
      // Ein Klick ohne Ziehen ist kein Rechteck, sondern ein Fehlklick.
      if (isUsable(toNormalized(px, imgW, imgH))) {
        commitBoxes([...boxes, px]);
        setSelected(boxes.length);
      }
    } else {
      // Nur speichern, wenn sich wirklich etwas bewegt hat. Ein blosser Klick
      // auf eine Box, um sie auszuwaehlen, legte sonst einen Undo-Schritt an
      // und schrieb eine unveraenderte Box auf die Platte.
      const jetzt = boxes[drag.idx];
      const bewegt = jetzt && (jetzt.x1 !== drag.start.x1 || jetzt.y1 !== drag.start.y1
        || jetzt.x2 !== drag.start.x2 || jetzt.y2 !== drag.start.y2);
      if (bewegt) commitBoxes(boxes);
    }
    setDrag(null);
  };

  // ── Boxen per Tastatur und Menue ────────────────────────────────────────
  const setBoxClass = (i: number, cls: number) => {
    setActiveClass(cls);
    if (i >= 0 && i < boxes.length) commitBoxes(boxes.map((b, k) => (k === i ? { ...b, cls } : b)));
  };

  const deleteBox = (i: number) => {
    if (i < 0 || i >= boxes.length) return;
    commitBoxes(boxes.filter((_, k) => k !== i));
    setSelected(-1);
  };

  const newBoxInCenter = () => {
    if (!current || imgW <= 0 || classes.length === 0) return;
    commitBoxes([...boxes, boxInDerMitte(Math.min(activeClass, classes.length - 1), imgW, imgH)]);
    setSelected(boxes.length);
  };

  const duplicateBox = (i: number) => {
    if (i < 0 || i >= boxes.length) return;
    commitBoxes([...boxes, duplicated(boxes[i], imgW, imgH)]);
    setSelected(boxes.length);
  };

  /** Pfeile bewegen die ausgewaehlte Box, mit ⌥ aendern sie ihre Groesse. */
  const nudgeSelected = (key: string, weit: boolean, groesse: boolean) => {
    const b = boxes[selected];
    if (!b) return;
    const d = nudgeStep(imgW, imgH, weit);
    const rechts = key === 'ArrowRight' ? 1 : key === 'ArrowLeft' ? -1 : 0;
    const runter = key === 'ArrowDown' ? 1 : key === 'ArrowUp' ? -1 : 0;
    const neu = groesse
      // ⌥→ breiter, ⌥← schmaler, ⌥↑ hoeher, ⌥↓ flacher
      ? resizedBy(b, rechts * d * 2, -runter * d * 2, imgW, imgH)
      : movedBy(b, rechts * d, runter * d, imgW, imgH);
    commitBoxes(boxes.map((x, k) => (k === selected ? neu : x)));
  };

  /** ⌘C: die ausgewaehlte Box oder, ohne Auswahl, alle Boxen des Bildes. */
  const copyBoxes = async (i: number) => {
    if (!current || boxes.length === 0) return;
    const quelle = i >= 0 && i < boxes.length ? [boxes[i]] : boxes;
    const norm = quelle.map(b => toNormalized(b, imgW, imgH)).filter(isUsable);
    letzteKopie.current = norm;
    try { await navigator.clipboard.writeText(boxesToClipboardText(norm)); }
    catch { /* dann bleibt die interne Kopie */ }
    info(t('studio.keys.copiedTitle'), t('studio.keys.copiedDetail', { count: norm.length }));
  };

  const pasteBoxes = (liste: StudioBox[]) => {
    if (!current || imgW <= 0 || liste.length === 0) return;
    const px = liste.map(b => toPixel(
      { ...b, cls: b.cls < classes.length ? b.cls : Math.min(activeClass, classes.length - 1) },
      imgW, imgH));
    commitBoxes([...boxes, ...px]);
    setSelected(boxes.length);
  };
  // Der Einfuege-Handler lebt in einem Effekt ohne diese Abhaengigkeiten.
  const pasteBoxesRef = useRef(pasteBoxes);
  pasteBoxesRef.current = pasteBoxes;

  const goToNextOpen = () => {
    const next = nextOpenIndex(samples.map(x => x.status), index);
    if (next >= 0) goTo(next);
  };

  const dialogOffen = !!(showExport || modelRun || importPlan || showSource || videoPath || showFetch || showNearDup || showDataset);

  // ── Rechtsklick-Menue ───────────────────────────────────────────────────
  //
  // Dieselben Handgriffe wie auf der Tastatur, mit dem Kuerzel daneben — wer
  // klickt, lernt dabei die Tasten. Auf einer Box geht es um diese Box,
  // sonst um das Bild und das Projekt.
  useContextMenuActions(({ target }) => {
    if (dialogOffen) return [];
    const aufBild = !!target?.closest('[data-studio-canvas]');
    const box = aufBild ? rechtsklickBox.current : selected;
    const gBox = t('studio.menu.box');
    const gBild = t('studio.menu.image');
    const gProjekt = t('studio.menu.project');
    const aktionen: ContextMenuAction[] = [];

    if (current && box >= 0 && box < boxes.length) {
      aktionen.push(
        {
          id: 'st-box-class', group: gBox, label: t('studio.menu.boxClass'), icon: Tag, onSelect: () => {},
          submenu: classes.map((name, i) => ({
            id: `st-box-class-${i}`, label: name, shortcut: i < 9 ? String(i + 1) : undefined,
            disabled: boxes[box]?.cls === i,
            onSelect: () => setBoxClass(box, i),
          })),
        },
        { id: 'st-box-dup', group: gBox, label: t('studio.menu.duplicate'), icon: CopyPlus, shortcut: '⌘D',
          onSelect: () => duplicateBox(box) },
        { id: 'st-box-copy', group: gBox, label: t('studio.menu.copyBox'), icon: Copy, shortcut: '⌘C',
          onSelect: () => { void copyBoxes(box); } },
        { id: 'st-box-del', group: gBox, label: t('studio.menu.deleteBox'), icon: Trash2, shortcut: '⌫',
          danger: true, onSelect: () => deleteBox(box) },
      );
    }
    if (current) {
      aktionen.push(
        { id: 'st-img-confirm', group: gBild, label: t('studio.menu.confirmNext'), icon: Check, shortcut: '↵',
          onSelect: () => { void confirmAndNext(); } },
        { id: 'st-img-skip', group: gBild, label: t('studio.workbench.skip'), icon: SkipForward, shortcut: 'S',
          onSelect: () => { void skipAndNext(); } },
        { id: 'st-img-next', group: gBild, label: t('studio.menu.nextOpen'), icon: ListEnd, shortcut: 'N',
          onSelect: goToNextOpen },
        { id: 'st-img-new', group: gBild, label: t('studio.menu.newBox'), icon: SquarePlus, shortcut: 'B',
          disabled: classes.length === 0, onSelect: newBoxInCenter },
        { id: 'st-img-prev', group: gBild, label: t('studio.workbench.copyPrevious'), icon: Copy, shortcut: 'V',
          disabled: index === 0 || !samples[index - 1]?.ann.boxes.length, onSelect: copyFromPrevious },
        { id: 'st-img-paste', group: gBild, label: t('studio.menu.pasteBoxes'), icon: ClipboardPaste, shortcut: '⌘V',
          disabled: letzteKopie.current.length === 0,
          onSelect: () => pasteBoxes(letzteKopie.current) },
        { id: 'st-img-hide', group: gBild,
          label: boxenAus ? t('studio.menu.showBoxes') : t('studio.menu.hideBoxes'),
          icon: boxenAus ? Eye : EyeOff, shortcut: 'H', onSelect: () => setBoxenAus(v => !v) },
        { id: 'st-img-zoom', group: gBild, label: t('studio.menu.resetZoom'), icon: ZoomOut, shortcut: '0',
          disabled: zoom === 1, onSelect: () => setZoom(1) },
        { id: 'st-img-remove', group: gBild, label: t('studio.menu.removeImage'), icon: Trash2, danger: true,
          onSelect: () => setEntfernenScharf(n => n + 1) },
      );
    }
    aktionen.push(
      { id: 'st-prj-source', group: gProjekt, label: t('studio.menu.getImages'), icon: FolderOpen,
        disabled: !!importing, onSelect: () => setShowSource(true) },
      { id: 'st-prj-suggest', group: gProjekt, label: t('studio.menu.suggest'), icon: Wand2,
        disabled: !!running || total === 0, onSelect: () => setModelRun('suggest') },
      { id: 'st-prj-review', group: gProjekt, label: t('studio.menu.review'), icon: ShieldQuestion,
        disabled: !!running || confirmed === 0, onSelect: () => setModelRun('review') },
      { id: 'st-prj-neardup', group: gProjekt, label: t('studio.menu.nearDup'), icon: CopyCheck,
        disabled: total < 2, onSelect: () => setShowNearDup(true) },
      { id: 'st-prj-augment', group: gProjekt, label: t('augment.button'), icon: Images,
        disabled: confirmed === 0, onSelect: () => setShowAugment(true) },
      { id: 'st-prj-export', group: gProjekt, label: t('studio.menu.export'), icon: Download,
        disabled: confirmed === 0, onSelect: () => setShowExport(true) },
    );
    return aktionen;
  });

  // ── Tastatur ────────────────────────────────────────────────────────────
  // Ein einziger Listener, der immer den Handler des aktuellen Renderdurchgangs
  // ruft. Vorher wurde der Handler per useEffect neu angemeldet — das laeuft
  // erst nach dem Zeichnen, und ein Tastendruck direkt danach erreichte noch
  // den alten Handler, der das gerade geladene Sample nicht kannte.
  const tastenRef = useRef<(e: KeyboardEvent) => void>(() => {});
  tastenRef.current = (e: KeyboardEvent) => {
    const el = e.target as HTMLElement | null;
    if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return;
    if (!current || dialogOffen) return;

    const mod = e.metaKey || e.ctrlKey;
    const taste = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    // Mit ⌘ gelten nur die ausdruecklichen Kuerzel. Alles andere geht an das
    // System — frueher fing "V" auch ⌘V ab und das Einfuegen eines Bildes
    // aus der Zwischenablage kam nie an.
    if (mod) {
      if (taste === 'z') { e.preventDefault(); undo(); }
      else if (taste === 'd' && selected >= 0) { e.preventDefault(); duplicateBox(selected); }
      else if (taste === 'c' && boxes.length > 0 && !window.getSelection()?.toString()) {
        e.preventDefault(); void copyBoxes(selected);
      }
      return;
    }
    if (e.key === 'Tab') {
      e.preventDefault();
      setSelected(cycleSelection(boxes.length, selected, e.shiftKey ? -1 : 1));
      return;
    }
    // Mit ausgewaehlter Box bewegen die Pfeile die Box; ohne blaettern sie.
    if (selected >= 0 && e.key.startsWith('Arrow')) {
      e.preventDefault(); nudgeSelected(e.key, e.shiftKey, e.altKey); return;
    }
    if (taste === 'b') { e.preventDefault(); newBoxInCenter(); return; }
    if (taste === 'h') { e.preventDefault(); setBoxenAus(v => !v); return; }
    if (taste === 'n') { e.preventDefault(); goToNextOpen(); return; }

    if (e.key >= '1' && e.key <= '9') {
      const cls = Number(e.key) - 1;
      if (cls >= classes.length) return;
      e.preventDefault();
      setActiveClass(cls);
      if (selected >= 0) commitBoxes(boxes.map((b, i) => (i === selected ? { ...b, cls } : b)));
      return;
    }
    if (taste === 'v') { e.preventDefault(); copyFromPrevious(); return; }
    if (e.key === '+' || e.key === '=') { e.preventDefault(); setZoom(z => Math.min(z * 1.5, 6)); return; }
    if (e.key === '-') { e.preventDefault(); setZoom(z => Math.max(z / 1.5, 1)); return; }
    if (e.key === '0') { e.preventDefault(); setZoom(1); return; }
    if (e.key === 'Enter')  { e.preventDefault(); void confirmAndNext(); return; }
    if (taste === 's') { e.preventDefault(); void skipAndNext(); return; }
    if (e.key === 'Escape') { setSelected(-1); return; }
    if (e.key === 'ArrowRight') { e.preventDefault(); goTo(index + 1); return; }
    if (e.key === 'ArrowLeft')  { e.preventDefault(); goTo(index - 1); return; }
    // Auf Mac schickt die Entf-Taste 'Backspace'. Ist eine Box ausgewaehlt,
    // ist Loeschen gemeint; sonst der Schritt zurueck.
    if (e.key === 'Backspace' || e.key === 'Delete') {
      e.preventDefault();
      if (selected >= 0) {
        commitBoxes(boxes.filter((_, i) => i !== selected));
        setSelected(-1);
      } else {
        goTo(index - 1);
      }
    }
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => tastenRef.current(e);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // ── Import ──────────────────────────────────────────────────────────────
  useEffect(() => {
    const un = listen<{ project_id: string; current: number; total: number; done?: boolean }>(
      'studio-import-progress', ev => {
        if (ev.payload.project_id !== project.id) return;
        setImporting(ev.payload.done ? null : { cur: ev.payload.current, total: ev.payload.total });
      });
    return () => { void un.then(f => f()); };
  }, [project.id]);

  /// Von der Platte neu einlesen und den gezeigten Bildzustand erzwingen.
  const reloadFromDisk = useCallback(async () => {
    await loadSamples(0, true);
    setLadeStand(n => n + 1);
    await loadStats();
  }, [loadSamples, loadStats]);

  /// Ein Pfad, egal ob selbst gewaehlt oder aus einem vorhandenen Datensatz:
  /// ab hier ist der Weg derselbe, inklusive der Frage nach der Klassenliste.
  const inspectAndImport = async (path: string) => {
    const inspection = await invoke<FolderInspection>('studio_inspect_folder', { sourcePath: path });
    if (inspection.with_labels > 0) { setImportPlan({ path, inspection }); return true; }
    await runImport(path, null, false);
    return false;
  };

  /** Ins Fenster gezogen. Ein Dialog (Klassenliste, Video) kann nur fuer eine
   *  Quelle offen sein; was danach noch uebrig ist, wird benannt. */
  const ablegen = async (a: Ablage) => {
    if (a.images.length > 0) await runImport('', null, true, a.images);
    const reihe = [...a.folders];
    while (reihe.length > 0) {
      if (await inspectAndImport(reihe.shift()!)) break;
    }
    const dialogZu = reihe.length === 0;
    if (a.videos.length > 0 && dialogZu && a.folders.length === 0) setVideoPath(a.videos[0]);
    const rest = reihe.length + (a.folders.length > 0 || !dialogZu ? a.videos.length : Math.max(0, a.videos.length - 1));
    if (rest > 0) info(t('studio.drop.restTitle'), t('studio.drop.rest', { count: rest }));
  };

  const handleImport = async () => {
    try {
      const sel = await open({ directory: true, multiple: false, title: t('studio.import.dialogTitle') });
      if (!sel || typeof sel !== 'string') return;
      // Bringt der Ordner Labels mit, muss vorher geklaert sein, zu welcher
      // Klassenliste deren Zahlen gehoeren.
      await inspectAndImport(sel);
    } catch (err: unknown) {
      error(t('studio.import.errorTitle'), String(err));
    }
  };

  const runImport = async (path: string, labelClasses: string[] | null, ignoreLabels: boolean, files: string[] | null = null) => {
    setImportPlan(null);
    try {
      setImporting({ cur: 0, total: 0 });
      const report = await invoke<ImportReport>('studio_import_folder', {
        projectId: project.id, sourcePath: path, labelClasses, ignoreLabels, files,
      });
      success(
        t('studio.import.doneTitle'),
        t('studio.import.doneDetail', {
          added: report.added, duplicates: report.duplicates,
          labels: report.with_labels, unreadable: report.unreadable,
        }),
      );
      if (report.unknown_ids.length > 0) {
        warning(t('studio.import.unknownIdsTitle'),
          t('studio.import.unknownIdsDetail', { ids: report.unknown_ids.join(', ') }));
      }
      if (report.classes_added.length > 0) {
        info(t('studio.import.classesTitle'), report.classes_added.join(', '));
        const list = await invoke<StudioProject[]>('studio_list_projects');
        const fresh = list.find(p => p.id === project.id);
        if (fresh) onProjectChanged(fresh);
      }
      await reloadFromDisk();
    } catch (err: unknown) {
      error(t('studio.import.errorTitle'), String(err));
    } finally {
      setImporting(null);
    }
  };

  useEffect(() => {
    const abos = ['studio-suggest-progress', 'studio-review-progress'].map(name =>
      listen<{ project_id: string; current: number; total: number; done?: boolean }>(name, ev => {
        if (ev.payload.project_id !== project.id) return;
        setRunning(ev.payload.done ? null : { cur: ev.payload.current, total: ev.payload.total });
      }));
    return () => { abos.forEach(a => { void a.then(f => f()); }); };
  }, [project.id]);

  /// Bild aus der Zwischenablage annehmen.
  ///
  /// Ein Ausschnitt, ein Screenshot, ein Bild aus dem Browser: der kuerzeste
  /// Weg ins Projekt ist Cmd+V. Der Umweg ueber "erst als Datei speichern,
  /// dann den Ordner importieren" ist bei einem einzelnen Bild absurd.
  useEffect(() => {
    const onPaste = async (e: ClipboardEvent) => {
      const eintrag = Array.from(e.clipboardData?.items ?? [])
        .find(i => i.type.startsWith('image/'));
      if (!eintrag) {
        // Kein Bild, vielleicht Boxen aus ⌘C. Was zuletzt kopiert wurde, gilt.
        const boxen = boxesFromClipboardText(e.clipboardData?.getData('text/plain'));
        if (boxen) { e.preventDefault(); pasteBoxesRef.current(boxen); }
        return;
      }
      const datei = eintrag.getAsFile();
      if (!datei) return;
      e.preventDefault();
      try {
        const puffer = new Uint8Array(await datei.arrayBuffer());
        const report = await invoke<ImportReport>('studio_add_image', {
          projectId: project.id, bytes: Array.from(puffer), origin: null,
        });
        if (report.duplicates > 0) {
          info(t('studio.write.pasteDoneTitle'), t('studio.write.pasteDuplicate'));
          return;
        }
        success(t('studio.write.pasteDoneTitle'),
          t('studio.write.doneDetail', { added: report.added, duplicates: report.duplicates }));
        await reloadFromDisk();
      } catch (err: unknown) {
        error(t('studio.write.errorTitle'), String(err));
      }
    };
    window.addEventListener('paste', onPaste as EventListener);
    return () => window.removeEventListener('paste', onPaste as EventListener);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.id, reloadFromDisk]);

  const handlePickVideo = async () => {
    try {
      const sel = await open({
        multiple: false, title: t('studio.video.dialogTitle'),
        filters: [{ name: 'Video', extensions: ['mp4', 'mov', 'avi', 'mkv', 'm4v', 'webm'] }],
      });
      if (sel && typeof sel === 'string') setVideoPath(sel);
    } catch (err: unknown) {
      error(t('studio.import.errorTitle'), String(err));
    }
  };

  const runVideoImport = async (everyN: number, maxFrames: number) => {
    const path = videoPath;
    setVideoPath(null);
    if (!path) return;
    try {
      setImporting({ cur: 0, total: 0 });
      const report = await invoke<ImportReport>('studio_import_video', {
        projectId: project.id, videoPath: path, everyN, maxFrames,
      });
      success(t('studio.video.doneTitle'),
        t('studio.video.doneDetail', { added: report.added, duplicates: report.duplicates }));
      await reloadFromDisk();
    } catch (err: unknown) {
      error(t('studio.video.errorTitle'), String(err));
    } finally {
      setImporting(null);
    }
  };

  /** Neu einlesen, ohne die Stelle zu verlieren. */
  const neuEinlesen = async () => {
    const id = samples[index]?.id;
    const page = await invoke<SamplePage>('studio_list_samples', {
      projectId: project.id, status: filter, offset: 0, limit: Math.min(500, Math.max(PAGE, samples.length)),
    });
    setTotal(page.total);
    setSamples(page.items);
    const wo = id ? page.items.findIndex(s => s.id === id) : -1;
    setIndex(i => (wo >= 0 ? wo : Math.min(i, Math.max(0, page.items.length - 1))));
    setLadeStand(n => n + 1);
    await loadStats();
  };

  // ── Umbenennen ──────────────────────────────────────────────────────────
  const umbenennen = async (name: string) => {
    try {
      onProjectChanged(await invoke<StudioProject>('studio_update_project', { projectId: project.id, name }));
      return true;
    } catch (err: unknown) {
      error(t('studio.notifications.saveError'), String(err));
      return false;
    }
  };
  /** Die Labels ziehen im Backend mit; die Liste hier wird neu gelesen. */
  const klasseUmbenennen = async (i: number, name: string) => {
    try {
      onProjectChanged(await invoke<StudioProject>('studio_update_project', {
        projectId: project.id, classes: classes.map((k, j) => (j === i ? name : k)),
      }));
      await neuEinlesen();
      return true;
    } catch (err: unknown) {
      error(t('studio.notifications.saveError'), String(err));
      return false;
    }
  };

  // ── Mehrfachauswahl und Abgleich mit KI-Clients ─────────────────────────
  const auswahl = useMehrfachauswahl(samples);
  const listenRef = useSichtbareAuswahl(index, samples.length);
  const auffrischen = async () => {
    const list = await invoke<StudioProject[]>('studio_list_projects').catch(() => [] as StudioProject[]);
    const fresh = Array.isArray(list) ? list.find(x => x.id === project.id) : undefined;
    if (fresh) onProjectChanged(fresh);
    await neuEinlesen();
  };
  // Waehrend gezogen oder gespeichert wird, nimmt ein Abgleich nichts weg.
  useMcpAbgleich(project.id, auffrischen, () => drag !== null || saveTimer.current !== null);

  const nachDatasetImport = async (report: DatasetImportReport) => {
    success(t('studio.import.doneTitle'), t('studio.import.doneDetail', {
      added: report.added, duplicates: report.duplicates, labels: report.with_labels ?? 0, unreadable: report.unreadable,
    }));
    await auffrischen();
  };

  const handleAddClass = async () => {
    const name = newClass.trim();
    if (!name) return;
    try {
      const updated = await invoke<StudioProject>('studio_update_project', {
        projectId: project.id, classes: [...classes, name],
      });
      onProjectChanged(updated);
      setNewClass('');
    } catch (err: unknown) {
      error(t('studio.notifications.saveError'), String(err));
    }
  };

  // ── Darstellung ─────────────────────────────────────────────────────────
  // Strich und Schrift sind in Bildpunkten angegeben. Wird ein kleines Bild
  // auf die Flaeche vergroessert, wuerden die Untergrenzen mitwachsen — eine
  // 11er Schrift waere auf einem 224er Bild 25 Pixel hoch. Deshalb gelten die
  // Untergrenzen auf dem Bildschirm, nicht im Bild.
  const vergroessert = fuellt && imgH > 0 ? Math.max(1, 520 / imgH) : 1;
  const stroke = Math.max(1.5 / vergroessert, Math.min(imgW || 1, imgH || 1) / 300);
  const fontSize = Math.max(11 / vergroessert, Math.min(imgW || 1, imgH || 1) / 28);
  const draftBox = drag?.kind === 'draw'
    ? boxFromPoints(drag.from, drag.to, '')
    : null;
  const confirmed = stats?.confirmed ?? 0;
  const statusDot = (s: SampleStatus) =>
    s === 'confirmed' ? 'bg-emerald-400'
      : s === 'skipped' ? 'bg-gray-500'
        : s === 'suggested' ? 'bg-amber-400' : 'bg-white/20';

  return (
    <div className="space-y-4">
      {/* Kopf: bricht um, wenn die (deutschen) Knoepfe den Namen sonst abschneiden */}
      <div className="flex flex-wrap items-center gap-3">
        <button onClick={onBack}
          className="p-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 transition-all"
          aria-label={t('studio.workbench.back')}>
          <ArrowLeft className="w-4 h-4" />
        </button>
        <div className="min-w-0 flex-1 basis-60">
          <h2 className="text-white font-semibold text-lg min-w-0 flex">
            <EditableName value={project.name} label={t('studio.rename.project')} onSave={umbenennen}
              className="truncate" inputClassName="text-lg w-72" />
          </h2>
          <p className="text-gray-500 text-xs">
            {t('studio.workbench.subtitle', { confirmed, total: stats?.total ?? total })}
          </p>
        </div>
        <div className="ml-auto flex flex-wrap items-center justify-end gap-2">
          <button onClick={() => setShowSource(true)} disabled={!!importing}
            className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-200 text-sm transition-all inline-flex items-center gap-2 disabled:opacity-50">
            {importing ? <Loader2 className="w-4 h-4 animate-spin" /> : <FolderOpen className="w-4 h-4" />}
            {importing && importing.total > 0
              ? t('studio.import.progress', { current: importing.cur, total: importing.total })
              : t('studio.workbench.importButton')}
          </button>
          <button onClick={() => setModelRun('suggest')} disabled={!!running || total === 0}
            className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-200 text-sm transition-all inline-flex items-center gap-2 disabled:opacity-50">
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Wand2 className="w-4 h-4" />}
            {running && running.total > 0
              ? t('studio.suggest.progress', { current: running.cur, total: running.total })
              : t('studio.workbench.suggestButton')}
          </button>
          <button onClick={() => setModelRun('review')} disabled={!!running || confirmed === 0}
            className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-200 text-sm transition-all inline-flex items-center gap-2 disabled:opacity-50"
            title={confirmed === 0 ? t('studio.review.needsConfirmed') : undefined}>
            <ShieldQuestion className="w-4 h-4" />
            {t('studio.workbench.reviewButton')}
          </button>
          <button onClick={() => setShowAugment(true)} disabled={confirmed === 0}
            className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-200 text-sm transition-all inline-flex items-center gap-2 disabled:opacity-40"
            title={confirmed === 0 ? t('studio.export.needsConfirmed') : t('augment.buttonHint')}>
            <Images className="w-4 h-4" />
            {t('augment.button')}
          </button>
          <button onClick={() => setShowExport(true)} disabled={confirmed === 0}
            className="px-3 py-2 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-200 text-sm transition-all inline-flex items-center gap-2 disabled:opacity-40"
            title={confirmed === 0 ? t('studio.export.needsConfirmed') : undefined}>
            <Download className="w-4 h-4" />
            {t('studio.workbench.exportButton')}
          </button>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-20 text-gray-500 gap-2">
          <Loader2 className="w-5 h-5 animate-spin" /> {t('common.loading', 'Lädt…')}
        </div>
      ) : samples.length === 0 && filter === 'all' ? (
        <div className="rounded-2xl border border-white/10 bg-white/[0.03] p-12 text-center">
          <ImageOff className="w-10 h-10 text-gray-600 mx-auto mb-3" />
          <p className="text-white font-medium">{t('studio.workbench.emptyTitle')}</p>
          <p className="text-gray-500 text-sm mt-1 mb-1">{t('studio.workbench.emptyDetail')}</p>
          <p className="text-gray-600 text-xs">{t('studio.write.pasteHint')}</p>
          <p className="text-gray-600 text-xs mb-5">{t('studio.drop.image')}</p>
          <button onClick={() => setShowSource(true)}
            className="px-4 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-white text-sm inline-flex items-center gap-2">
            <FolderOpen className="w-4 h-4" /> {t('studio.workbench.importButton')}
          </button>
        </div>
      ) : (
        <div className="relative">
        <div className="grid grid-cols-[200px_minmax(0,1fr)_220px] gap-4">
          {/* Warteschlange */}
          <div className="rounded-xl border border-white/10 bg-white/[0.03] overflow-hidden flex flex-col">
            <div className="grid grid-cols-3 text-[11px] border-b border-white/10">
              {filterListe(true).map(val => (
                <button key={val} onClick={() => setFilter(val)}
                  title={val === 'uncertain' ? t('studio.filter.uncertainHint') : undefined}
                  className={`py-2 px-0.5 whitespace-nowrap transition-all ${filter === val ? 'bg-white/10 text-white' : 'text-gray-500 hover:text-gray-300'}`}>
                  {val === 'doubt' && stats?.doubts ? `${t('studio.filter.doubt')} ${stats.doubts}` : t(`studio.filter.${val}`)}
                </button>
              ))}
            </div>
            <div ref={listenRef} className="overflow-y-auto max-h-[520px]">
              {samples.length === 0 && (
                <p className="text-gray-600 text-[11px] text-center py-4 px-3">
                  {t(filter === 'uncertain' ? 'studio.filter.uncertainEmpty' : 'studio.filter.empty')}
                </p>
              )}
              {samples.map((s, i) => (
                <button key={s.id} data-index={i} onClick={e => { if (!auswahl.klick(e, i, index)) goTo(i); }}
                  title={t('studio.selection.hint')} aria-pressed={auswahl.ids.has(s.id) || undefined}
                  className={`w-full flex items-center gap-2 px-3 py-2 text-left transition-all ${auswahl.ids.has(s.id) ? 'bg-sky-400/15' : i === index ? 'bg-white/10' : 'hover:bg-white/[0.04]'}`}>
                  <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${statusDot(s.status)}`} />
                  <span className="text-gray-400 text-[11px] tabular-nums flex-shrink-0">{i + 1}</span>
                  <span className="text-gray-300 text-xs truncate">
                    {summarize(s.ann.boxes, classes) || t('studio.workbench.noBoxes')}
                  </span>
                </button>
              ))}
              {samples.length < total && (
                <p className="text-gray-600 text-[11px] text-center py-2">
                  {t('studio.workbench.moreLoading', { count: total - samples.length })}
                </p>
              )}
            </div>
          </div>

          {/* Bild */}
          <div className="rounded-xl border border-white/10 bg-black/30 p-4 flex flex-col items-center gap-3">
            {current && (
              <>
                {/* Zentriert nur ohne Zoom: ein zentriertes Kind, das ueberlaeuft,
                    laesst seinen linken Teil nicht erreichen — der Bildlauf
                    beginnt erst am sichtbaren Rand.
                    items-start gehoert dazu: sonst streckt Flex die Huelle auf
                    die 520 Pixel des Rahmens, das Bild darin ist hoeher, und
                    die Boxen darueber sitzen klein und verschoben. */}
                <div className={`w-full flex ${zoom > 1 ? 'overflow-auto h-[520px] justify-start items-start' : 'min-h-[520px] justify-center items-center'}`}>
                {/* Ohne Zoom fuellt das Bild die Flaeche, auch wenn es klein ist:
                    ein 224er Bild blieb sonst 224 Pixel gross und liess sich
                    kaum genau beschriften. Die Breite folgt aus der Hoehe 520
                    und dem Seitenverhaeltnis, gedeckelt auf die Spalte — so
                    bleibt das Verhaeltnis erhalten und die Boxen sitzen. */}
                <div className="relative inline-block"
                  style={fuellt ? { width: Math.round(520 * current.meta.w / current.meta.h), maxWidth: '100%' } : undefined}>
                  <img
                    ref={imgRef}
                    src={convertFileSrc(current.abs_path)}
                    alt=""
                    role="presentation"
                    draggable={false}
                    // Ohne Zoom passt sich das Bild ein: maxHeight deckelt die
                    // Hoehe, max-w-full die Breite. Fehlte die Breite, schob
                    // sich ein 16:9-Videobild (bei 520 Hoehe 924 breit) ueber
                    // die Nachbarspalten.
                    //
                    // Im Zoom wird die Hoehe fest gesetzt statt nur gedeckelt:
                    // ein Deckel vergroessert nichts, ein 512er Bild waere bei
                    // jeder Zoomstufe gleich gross geblieben. Der Rahmen darum
                    // faengt das Ueberstehende mit Bildlauf auf.
                    style={zoom > 1 ? { height: 520 * zoom } : fuellt ? undefined : { maxHeight: 520 }}
                    className={`object-contain block rounded-lg select-none cursor-crosshair ${zoom > 1 ? 'max-w-none w-auto' : fuellt ? 'max-w-full w-full h-auto' : 'max-w-full'}`}
                    onPointerDown={onPointerDown}
                    onPointerMove={onPointerMove}
                    onPointerUp={onPointerUp}
                    onContextMenu={e => {
                      // Die Box unter dem Zeiger wird ausgewaehlt, damit das Menue
                      // sich auf sie bezieht — wie ein Rechtsklick in jedem Editor.
                      const el = imgRef.current;
                      if (!el) return;
                      const pt = clientToImagePoint(el.getBoundingClientRect(), imgW, imgH, e.clientX, e.clientY);
                      const i = boxenAus ? -1 : hitTest(boxes, pt.x, pt.y);
                      rechtsklickBox.current = i;
                      setSelected(i);
                    }}
                    data-studio-canvas=""
                  />
                  {imgW > 0 && imgH > 0 && (
                    <svg viewBox={`0 0 ${imgW} ${imgH}`}
                      className="absolute inset-0 w-full h-full pointer-events-none">
                      {!boxenAus && boxes.map((b, i) => {
                        const color = classColor(classLabel(b.cls, classes), classes);
                        const w = b.x2 - b.x1, h = b.y2 - b.y1;
                        const labelY = b.y1 > fontSize * 1.3 ? b.y1 - fontSize * 0.4 : b.y1 + fontSize;
                        return (
                          <g key={i}>
                            <rect x={b.x1} y={b.y1} width={w} height={h}
                              fill={i === selected ? color : 'none'} fillOpacity={i === selected ? 0.12 : 0}
                              stroke={color} strokeWidth={i === selected ? stroke * 1.8 : stroke}
                              strokeDasharray={current.status === 'suggested' ? `${stroke * 5} ${stroke * 3}` : undefined} />
                            <text x={b.x1 + stroke} y={labelY} fill={color}
                              fontSize={fontSize} fontWeight={600}>
                              {classLabel(b.cls, classes)}
                            </text>
                            {i === selected && ([
                              [b.x1, b.y1], [b.x2, b.y1], [b.x1, b.y2], [b.x2, b.y2],
                            ] as const).map(([cx, cy], k) => (
                              <rect key={k} x={cx - stroke * 3} y={cy - stroke * 3}
                                width={stroke * 6} height={stroke * 6} fill={color} />
                            ))}
                          </g>
                        );
                      })}
                      {draftBox && (
                        <rect x={draftBox.x1} y={draftBox.y1}
                          width={draftBox.x2 - draftBox.x1} height={draftBox.y2 - draftBox.y1}
                          fill="none" stroke={classColor(classLabel(activeClass, classes), classes)}
                          strokeWidth={stroke} strokeDasharray={`${stroke * 4} ${stroke * 3}`} />
                      )}
                    </svg>
                  )}

                  {/* Klassenwahl direkt an der ausgewaehlten Box.
                      Die Tastenkuerzel gab es schon, sichtbar war davon nichts —
                      wer die Box anklickt, erwartet hier die Klassen, die links
                      in der Liste stehen. Angesetzt wird in Prozent der
                      Bildmasse, damit es bei jedem Zoom sitzt. */}
                  {!boxenAus && selected >= 0 && boxes[selected] && imgW > 0 && imgH > 0 && classes.length > 0 && (() => {
                    const b = boxes[selected];
                    const untenNah = b.y2 > imgH * 0.78;
                    return (
                      <div
                        className="absolute z-10 flex flex-wrap items-center gap-1 p-1.5 rounded-lg bg-[#101218]/95 border border-white/15 backdrop-blur-sm max-w-[280px]"
                        style={untenNah
                          ? { left: `${(b.x1 / imgW) * 100}%`, bottom: `${(1 - b.y1 / imgH) * 100}%`, marginBottom: 6 }
                          : { left: `${(b.x1 / imgW) * 100}%`, top: `${(b.y2 / imgH) * 100}%`, marginTop: 6 }}
                        onPointerDown={e => e.stopPropagation()}
                      >
                        {classes.map((name, i) => (
                          <button key={i}
                            onClick={() => commitBoxes(boxes.map((x, k) => (k === selected ? { ...x, cls: i } : x)))}
                            title={i < 9 ? t('studio.workbench.classHotkey', { key: i + 1, name }) : name}
                            className={`px-2 py-1 rounded text-[11px] transition-all inline-flex items-center gap-1.5 ${b.cls === i ? 'bg-white/15 text-white' : 'text-gray-300 hover:bg-white/10'}`}>
                            <span className="w-2 h-2 rounded-sm flex-shrink-0"
                              style={{ background: classColor(name, classes) }} />
                            {name}
                          </button>
                        ))}
                        <button
                          onClick={() => { commitBoxes(boxes.filter((_, i) => i !== selected)); setSelected(-1); }}
                          title={t('studio.workbench.deleteBox')}
                          aria-label={t('studio.workbench.deleteBox')}
                          className="px-1.5 py-1 rounded text-red-300/80 hover:text-red-300 hover:bg-red-500/15 transition-all">
                          <Trash2 className="w-3 h-3" />
                        </button>
                      </div>
                    );
                  })()}
                </div>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-gray-500">
                  <span className="tabular-nums">{index + 1} / {total}</span>
                  <span>{imgW} x {imgH}</span>
                  <span className="truncate max-w-xs">{herkunftText(current.src, t)}</span>
                  {zoom > 1 && <span className="tabular-nums">{t('studio.workbench.zoomLevel', { factor: language === 'en' ? zoom.toFixed(1) : zoom.toFixed(1).replace('.', ',') })}</span>}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button onClick={() => void confirmAndNext()}
                    className="px-4 py-2 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-200 text-sm whitespace-nowrap inline-flex items-center gap-2">
                    <Check className="w-4 h-4" /> {t('studio.workbench.confirm')}
                  </button>
                  <button onClick={() => void skipAndNext()}
                    className="px-4 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-sm whitespace-nowrap inline-flex items-center gap-2">
                    <SkipForward className="w-4 h-4" /> {t('studio.workbench.skip')}
                  </button>
                  <button onClick={copyFromPrevious} disabled={index === 0 || !samples[index - 1]?.ann.boxes.length}
                    className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-sm whitespace-nowrap inline-flex items-center gap-2 disabled:opacity-30"
                    title={t('studio.workbench.copyPreviousHint')} aria-label={t('studio.workbench.copyPrevious')}>
                    <Copy className="w-4 h-4" /> <span className="hidden 2xl:inline">{t('studio.workbench.copyPrevious')}</span>
                  </button>
                  <button onClick={undo} disabled={undoStack.current.length === 0}
                    title={t('studio.workbench.undo')} aria-label={t('studio.workbench.undo')}
                    className="px-3 py-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-sm whitespace-nowrap inline-flex items-center gap-2 disabled:opacity-30">
                    <Undo2 className="w-4 h-4" /> <span className="hidden 2xl:inline">{t('studio.workbench.undo')}</span>
                  </button>
                  <span className="ml-auto" />
                  <RemoveSampleButton key={current.id} onRemove={() => void removeCurrent()} armSignal={entfernenScharf} />
                </div>
                {current.doubt && (
                  <div className="flex items-start gap-2 text-[11px] text-orange-200/90 bg-orange-500/10 border border-orange-500/25 rounded-lg px-3 py-1.5 max-w-xl">
                    <ShieldQuestion className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
                    <span>
                      {current.doubt.missing.length > 0 &&
                        t('studio.review.missing', { classes: current.doubt.missing.join(', ') })}
                      {current.doubt.missing.length > 0 && current.doubt.extra.length > 0 && ' · '}
                      {current.doubt.extra.length > 0 &&
                        t('studio.review.extra', { classes: current.doubt.extra.join(', ') })}
                    </span>
                  </div>
                )}
                {boxenAus ? (
                  <p className="text-amber-300/80 text-[11px] inline-flex items-center gap-1.5">
                    <EyeOff className="w-3.5 h-3.5" /> {t('studio.keys.boxesHidden', { count: boxes.length })}
                  </p>
                ) : selected < 0 && boxes.length > 0 && (
                  <p className="text-gray-600 text-[11px]">{t('studio.workbench.selectHint')}</p>
                )}
                {current.status === 'suggested' && (
                  <div className="flex items-center gap-2 text-[11px] text-amber-300/90 bg-amber-500/10 border border-amber-500/25 rounded-lg px-3 py-1.5">
                    <Wand2 className="w-3.5 h-3.5 flex-shrink-0" />
                    {t('studio.suggest.hint')}
                  </div>
                )}
              </>
            )}
          </div>

          {/* Klassen. Unten Luft: der schwebende KI-Knopf sitzt fest in der
              Ecke, und ohne diesen Abstand lag er genau auf den Zahlen. */}
          <div className="space-y-3 pb-20">
            <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
              <p className="text-gray-500 text-xs mb-2">{t('studio.workbench.classesTitle')}</p>
              {classes.length === 0 && (
                <p className="text-amber-300/80 text-xs mb-2 flex items-start gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
                  {t('studio.workbench.noClasses')}
                </p>
              )}
              <div className="space-y-1 max-h-56 overflow-y-auto">
                {classes.map((name, i) => (
                  <div key={i} role="button" tabIndex={0}
                    onClick={() => {
                      setActiveClass(i);
                      if (selected >= 0) commitBoxes(boxes.map((b, k) => (k === selected ? { ...b, cls: i } : b)));
                    }}
                    className={`w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-left cursor-pointer transition-all ${activeClass === i ? 'bg-white/10' : 'hover:bg-white/[0.04]'}`}>
                    <span className="w-2.5 h-2.5 rounded-sm flex-shrink-0"
                      style={{ background: classColor(name, classes) }} />
                    {i < 9 && (
                      <span className="text-[10px] font-mono text-gray-500 border border-white/10 rounded px-1">{i + 1}</span>
                    )}
                    <EditableName value={name} label={t('studio.rename.class', { name })} onSave={n => klasseUmbenennen(i, n)} />
                    <span className="ml-auto text-gray-500 text-[11px] tabular-nums">
                      {stats?.per_class?.[i] ?? 0}
                    </span>
                  </div>
                ))}
              </div>
              <div className="flex gap-1.5 mt-2">
                <input value={newClass} onChange={e => setNewClass(e.target.value)}
                  onKeyDown={e => { if (e.key === 'Enter') void handleAddClass(); }}
                  placeholder={t('studio.workbench.newClassPlaceholder')}
                  className="flex-1 min-w-0 px-2 py-1.5 rounded-lg bg-white/5 border border-white/10 text-white text-xs placeholder-gray-600 focus:outline-none focus:border-white/25" />
                <button onClick={() => void handleAddClass()}
                  className="px-2 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300"
                  aria-label={t('studio.workbench.addClass')}>
                  <Plus className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

            {stats && (
              <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3 space-y-1.5">
                <p className="text-gray-500 text-xs mb-1">{t('studio.stats.title')}</p>
                {([
                  ['confirmed', stats.confirmed], ['open', stats.new + stats.suggested],
                  ['skipped', stats.skipped], ['boxes', stats.boxes_total],
                  ['doubts', stats.doubts],
                ] as const).map(([key, val]) => (
                  <div key={key} className="flex items-center justify-between text-xs">
                    <span className="text-gray-400">{t(`studio.stats.${key}`)}</span>
                    <span className="text-gray-200 tabular-nums">{val}</span>
                  </div>
                ))}
                {(stats.augmented ?? 0) > 0 && (
                  <button onClick={() => setShowAugment(true)} className="w-full flex items-center justify-between text-xs hover:text-white">
                    <span className="text-gray-400">{t('augment.copiesStat')}</span>
                    <span className="text-gray-200 tabular-nums">{stats.augmented}</span>
                  </button>
                )}
                {stats.empty_confirmed > 0 && (
                  <p className="text-gray-500 text-[11px] pt-1 flex items-start gap-1.5">
                    <Info className="w-3 h-3 flex-shrink-0 mt-0.5" />
                    {t('studio.stats.emptyConfirmed', { count: stats.empty_confirmed })}
                  </p>
                )}
                {(stats.incomplete ?? 0) > 0 && (
                  <p className="text-amber-300/80 text-[11px] pt-1 flex items-start gap-1.5">
                    <AlertTriangle className="w-3 h-3 flex-shrink-0 mt-0.5" />
                    {t('studio.stats.incomplete', { count: stats.incomplete ?? 0 })}
                  </p>
                )}
                <button onClick={() => setShowNearDup(true)} disabled={total < 2}
                  className="mt-1 w-full px-2 py-1.5 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-300 text-[11px] inline-flex items-center justify-center gap-1 disabled:opacity-40">
                  <CopyCheck className="w-3.5 h-3.5" /> {t('studio.media.nearDupButton')}
                </button>
              </div>
            )}

            {stats && stats.confirmed > 0 && (
              <BalanceHinweise warnungen={balanceWarnungen(stats.per_class, classes)} />
            )}

            <div className="rounded-xl border border-white/10 bg-white/[0.03]">
              <button onClick={() => setShowKeys(v => !v)}
                className="w-full flex items-center gap-2 p-3 text-left">
                <span className="text-gray-500 text-xs flex-1">{t('studio.shortcuts.title')}</span>
                <ChevronDown className={`w-3.5 h-3.5 text-gray-500 transition-transform ${showKeys ? 'rotate-180' : ''}`} />
              </button>
              {showKeys && (
                <div className="space-y-1 text-[11px] text-gray-400 px-3 pb-3">
                  {['classes', 'confirm', 'skip', 'nextOpen', 'back', 'newBox', 'cycle', 'nudge', 'resize', 'duplicate', 'clipboard', 'delete', 'undo', 'copy', 'hide', 'zoom', 'menu'].map(k => (
                    <p key={k}>{t(`studio.shortcuts.${k}`)}</p>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
        <AuswahlLeiste projectId={project.id} ids={auswahl.ids} klassen={[]}
          onLeeren={auswahl.leeren} onFertig={neuEinlesen} />
        </div>
      )}

      <DateiAblage art="image" auchVideos aktiv={!dialogOffen && !importing && !running} onAblage={ablegen} />
      {showDataset && (
        <DatasetImportDialog project={project} onClose={() => setShowDataset(false)}
          onDone={r => { setShowDataset(false); void nachDatasetImport(r); }} />
      )}

      {showSource && (
        <SourceDialog
          onClose={() => setShowSource(false)}
          onFolder={() => { setShowSource(false); void handleImport(); }}
          onVideo={() => { setShowSource(false); void handlePickVideo(); }}
          onDataset={() => { setShowSource(false); setShowDataset(true); }}
          onWeb={() => { setShowSource(false); setShowFetch(true); }}
        />
      )}

      {showFetch && (
        <FetchDialog
          project={project}
          onClose={() => setShowFetch(false)}
          onDone={() => { setShowFetch(false); void reloadFromDisk(); }}
        />
      )}

      {videoPath && (
        <VideoDialog
          path={videoPath}
          onCancel={() => setVideoPath(null)}
          onRun={(everyN, maxFrames) => void runVideoImport(everyN, maxFrames)}
        />
      )}

      {importPlan && (
        <ImportDialog
          inspection={importPlan.inspection}
          onCancel={() => setImportPlan(null)}
          onRun={(classes, ignore) => void runImport(importPlan.path, classes, ignore)}
        />
      )}

      {modelRun && (
        <ModelRunDialog
          mode={modelRun}
          project={project}
          offen={stats ? stats.new + stats.suggested + stats.skipped : undefined}
          onClose={() => setModelRun(null)}
          onDone={async () => {
            setModelRun(null);
            const list = await invoke<StudioProject[]>('studio_list_projects');
            const fresh = list.find(p => p.id === project.id);
            if (fresh) onProjectChanged(fresh);
            await reloadFromDisk();
          }}
        />
      )}

      {showExport && (
        <ExportDialog
          project={project}
          confirmed={confirmed}
          suggested={stats?.suggested ?? 0}
          onClose={() => setShowExport(false)}
          onDone={() => { void loadStats(); }}
        />
      )}

      {showAugment && (
        <AugmentDialog
          target={{ kind: 'studio', projectId: project.id, projectName: project.name, task: project.task,
            classes, confirmed, augmented: stats?.augmented ?? 0, selection: [...auswahl.ids] }}
          onClose={() => setShowAugment(false)}
          onDone={() => { void loadStats(); }} />
      )}

      {showNearDup && (
        <NearDupDialog project={project} onClose={() => setShowNearDup(false)}
          onDone={() => { setShowNearDup(false); void loadSamples(0, true).then(() => setLadeStand(n => n + 1)); void loadStats(); }} />
      )}
    </div>
  );
}

// ── Export ────────────────────────────────────────────────────────────────

function ExportDialog({ project, confirmed, suggested, onClose, onDone }: {
  project: StudioProject; confirmed: number; suggested: number;
  onClose: () => void; onDone: () => void;
}) {
  const { t } = useLanguage();
  const { success, error } = useNotification();
  const { models, modelId, setModelId } = useStudioModels(project);
  const [name, setName] = useState(project.name);
  const [includeSuggested, setIncludeSuggested] = useState(false);
  const [split, setSplit] = useState(false);
  const [trainPct, setTrainPct] = useState(70);
  const [valPct, setValPct] = useState(20);
  const [busy, setBusy] = useState(false);
  const [ergebnis, setErgebnis] = useState<ExportResult | null>(null);

  const run = async () => {
    if (!modelId) return;
    setBusy(true);
    try {
      setErgebnis(await invoke<ExportResult>('studio_export', {
        projectId: project.id, modelId, datasetName: name, includeSuggested,
        trainRatio: split ? trainPct / 100 : 0,
        valRatio:   split ? valPct / 100 : 0,
      }));
      // Wer die Aufteilung schon hier gewaehlt hat, soll nicht lesen, er
      // muesse sie noch im Dataset-Bereich vornehmen.
      success(t('studio.export.doneTitle'),
        t(split ? 'studio.export.doneDetailSplit' : 'studio.export.doneDetail', { name }));
      onDone();
    } catch (err: unknown) {
      error(t('studio.export.errorTitle'), String(err));
    } finally {
      setBusy(false);
    }
  };

  useEscape(onClose, !busy);

  return (
    <ModalPortal><div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-6"
      onClick={onClose}>
      <div className="w-full max-w-md rounded-2xl border border-white/10 bg-[#101218] p-6 space-y-4 max-h-[85vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}>
        {ergebnis ? (<>
          <h3 className="text-white font-semibold">{t('studio.report.title')}</h3>
          <ExportReportView report={ergebnis.report} modality={project.modality} />
          <button onClick={onClose}
            className="w-full py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-white text-sm">
            {t('studio.suggest.report.close')}
          </button>
        </>) : (<>
        <div>
          <h3 className="text-white font-semibold">{t('studio.export.title')}</h3>
          <p className="text-gray-500 text-xs mt-1">{t('studio.export.subtitle')}</p>
        </div>

        <label className="block">
          <span className="text-gray-400 text-xs">{t('studio.export.nameLabel')}</span>
          <input value={name} onChange={e => setName(e.target.value)}
            className="mt-1 w-full px-3 py-2 rounded-lg bg-white/5 border border-white/10 text-white text-sm focus:outline-none focus:border-white/25" />
        </label>

        <label className="block">
          <span className="text-gray-400 text-xs">{t('studio.export.modelLabel')}</span>
          <StudioModelSelect project={project} models={models} value={modelId} onChange={setModelId} />
        </label>

        <label className="flex items-start gap-2 cursor-pointer">
          <input type="checkbox" checked={includeSuggested} disabled={suggested === 0}
            onChange={e => setIncludeSuggested(e.target.checked)} className="mt-0.5" />
          <span className="text-gray-300 text-xs">
            {t('studio.export.includeSuggested', { count: suggested })}
          </span>
        </label>

        <label className="flex items-start gap-2 cursor-pointer">
          <input type="checkbox" checked={split} onChange={e => setSplit(e.target.checked)} className="mt-0.5" />
          <span className="text-gray-300 text-xs">{t('studio.export.splitLabel')}</span>
        </label>

        {split && (
          <div className="pl-6 space-y-2.5">
            {/* Ein Balken zeigt die Aufteilung, jeder Regler sagt, was er stellt.
                Vorher standen zwei Regler ohne Beschriftung untereinander. */}
            <div className="flex h-2 rounded-full overflow-hidden" aria-hidden>
              <div className="bg-emerald-400/70" style={{ width: `${trainPct}%` }} />
              <div className="bg-sky-400/70" style={{ width: `${valPct}%` }} />
              <div className="bg-amber-400/70 flex-1" />
            </div>
            {([
              ['train', trainPct, 40, 95, 'bg-emerald-400/70', (v: number) => {
                setTrainPct(v);
                if (v + valPct > 100) setValPct(Math.max(0, 100 - v));
              }],
              ['val', valPct, 0, 50, 'bg-sky-400/70', (v: number) => setValPct(Math.min(v, 100 - trainPct))],
            ] as const).map(([key, wert, min, max, farbe, setzen]) => (
              <label key={key} className="flex items-center gap-2">
                <span className={`w-2 h-2 rounded-sm flex-shrink-0 ${farbe}`} />
                <span className="text-gray-400 text-xs w-24 flex-shrink-0">{t(`studio.export.split_${key}`)}</span>
                <input type="range" min={min} max={max} step={5} value={wert}
                  aria-label={t(`studio.export.split_${key}`)}
                  onChange={e => setzen(Number(e.target.value))}
                  className="flex-1" />
                <span className="text-gray-300 text-xs tabular-nums w-10 text-right">{wert} %</span>
              </label>
            ))}
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-sm flex-shrink-0 bg-amber-400/70" />
              <span className="text-gray-400 text-xs w-24 flex-shrink-0">{t('studio.export.split_test')}</span>
              <span className="flex-1 text-gray-600 text-[11px]">{t('studio.export.split_testHint')}</span>
              <span className="text-gray-300 text-xs tabular-nums w-10 text-right">{Math.max(0, 100 - trainPct - valPct)} %</span>
            </div>
            {confirmed < 10 && (
              <p className="text-amber-300/80 text-[11px]">{t('studio.export.splitFewWarning', { count: confirmed })}</p>
            )}
            <p className="text-gray-500 text-[11px]">{t('studio.export.splitGroupNote')}</p>
          </div>
        )}

        <p className="text-gray-500 text-xs">{t('studio.export.summary', { confirmed })}</p>

        <div className="flex gap-2 pt-1">
          <button onClick={onClose}
            className="flex-1 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-white text-sm">
            {t('common.cancel', 'Abbrechen')}
          </button>
          <button onClick={() => void run()} disabled={busy || !modelId}
            className="flex-1 py-2.5 rounded-xl bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-200 text-sm inline-flex items-center justify-center gap-2 disabled:opacity-40">
            {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
            {t('studio.export.confirmButton')}
          </button>
        </div>
        </>)}
      </div>
    </div></ModalPortal>
  );
}


// ── Import mit Klassenfrage ───────────────────────────────────────────────

type ClassSource = 'folder' | 'model' | 'manual' | 'ignore';

function ImportDialog({ inspection, onCancel, onRun }: {
  inspection: FolderInspection;
  onCancel: () => void;
  onRun: (classes: string[] | null, ignore: boolean) => void;
}) {
  const { t } = useLanguage();
  const { error } = useNotification();
  const hasFolderList = inspection.source_classes.length > 0;
  const [source, setSource] = useState<ClassSource>(hasFolderList ? 'folder' : 'model');
  const [tree, setTree] = useState<ModelWithVersionTree[]>([]);
  const [versionId, setVersionId] = useState('');
  const [modelClasses, setModelClasses] = useState<string[] | null>(null);
  const [manual, setManual] = useState('');
  const [loadingClasses, setLoadingClasses] = useState(false);

  useEffect(() => {
    invoke<ModelWithVersionTree[]>('list_models_with_version_tree')
      .then(list => {
        const withVersions = list.filter(m => m.versions.length > 0);
        setTree(withVersions);
        const first = withVersions[0]?.versions[0];
        if (first) setVersionId(first.id);
      })
      .catch(() => { /* dann bleibt nur die Handeingabe */ });
  }, []);

  const loadFromModel = async () => {
    if (!versionId) return;
    setLoadingClasses(true);
    try {
      setModelClasses(await invoke<string[]>('studio_model_classes', { versionId }));
    } catch (err: unknown) {
      error(t('studio.import.classesFromModelError'), String(err));
    } finally {
      setLoadingClasses(false);
    }
  };

  const chosen: string[] | null =
    source === 'folder' ? inspection.source_classes
      : source === 'model' ? modelClasses
        : source === 'manual' ? manual.split(/[,\n]/).map(c => c.trim()).filter(Boolean)
          : null;

  const needed = (inspection.max_class_id ?? 0) + 1;
  const tooShort = source !== 'ignore' && chosen !== null && chosen.length > 0 && chosen.length < needed;
  const ready = source === 'ignore' || (chosen !== null && chosen.length > 0);

  const option = (val: ClassSource, label: string, hint?: string, disabled = false) => (
    <label className={`flex items-start gap-2 p-2 rounded-lg transition-all ${disabled ? 'opacity-40' : 'cursor-pointer hover:bg-white/[0.04]'} ${source === val ? 'bg-white/[0.06]' : ''}`}>
      <input type="radio" name="classSource" checked={source === val} disabled={disabled}
        onChange={() => setSource(val)} className="mt-0.5" />
      <span>
        <span className="text-gray-200 text-xs block">{label}</span>
        {hint && <span className="text-gray-500 text-[11px] block mt-0.5">{hint}</span>}
      </span>
    </label>
  );

  useEscape(onCancel);

  return (
    <ModalPortal><div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-6"
      onClick={onCancel}>
      <div className="w-full max-w-lg rounded-2xl border border-white/10 bg-[#101218] p-6 space-y-4 max-h-[85vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}>
        <div>
          <h3 className="text-white font-semibold">{t('studio.import.classDialogTitle')}</h3>
          <p className="text-gray-400 text-xs mt-1">
            {t('studio.import.classDialogSummary', {
              images: inspection.images, labels: inspection.with_labels,
              ids: needed,
            })}
          </p>
        </div>

        <div className="rounded-lg bg-amber-500/10 border border-amber-500/25 p-3">
          <p className="text-amber-200/90 text-xs">{t('studio.import.classDialogWhy')}</p>
        </div>

        <div className="space-y-1">
          {option('folder',
            t('studio.import.optionFolder', { count: inspection.source_classes.length }),
            hasFolderList ? inspection.source_classes.slice(0, 6).join(', ') : t('studio.import.optionFolderMissing'),
            !hasFolderList)}

          {option('model', t('studio.import.optionModel'), t('studio.import.optionModelHint'))}
          {source === 'model' && (
            <div className="pl-7 pr-2 pb-2 space-y-2">
              <div className="flex gap-2">
                <select value={versionId} onChange={e => { setVersionId(e.target.value); setModelClasses(null); }}
                  className="flex-1 min-w-0 px-2 py-1.5 rounded-lg bg-white/5 border border-white/10 text-white text-xs focus:outline-none focus:border-white/25">
                  {tree.length === 0 && <option value="">{t('studio.suggest.noVersions')}</option>}
                  {tree.map(m => (
                    <optgroup key={m.id} label={m.name} className="bg-[#101218]">
                      {m.versions.map(v => (
                        <option key={v.id} value={v.id} className="bg-[#101218]">
                          {m.name} · v{v.version_number} {v.name}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
                <button onClick={() => void loadFromModel()} disabled={!versionId || loadingClasses}
                  className="px-3 rounded-lg bg-white/5 hover:bg-white/10 border border-white/10 text-gray-200 text-xs inline-flex items-center gap-1.5 disabled:opacity-40">
                  {loadingClasses && <Loader2 className="w-3 h-3 animate-spin" />}
                  {t('studio.import.loadClasses')}
                </button>
              </div>
              {modelClasses && (
                <p className="text-gray-400 text-[11px]">
                  {modelClasses.length}: {modelClasses.join(', ')}
                </p>
              )}
            </div>
          )}

          {option('manual', t('studio.import.optionManual'), t('studio.import.optionManualHint'))}
          {source === 'manual' && (
            <div className="pl-7 pr-2 pb-2">
              <textarea value={manual} onChange={e => setManual(e.target.value)} rows={3}
                placeholder={t('studio.import.manualPlaceholder')}
                className="w-full px-2 py-1.5 rounded-lg bg-white/5 border border-white/10 text-white text-xs placeholder-gray-600 focus:outline-none focus:border-white/25 resize-none" />
            </div>
          )}

          {option('ignore', t('studio.import.optionIgnore'), t('studio.import.optionIgnoreHint'))}
        </div>

        {tooShort && (
          <p className="text-amber-300 text-xs flex items-start gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0 mt-0.5" />
            {t('studio.import.tooShort', { have: chosen?.length ?? 0, need: needed })}
          </p>
        )}

        <div className="flex gap-2">
          <button onClick={onCancel}
            className="flex-1 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-white text-sm">
            {t('common.cancel', 'Abbrechen')}
          </button>
          <button onClick={() => onRun(source === 'ignore' ? null : chosen, source === 'ignore')}
            disabled={!ready}
            className="flex-1 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-white text-sm inline-flex items-center justify-center gap-2 disabled:opacity-40">
            <FolderOpen className="w-4 h-4" /> {t('studio.import.startButton')}
          </button>
        </div>
      </div>
    </div></ModalPortal>
  );
}

// ── Video ─────────────────────────────────────────────────────────────────

function VideoDialog({ path, onCancel, onRun }: {
  path: string; onCancel: () => void; onRun: (everyN: number, maxFrames: number) => void;
}) {
  const { t } = useLanguage();
  const [everyN, setEveryN] = useState(15);
  const [maxFrames, setMaxFrames] = useState(500);
  const name = path.split(/[\\/]/).pop() ?? path;

  useEscape(onCancel);

  return (
    <ModalPortal><div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-6"
      onClick={onCancel}>
      <div className="w-full max-w-md rounded-2xl border border-white/10 bg-[#101218] p-6 space-y-4"
        onClick={e => e.stopPropagation()}>
        <div>
          <h3 className="text-white font-semibold">{t('studio.video.title')}</h3>
          <p className="text-gray-500 text-xs mt-1 truncate">{name}</p>
        </div>

        <label className="block">
          <span className="text-gray-400 text-xs">{t('studio.video.everyNLabel', { n: everyN })}</span>
          <input type="range" min={1} max={120} step={1} value={everyN}
            onChange={e => setEveryN(Number(e.target.value))} className="mt-2 w-full" />
          <span className="text-gray-600 text-[11px]">{t('studio.video.everyNHint')}</span>
        </label>

        <label className="block">
          <span className="text-gray-400 text-xs">{t('studio.video.maxLabel')}</span>
          <input type="number" min={1} max={20000} value={maxFrames}
            onChange={e => setMaxFrames(Math.max(1, Math.min(20000, Number(e.target.value) || 1)))}
            className="mt-1 w-full px-3 py-2 rounded-lg bg-white/5 border border-white/10 text-white text-sm focus:outline-none focus:border-white/25" />
        </label>

        <p className="text-gray-500 text-xs">{t('studio.video.groupNote')}</p>

        <div className="flex gap-2">
          <button onClick={onCancel}
            className="flex-1 py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-white text-sm">
            {t('common.cancel', 'Abbrechen')}
          </button>
          <button onClick={() => onRun(everyN, maxFrames)}
            className="flex-1 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-white text-sm inline-flex items-center justify-center gap-2">
            <Film className="w-4 h-4" /> {t('studio.video.runButton')}
          </button>
        </div>
      </div>
    </div></ModalPortal>
  );
}

// ── Woher kommen die Bilder ───────────────────────────────────────────────

function SourceDialog({ onClose, onFolder, onVideo, onDataset, onWeb }: {
  onClose: () => void;
  onFolder: () => void;
  onVideo: () => void;
  onDataset: () => void;
  onWeb: () => void;
}) {
  const { t } = useLanguage();
  const tile = (icon: React.ReactNode, title: string, hint: string, onClick: () => void, disabled = false) => (
    <button onClick={onClick} disabled={disabled}
      className="w-full flex items-start gap-3 p-3 rounded-xl bg-white/[0.04] hover:bg-white/[0.08] border border-white/10 text-left transition-all disabled:opacity-40 disabled:hover:bg-white/[0.04]">
      <span className="p-2 rounded-lg bg-white/5 border border-white/10 text-gray-300 flex-shrink-0">{icon}</span>
      <span className="min-w-0">
        <span className="text-white text-sm block">{title}</span>
        <span className="text-gray-500 text-xs block mt-0.5">{hint}</span>
      </span>
    </button>
  );

  useEscape(onClose);

  return (
    <ModalPortal><div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-6"
      onClick={onClose}>
      <div className="w-full max-w-md rounded-2xl border border-white/10 bg-[#101218] p-6 space-y-4 max-h-[85vh] overflow-y-auto"
        onClick={e => e.stopPropagation()}>
        <div>
          <h3 className="text-white font-semibold">{t('studio.source.title')}</h3>
          <p className="text-gray-500 text-xs mt-1">{t('studio.source.subtitle')}</p>
        </div>

          <div className="space-y-2">
            {tile(<FolderOpen className="w-4 h-4" />, t('studio.source.folder'), t('studio.source.folderHint'), onFolder)}
            {tile(<Database className="w-4 h-4" />, t('studio.source.dataset'), t('studio.datasetImport.tileHint'), onDataset)}
            {tile(<Film className="w-4 h-4" />, t('studio.source.video'), t('studio.source.videoHint'), onVideo)}
            {tile(<Globe className="w-4 h-4" />, t('studio.source.web'), t('studio.source.webHint'), onWeb)}
          </div>

        <button onClick={onClose}
          className="w-full py-2.5 rounded-xl bg-white/5 hover:bg-white/10 border border-white/10 text-white text-sm">
          {t('common.cancel', 'Abbrechen')}
        </button>
      </div>
    </div></ModalPortal>
  );
}
