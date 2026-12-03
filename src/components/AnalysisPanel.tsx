// AnalysisPanel.tsx – Vollständige Trainingsanalyse mit KI-Integration
// Nutzt globale AISettings aus dem Context (konfigurierbar in Einstellungen → KI-Assistent)

import { useState, useEffect, useRef, type ReactNode } from 'react';
import { buildTaskMetricTiles, formatMetric, improved } from './analysis/taskMetrics';
import { invoke } from '@tauri-apps/api/core';
import {
  TrendingDown, Activity, Target, Clock, Layers,
  RefreshCw, Loader2, ChevronDown, ChevronUp, AlertCircle, Download,
  GitBranch, CheckCircle, FileText, Brain, Sparkles, MessageSquare,
  Send, Trash2, RotateCcw, Bot, User, Cpu, Database,
  Save, BookOpen, Zap, Info, AlertTriangle,
} from 'lucide-react';
import { useTheme } from '../contexts/ThemeContext';
import { useNotification } from '../contexts/NotificationContext';
import { useAISettings, type AIProvider, type TokenBudget, TOKEN_BUDGET_CONFIG } from '../contexts/AISettingsContext';
import { usePageContext } from '../contexts/PageContext';
import { setRecommendedParams } from '../ai/coachToolEvents';
import { SETTABLE_CONFIG } from '../ai/coachContext';
import { withoutUnavailableFields } from '../ai/coachToolEvents';
import { canvasGraphSummary, canvasPromptBlock, canvasSettingsLocation, chatFieldRule, isCanvasTask, sanitizeChatJson, unavailableAnalysisFields } from '../ai/analysisTaskContext';
import { findLastJsonObject } from '../ai/jsonBlock';
import { useLanguage, type Language } from '../contexts/LanguageContext';
import { callAI as callAIClient } from '../ai/aiClient';
import { PROVIDER_META, resolveModel } from '../ai/providerMeta';
import GradientChatInput from './ui/GradientChatInput';
import { openAICoach } from '../ai/aiCoachEvents';
import { dateLocale } from '../utils/dateLocale';
import { unwrapBoldHeading } from './ui/MarkdownText';
import { save as saveDialog } from '@tauri-apps/plugin-dialog';
import { templateName as tplName, templateDescription as tplDescription } from '../utils/templateText';
import { takeModelFocus } from '../ui/navigationEvents';
import { useContextMenuActions } from '../ui/contextMenuRegistry';
import { usePageShortcuts } from '../ui/usePageShortcuts';

// ─────────────────────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────────────────────

interface ModelWithVersionTree { id: string; name: string; versions: VersionTreeItem[]; }
interface VersionTreeItem { id: string; name: string; is_root: boolean; version_number: number; }
interface TrainingMetrics {
  id: string; version_id: string; final_train_loss: number; final_val_loss: number | null;
  total_epochs: number; total_steps: number; best_epoch: number | null;
  training_duration_seconds: number | null; created_at: string;
}
interface LogEntry {
  epoch: number; step: number; train_loss: number; val_loss: number | null;
  learning_rate: number; grad_norm?: number | null; elapsed_seconds?: number; timestamp: string;
}
/**
 * Nach dem letzten Schritt haengt das Training Abschlusszeilen an — gleicher
 * Step, Durchschnitts-Loss und die Start-Lernrate aus der Konfiguration. In
 * der LR-Kurve sprang die Linie dadurch am Ende senkrecht aufs Maximum.
 * Behalten wird je Step die erste Zeile; ein spaeter nachgereichter Val-Loss
 * wird uebernommen.
 */
export function stepLogs<T extends { step: number; val_loss: number | null }>(logs: T[]): T[] {
  const out: T[] = [];
  for (const l of logs) {
    const last = out[out.length - 1];
    if (last && l.step <= last.step) {
      if (last.val_loss == null && l.val_loss != null && l.step === last.step) {
        out[out.length - 1] = { ...last, val_loss: l.val_loss };
      }
      continue;
    }
    out.push(l);
  }
  return out;
}

interface EpochSummary {
  epoch: number; avg_train_loss: number | null; min_train_loss: number | null;
  max_train_loss: number | null; val_loss: number | null; duration_seconds: number; steps: number;
}
interface VersionDetails {
  id: string; model_id: string; version_name: string; version_number: number;
  path: string; size_bytes: number; file_count: number; created_at: string;
  is_root: boolean; parent_version_id: string | null;
}
interface FullTrainingData {
  exported_at: string; training_summary: Record<string, any>; config: Record<string, any>;
  hardware: Record<string, any>; model_info: Record<string, any>; dataset_info: Record<string, any>;
  epoch_summaries: EpochSummary[]; step_logs: LogEntry[]; derived_stats: Record<string, any>;
  /** Fehlt bei Läufen aus älteren Versionen — dann wird die Karte ausgeblendet. */
  classification_metrics?: {
    accuracy?: number | null; f1?: number | null;
    precision?: number | null; recall?: number | null;
  } | null;
  /** Nur bei Objekterkennung (YOLO); fehlt bei Läufen aus älteren Versionen. */
  detection_metrics?: {
    map50?: number | null; map50_95?: number | null;
    precision?: number | null; recall?: number | null;
  } | null;
  /** Aufgabenspezifische Zahlen (Perplexitaet, WER, ROUGE, Recall@k …). */
  task_metrics?: Record<string, number> | null;
}
interface AIAnalysisReport { version_id: string; report_text: string; provider: string; model: string; generated_at: string; /** Sprache bei der Erstellung; fehlt bei Berichten aus älteren Versionen. */ language?: Language | null; }
interface ChatMessage { role: 'user' | 'assistant'; content: string; }
interface MetricsTemplate { id: string; name: string; description: string; config: Record<string, any>; created_at: string; source: string; }

// (imports moved to top)

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

function formatDuration(s: number | null) {
  if (!s) return '-';
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${sec}s` : `${sec}s`;
}
function formatDate(d: string, language: Language) {
  return new Date(d).toLocaleDateString(language === 'en' ? 'en-GB' : 'de-DE', { day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' });
}
/**
 * derived_stats kommt als Record<string, any> aus dem Backend – einzelne Werte
 * sind dort `null`. Ein reiner `!== undefined`-Check lässt die durch und die
 * Kachel rendert dann „null%“ bzw. bleibt leer. Nur echte Zahlen zählen.
 */
function asFiniteNumber(value: unknown): number | null {
  const n = typeof value === 'string' ? Number(value) : value;
  return typeof n === 'number' && Number.isFinite(n) ? n : null;
}
function formatBytes(b: number) {
  if (!b) return '0 B';
  const k = 1024, s = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(b) / Math.log(k));
  return parseFloat((b / Math.pow(k, i)).toFixed(2)) + ' ' + s[i];
}
/**
 * Parameter, die aus einer KI-Antwort übernommen werden dürfen — gruppiert
 * nach erwartetem Typ. Der Typ gehört zur Prüfung dazu: eine reine
 * Namens-Whitelist ließ „Bei fp16: die Hardware …“ als { fp16: 'die' }
 * durch, und das landete dann in der Trainings-Config.
 */
/**
 * Abgeleitet aus SETTABLE_CONFIG — bewusst dieselbe Quelle, die das Training
 * beim Uebernehmen benutzt (coercePatchFromRecord). Vorher waren es zwei
 * getrennte Listen, und nur ihre Schnittmenge kam wirklich an: Empfehlungen
 * wie "optimizer: sgd" oder "dropout: 0" wurden hier erkannt, beim Anwenden
 * aber stillschweigend verworfen — bzw. umgekehrt.
 */
const NUMERIC_PARAM_KEYS = new Set(
  Object.entries(SETTABLE_CONFIG).filter(([, m]) => m.type === 'int' || m.type === 'float').map(([k]) => k),
);
const BOOLEAN_PARAM_KEYS = new Set(
  Object.entries(SETTABLE_CONFIG).filter(([, m]) => m.type === 'bool').map(([k]) => k),
);
/** Bei String-Parametern reicht „sieht aus wie ein Wort“ nicht — nur bekannte Bezeichner. */
const ENUM_PARAM_VALUES: Record<string, Set<string>> = Object.fromEntries(
  Object.entries(SETTABLE_CONFIG)
    .filter(([, m]) => m.type === 'enum')
    .map(([k, m]) => [k, new Set(m.values ?? [])]),
);
/**
 * Freitext-Felder (z.B. lora_target_modules) werden nur aus echtem JSON
 * uebernommen. Die Inline-Heuristik wuerde sonst jedes Wort hinter einem
 * Doppelpunkt als Wert durchwinken.
 */
const TEXT_PARAM_KEYS = new Set(
  Object.entries(SETTABLE_CONFIG).filter(([, m]) => m.type === 'text').map(([k]) => k),
);
const RECOMMENDABLE_PARAM_KEYS = new Set<string>(Object.keys(SETTABLE_CONFIG));

function coerceParamValue(raw: string): unknown {
  const v = raw.trim().replace(/^["'`]|["'`]$/g, '').replace(/[.,;]$/, '');
  if (/^(true|false)$/i.test(v)) return v.toLowerCase() === 'true';
  if (v !== '' && !Number.isNaN(Number(v))) return Number(v);
  return v;
}

function isValidParamValue(key: string, value: unknown): boolean {
  if (NUMERIC_PARAM_KEYS.has(key)) return typeof value === 'number' && Number.isFinite(value);
  if (BOOLEAN_PARAM_KEYS.has(key)) return typeof value === 'boolean';
  if (TEXT_PARAM_KEYS.has(key)) return typeof value === 'string' && value.trim().length > 0 && value.length <= 200;
  const allowed = ENUM_PARAM_VALUES[key];
  return allowed !== undefined && typeof value === 'string' && allowed.has(value.toLowerCase());
}

function pickKnownParams(obj: Record<string, unknown>): Record<string, unknown> | null {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(obj)) {
    const key = k.toLowerCase();
    if (!RECOMMENDABLE_PARAM_KEYS.has(key)) continue;
    // Modelle schreiben Zahlen gern als String ("epochs": "5").
    const value = typeof v === 'string' ? coerceParamValue(v) : v;
    if (isValidParamValue(key, value)) out[key] = value;
  }
  return Object.keys(out).length > 0 ? out : null;
}

/**
 * Überschrift des Empfehlungs-Abschnitts (siehe buildAnalysisSystemPrompt):
 * „## Empfohlene Parameter …“ bzw. „## Recommended Parameters …“.
 */
const RECOMMENDATION_HEADING = /^[ \t]{0,3}(?:#{1,6}[ \t]+|\*\*)[^\n]*(?:empfohlen|empfehlung|recommend|suggested)/im;

/** Wendet alle Such-Strategien auf einen Textausschnitt an. */
function extractParamsFrom(text: string): Record<string, unknown> | null {
  // 1.-3. Echtes JSON (Code-Block, freistehend oder am Token-Limit
  // abgeschnitten) — dieselbe Logik nutzt der Trainings-Assistent.
  const raw = findLastJsonObject(text);
  if (raw) {
    const picked = pickKnownParams(raw);
    if (picked) return picked;
  }

  // 4. Inline-Paare: `epochs=5`, epochs = 5, **epochs**: 5 …
  // Markdown-Auszeichnung vorher entfernen, damit "**epochs**: 5" greift.
  const plain = text.replace(/[*`]/g, '');
  const inline: Record<string, unknown> = {};
  // Anfuehrungszeichen im Wert zulassen ("optimizer": "sgd") — coerceParamValue
  // streift sie ab. Unsinnige Treffer faengt isValidParamValue ohnehin weg.
  const pairRe = /([a-z_][a-z0-9_]*)\s*[=:]\s*("[^"]*"|'[^']*'|[^\s,;)}"'`*]+)/gi;
  for (const m of plain.matchAll(pairRe)) {
    const key = m[1].toLowerCase();
    if (!RECOMMENDABLE_PARAM_KEYS.has(key) || TEXT_PARAM_KEYS.has(key)) continue;
    const value = coerceParamValue(m[2]);
    if (isValidParamValue(key, value)) inline[key] = value; // letzter Treffer gewinnt
  }
  return Object.keys(inline).length > 0 ? inline : null;
}

/**
 * Holt die empfohlenen Trainings-Parameter aus einem KI-Bericht.
 *
 * Früher wurde ausschließlich ein geschlossener ```json-Block akzeptiert.
 * Antworten, die die Werte inline als `epochs=5` nannten — oder deren
 * Code-Fence nicht geschlossen war — lieferten dadurch keinen
 * „Übernehmen“-Button, obwohl die Werte klar dastanden.
 *
 * Wichtig ist dabei, *welche* Werte gewonnen werden: ein Bericht nennt fast
 * immer zuerst den kritisierten Ist-Zustand („lief mit epochs=8 … zu
 * aggressiv“) und erst danach die Empfehlung. Deshalb wird zuerst nur der
 * Empfehlungs-Abschnitt durchsucht, und innerhalb eines Ausschnitts gewinnt
 * der letzte Treffer — sonst übernimmt der Button genau die Werte, von denen
 * die KI gerade abgeraten hat.
 */
export function extractAIRecommendedParams(reportText: string): Record<string, unknown> | null {
  const heading = reportText.match(RECOMMENDATION_HEADING);
  if (heading?.index !== undefined) {
    const fromSection = extractParamsFrom(reportText.slice(heading.index));
    if (fromSection) return fromSection;
  }
  return extractParamsFrom(reportText);
}
/**
 * Wie viele Epochen-Zeilen der KI-Prompt hoechstens enthaelt.
 *
 * Der Kontext soll mit dem Budget wachsen: bei "Minimal" reicht ein grober
 * Verlauf, bei "Unlimited" darf die KI jede Epoche sehen.
 */
export function epochLineBudget(budget: TokenBudget): number {
  switch (budget) {
    case 'minimal':   return 12;
    case 'balanced':  return 20;
    case 'quality':   return 30;
    case 'max':       return 60;
    default:          return 200;
  }
}

/**
 * Reduziert eine Epochenliste auf hoechstens `max` Eintraege: Anfang und Ende
 * bleiben vollstaendig (dort passiert das Interessante), die Mitte wird
 * gleichmaessig ausgeduennt. Die Reihenfolge bleibt erhalten.
 */
export function sampleEpochs<T>(list: T[], max: number): T[] {
  if (list.length <= max || max < 4) return list.length <= max ? list : list.slice(-max);
  const head = list.slice(0, 3);
  const tail = list.slice(-5);
  const middle = list.slice(3, list.length - 5);
  const slots = max - head.length - tail.length;
  const step = middle.length / slots;
  const picked: T[] = [];
  for (let i = 0; i < slots; i++) picked.push(middle[Math.floor(i * step)]);
  return [...head, ...picked, ...tail];
}

function niceY(min: number, max: number, ticks = 4): number[] {
  const range = max - min || 1; const step = range / ticks; const result: number[] = [];
  for (let i = 0; i <= ticks; i++) result.push(min + i * step);
  return result;
}

// ─── Smoothing: Simple Moving Average ────────────────────────────────────
function smoothArray(arr: number[], windowSize: number = 3): number[] {
  if (windowSize < 1) return arr;
  const result: number[] = [];
  const hw = Math.floor(windowSize / 2);
  for (let i = 0; i < arr.length; i++) {
    const start = Math.max(0, i - hw);
    const end = Math.min(arr.length, i + hw + 1);
    const window = arr.slice(start, end);
    result.push(window.reduce((a, b) => a + b, 0) / window.length);
  }
  return result;
}

// ─── PNG Export ──────────────────────────────────────────────────────────
async function downloadSvgAsPng(svgElement: SVGSVGElement, filename: string = 'chart.png'): Promise<void> {
  return new Promise((resolve, reject) => {
    try {
      const rect = svgElement.getBoundingClientRect();
      const width = Math.ceil(rect.width) || 560;
      const height = Math.ceil(rect.height) || 220;

      const svgClone = svgElement.cloneNode(true) as SVGSVGElement;
      svgClone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
      svgClone.setAttribute('width', width.toString());
      svgClone.setAttribute('height', height.toString());
      svgClone.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svgClone.removeAttribute('style');
      svgClone.setAttribute('style', `background-color: #1e293b; width: ${width}px; height: ${height}px;`);

      const svgString = new XMLSerializer().serializeToString(svgClone);
      let finalSvg = svgString;
      if (!finalSvg.includes('xmlns')) {
        finalSvg = finalSvg.replace(/^<svg/, '<svg xmlns="http://www.w3.org/2000/svg"');
      }

      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) { reject(new Error('Canvas context nicht verfügbar')); return; }

      ctx.fillStyle = '#1e293b';
      ctx.fillRect(0, 0, width, height);

      try {
        const img = new Image();
        const blob = new Blob([finalSvg], { type: 'image/svg+xml;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        let loaded = false;
        const timeout = setTimeout(() => {
          if (!loaded) {
            URL.revokeObjectURL(url);
            try {
              const encoded = 'data:image/svg+xml;base64,' + btoa(finalSvg);
              const img2 = new Image();
              img2.onload = () => drawAndSave(img2, ctx, canvas, width, height, filename, resolve, reject);
              img2.onerror = () => reject(new Error('SVG Bild konnte nicht geladen werden'));
              img2.src = encoded;
            } catch (e) { reject(new Error(`Base64 Fehler: ${String(e)}`)); }
          }
        }, 2000);
        img.onload = () => { loaded = true; clearTimeout(timeout); URL.revokeObjectURL(url); drawAndSave(img, ctx, canvas, width, height, filename, resolve, reject); };
        img.onerror = () => { loaded = true; clearTimeout(timeout); URL.revokeObjectURL(url); };
        img.src = url;
      } catch (e) { reject(new Error(`SVG Zeichnung fehlgeschlagen: ${String(e)}`)); }
    } catch (err) { reject(new Error(`Export Error: ${String(err)}`)); }
  });
}

function drawAndSave(
  img: HTMLImageElement,
  ctx: CanvasRenderingContext2D,
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  filename: string,
  resolve: (value: void) => void,
  reject: (reason?: any) => void
) {
  try {
    ctx.drawImage(img, 0, 0, width, height);
    canvas.toBlob((blob) => {
      if (!blob) { reject(new Error('PNG Erstellung fehlgeschlagen')); return; }
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url; link.download = filename;
      document.body.appendChild(link); link.click();
      setTimeout(() => { document.body.removeChild(link); URL.revokeObjectURL(url); resolve(); }, 100);
    }, 'image/png', 1.0);
  } catch (err) { reject(new Error(`Canvas Fehler: ${String(err)}`)); }
}

// ─────────────────────────────────────────────────────────────────────────────
// Chart Components – vollständige SVG-Charts mit Y-Achse, Fills, Epoch-Marker
// ─────────────────────────────────────────────────────────────────────────────

// ── 1. Großer Loss-Verlauf (Step-Level, Train + Val parallel) ────────────────

function BigLossChart({ logs, label, enableSmoothing = false }: { logs: LogEntry[]; label: string; enableSmoothing?: boolean }) {
  const { success, error } = useNotification();
  const { t } = useLanguage();
  const [hoveredStep, setHoveredStep] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  if (logs.length < 2) return null;
  const W = 560; const H = 200;
  const PAD = { l: 56, r: 16, t: 18, b: 36 };
  const iW = W - PAD.l - PAD.r, iH = H - PAD.t - PAD.b;
  let trains = logs.map(l => l.train_loss);
  let valArr = logs.map(l => l.val_loss).filter((v): v is number => v != null);

  if (enableSmoothing && logs.length > 5) {
    trains = smoothArray(trains, Math.max(3, Math.floor(logs.length / 20)));
    if (valArr.length > 5) {
      const valWithNulls = logs.map(l => l.val_loss ?? 0);
      const smoothedVal = smoothArray(valWithNulls, Math.max(3, Math.floor(logs.length / 20)));
      valArr = smoothedVal.filter((_, i) => logs[i].val_loss != null);
    }
  }

  const all = [...trains, ...valArr];
  const minV = Math.min(...all) * 0.97, maxV = Math.max(...all) * 1.03;
  const toX = (i: number) => PAD.l + (i / Math.max(logs.length - 1, 1)) * iW;
  const toY = (v: number) => PAD.t + iH - ((v - minV) / (maxV - minV)) * iH;
  const trainPath = logs.map((l, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(l.train_loss).toFixed(1)}`).join(' ');
  const trainArea = `${trainPath} L${toX(logs.length - 1).toFixed(1)},${(PAD.t + iH).toFixed(1)} L${PAD.l},${(PAD.t + iH).toFixed(1)} Z`;
  const valPts = logs.filter(l => l.val_loss != null);
  const valPath = valPts.map((l, idx) => `${idx === 0 ? 'M' : 'L'}${toX(logs.indexOf(l)).toFixed(1)},${toY(l.val_loss!).toFixed(1)}`).join(' ');
  const epochChanges = logs.map((l, i) => ({ i, epoch: l.epoch })).filter((x, idx) => idx > 0 && x.epoch !== logs[idx - 1].epoch);
  const yTicks = niceY(minV, maxV, 4);
  const last = logs[logs.length - 1];
  const hoveredLog = hoveredStep !== null && hoveredStep >= 0 && hoveredStep < logs.length ? logs[hoveredStep] : null;

  const handleDownload = async () => {
    if (!svgRef.current) { error(t('common.error'), t('analysisPanel.charts.common.chartMissing')); return; }
    try {
      await downloadSvgAsPng(svgRef.current, 'loss-chart.png');
      success(t('analysisPanel.charts.common.downloadedTitle'), 'loss-chart.png');
    } catch (err) { error(t('common.error'), String(err)); }
  };

  return (
    <div className="bg-white/5 rounded-xl border border-white/10 p-4 col-span-full">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <span className="text-sm font-semibold text-gray-300">{label}</span>
          {enableSmoothing && (
            <span className="text-xs px-2 py-0.5 rounded-full bg-blue-500/20 text-blue-300 border border-blue-500/30 inline-flex items-center gap-1.5">
              <RefreshCw className="w-3.5 h-3.5" />
              {t('analysisPanel.charts.bigLoss.smoothingBadge')}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-5 text-xs text-gray-400">
            <div className="flex items-center gap-1.5"><div className="w-4 h-0.5 bg-output rounded" /><span>{t('analysisPanel.charts.bigLoss.legendTrain')}</span></div>
            {valArr.length > 0 && <div className="flex items-center gap-1.5"><div className="w-5 border-t border-dashed border-purple-400" /><span>{t('analysisPanel.charts.bigLoss.legendVal')}</span></div>}
          </div>
          <button onClick={handleDownload} className="p-1.5 text-gray-400 hover:text-white hover:bg-white/10 rounded-lg transition-all" title={t('analysisPanel.charts.bigLoss.exportTooltip')}>
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full relative" style={{ height: 220 }}
        onMouseMove={(e) => {
          const svg = e.currentTarget;
          const rect = svg.getBoundingClientRect();
          const x = (e.clientX - rect.left) / rect.width * W;
          const step = Math.round(Math.max(0, Math.min(logs.length - 1, (x - PAD.l) / iW * (logs.length - 1))));
          setHoveredStep(step);
        }}
        onMouseLeave={() => setHoveredStep(null)}
      >
        <defs>
          <linearGradient id="trainFillBig" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--ft-out)" stopOpacity="0.22" />
            <stop offset="100%" stopColor="var(--ft-out)" stopOpacity="0.01" />
          </linearGradient>
        </defs>
        {yTicks.map((v, i) => {
          const y = toY(v);
          return (
            <g key={i}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y} y2={y} stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
              <text x={PAD.l - 6} y={y + 3.5} textAnchor="end" fill="rgba(255,255,255,0.3)" fontSize="9.5">{v.toFixed(3)}</text>
            </g>
          );
        })}
        {epochChanges.map(({ i, epoch }) => (
          <g key={epoch}>
            <line x1={toX(i)} x2={toX(i)} y1={PAD.t} y2={PAD.t + iH} stroke="rgba(255,255,255,0.1)" strokeWidth="1" strokeDasharray="4,3" />
            <text x={toX(i)} y={H - 6} textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="9">E{epoch}</text>
          </g>
        ))}
        <path d={trainArea} fill="url(#trainFillBig)" />
        <path d={trainPath} fill="none" stroke="var(--ft-out)" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
        {valArr.length > 1 && <path d={valPath} fill="none" stroke="var(--ft-accent-text)" strokeWidth="2" strokeDasharray="6,3" strokeLinejoin="round" strokeLinecap="round" />}
        <circle cx={toX(logs.length - 1)} cy={toY(last.train_loss)} r="4.5" fill="var(--ft-out)" stroke="rgba(0,0,0,0.5)" strokeWidth="1.5" />
        {last.val_loss != null && <circle cx={toX(logs.length - 1)} cy={toY(last.val_loss)} r="4" fill="var(--ft-accent-text)" stroke="rgba(0,0,0,0.5)" strokeWidth="1.5" />}
        {hoveredLog && (
          <>
            <circle cx={toX(logs.indexOf(hoveredLog))} cy={toY(hoveredLog.train_loss)} r="5.5" fill="none" stroke="var(--ft-out)" strokeWidth="2" opacity="0.6" />
            {hoveredLog.val_loss != null && <circle cx={toX(logs.indexOf(hoveredLog))} cy={toY(hoveredLog.val_loss)} r="5.5" fill="none" stroke="var(--ft-accent-text)" strokeWidth="2" opacity="0.6" />}
          </>
        )}
            <text x={PAD.l} y={H - 6} textAnchor="start" fill="rgba(255,255,255,0.2)" fontSize="9">{t('analysisPanel.charts.bigLoss.stepStart')}</text>
        <text x={W - PAD.r} y={H - 6} textAnchor="end" fill="rgba(255,255,255,0.2)" fontSize="9">{t('analysisPanel.charts.bigLoss.stepEnd').replace('{n}', String(last.step))}</text>
      </svg>
      <div className="grid grid-cols-2 gap-2 mt-3 text-xs">
        <div className="bg-emerald-500/10 border border-emerald-500/20 rounded-lg p-2.5 flex items-center justify-between">
          <span className="text-gray-400">{t('analysisPanel.charts.bigLoss.legendTrain')}</span>
          <span className="text-output-text font-mono font-semibold">{trains[0]?.toFixed(4)} → {trains[trains.length - 1]?.toFixed(4)}</span>
        </div>
        {valArr.length > 0 && (
          <div className="bg-purple-500/10 border border-purple-500/20 rounded-lg p-2.5 flex items-center justify-between">
            <span className="text-gray-400">{t('analysisPanel.charts.bigLoss.legendVal')}</span>
            <span className="text-purple-400 font-mono font-semibold">{valArr[0]?.toFixed(4)} → {valArr[valArr.length - 1]?.toFixed(4)}</span>
          </div>
        )}
      </div>
      {hoveredLog && (
        <div className="mt-3 p-2.5 bg-slate-900/40 border border-slate-700/50 rounded-lg flex items-center gap-3 text-xs">
          <div className="flex-1">
            <div className="text-gray-400 font-semibold">{t('analysisPanel.charts.bigLoss.hoverEpoch').replace('{step}', String(hoveredLog.step)).replace('{epoch}', String(hoveredLog.epoch))}</div>
            <div className="text-gray-500 text-xs mt-0.5">{t('analysisPanel.charts.bigLoss.hoverTrainLoss')} <span className="text-output-text font-mono">{hoveredLog.train_loss.toFixed(4)}</span></div>
            {hoveredLog.val_loss != null && <div className="text-gray-500 text-xs">{t('analysisPanel.charts.bigLoss.hoverValLoss')} <span className="text-purple-400 font-mono">{hoveredLog.val_loss.toFixed(4)}</span></div>}
            {hoveredLog.learning_rate > 0 && <div className="text-gray-500 text-xs">{t('analysisPanel.charts.bigLoss.hoverLr')} <span className="text-blue-400 font-mono">{hoveredLog.learning_rate.toExponential(2)}</span></div>}
          </div>
        </div>
      )}
    </div>
  );
}

// ── 2. Epoch-Level: Train + Val Doppellinien mit Dots ────────────────────────

function EpochLossLineChart({ summaries, enableSmoothing = false }: { summaries: EpochSummary[]; enableSmoothing?: boolean }) {
  const { success, error } = useNotification();
  const { t } = useLanguage();
  const svgRef = useRef<SVGSVGElement>(null);
  if (!summaries.length) return null;
  const W = 560; const H = 180;
  const PAD = { l: 56, r: 16, t: 18, b: 36 };
  const iW = W - PAD.l - PAD.r, iH = H - PAD.t - PAD.b;
  let trains = summaries.map(s => s.avg_train_loss ?? 0);
  let valPts = summaries.filter(s => s.val_loss != null);
  let valArr = valPts.map(s => s.val_loss!);

  if (enableSmoothing && summaries.length > 3) {
    trains = smoothArray(trains, Math.max(3, Math.floor(summaries.length / 3)));
    if (valArr.length > 3) {
      valArr = smoothArray(valArr, Math.max(3, Math.floor(valArr.length / 3)));
    }
  }

  const all = [...trains, ...valArr];
  const minV = Math.min(...all) * 0.96, maxV = Math.max(...all) * 1.04;
  const toX = (i: number, total: number) => PAD.l + (i / Math.max(total - 1, 1)) * iW;
  const toY = (v: number) => PAD.t + iH - ((v - minV) / (maxV - minV)) * iH;
  const trainPath = trains.map((v, i) => `${i === 0 ? 'M' : 'L'}${toX(i, trains.length).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
  const valPath = valPts.map((s, i) => {
    const xi = summaries.findIndex(x => x.epoch === s.epoch);
    return `${i === 0 ? 'M' : 'L'}${toX(xi, summaries.length).toFixed(1)},${toY(s.val_loss!).toFixed(1)}`;
  }).join(' ');
  const trainArea = `${trainPath} L${toX(trains.length - 1, trains.length).toFixed(1)},${(PAD.t + iH).toFixed(1)} L${PAD.l},${(PAD.t + iH).toFixed(1)} Z`;
  const yTicks = niceY(minV, maxV, 4);

  const handleDownload = async () => {
    if (!svgRef.current) { error(t('common.error'), t('analysisPanel.charts.common.chartMissing')); return; }
    try {
      await downloadSvgAsPng(svgRef.current, 'epoch-loss-chart.png');
      success(t('analysisPanel.charts.common.downloadedTitle'), 'epoch-loss-chart.png');
    } catch (err) { error(t('common.error'), String(err)); }
  };

  return (
    <div className="bg-white/5 rounded-xl border border-white/10 p-4">
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-medium text-gray-300">{t('analysisPanel.charts.epochLoss.title')}</span>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-4 text-xs text-gray-400">
            <div className="flex items-center gap-1.5"><div className="w-3 h-0.5 bg-blue-400 rounded" /><span>{t('analysisPanel.charts.epochLoss.legendTrain')}</span></div>
            {valArr.length > 0 && <div className="flex items-center gap-1.5"><div className="w-3 h-0.5 bg-emerald-400 rounded" /><span>{t('analysisPanel.charts.epochLoss.legendVal')}</span></div>}
          </div>
          <button onClick={handleDownload} className="p-1.5 text-gray-400 hover:text-white hover:bg-white/10 rounded-lg transition-all" title={t('analysisPanel.charts.epochLoss.exportTooltip')}>
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: 200 }}>
        <defs>
          <linearGradient id="epochTrainFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#60a5fa" stopOpacity="0.2" />
            <stop offset="100%" stopColor="#60a5fa" stopOpacity="0.01" />
          </linearGradient>
        </defs>
        {yTicks.map((v, i) => {
          const y = toY(v);
          return (
            <g key={i}>
              <line x1={PAD.l} x2={W - PAD.r} y1={y} y2={y} stroke="rgba(255,255,255,0.06)" strokeWidth="1" />
              <text x={PAD.l - 6} y={y + 3.5} textAnchor="end" fill="rgba(255,255,255,0.3)" fontSize="9.5">{v.toFixed(3)}</text>
            </g>
          );
        })}
        {summaries.map((s, i) => (
          <text key={i} x={toX(i, summaries.length)} y={H - 6} textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="9">E{s.epoch}</text>
        ))}
        <path d={trainArea} fill="url(#epochTrainFill)" />
        <path d={trainPath} fill="none" stroke="#60a5fa" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
        {valArr.length > 0 && <path d={valPath} fill="none" stroke="#34d399" strokeWidth="2" strokeDasharray="6,3" strokeLinejoin="round" strokeLinecap="round" />}
        {trains.map((v, i) => <circle key={i} cx={toX(i, trains.length)} cy={toY(v)} r="3.5" fill="#60a5fa" stroke="rgba(0,0,0,0.4)" strokeWidth="1" />)}
        {valPts.map((s, i) => {
          const xi = summaries.findIndex(x => x.epoch === s.epoch);
          return <circle key={i} cx={toX(xi, summaries.length)} cy={toY(s.val_loss!)} r="3.5" fill="#34d399" stroke="rgba(0,0,0,0.4)" strokeWidth="1" />;
        })}
      </svg>
    </div>
  );
}

// ── 3. Overfitting-Gap (Val – Train über Epochen) ────────────────────────────

/** Ein Urteil fuer Kachel und Indikator — vorher meldete die Kachel 47 % in
 *  Warnfarbe, waehrend der Indikator darunter "kein Overfitting" sagte. */
function isOverfittingTrend(summaries: EpochSummary[]): boolean | null {
  const paired = summaries.filter(s => s.val_loss != null && s.avg_train_loss != null);
  if (paired.length < 2) return null;
  const gaps = paired.map(s => s.val_loss! - s.avg_train_loss!);
  const maxG = Math.max(...gaps.map(Math.abs), 0.001) * 1.2;
  return gaps[gaps.length - 1] > maxG * 0.35;
}

function OverfittingGapChart({ summaries }: { summaries: EpochSummary[] }) {
  const { success, error } = useNotification();
  const { t } = useLanguage();
  const svgRef = useRef<SVGSVGElement>(null);
  const paired = summaries.filter(s => s.val_loss != null && s.avg_train_loss != null);
  if (paired.length < 2) return null;
  const gaps = paired.map(s => s.val_loss! - s.avg_train_loss!);
  const maxG = Math.max(...gaps.map(Math.abs), 0.001) * 1.2;
  const W = 400; const H = 140;
  const PAD = { l: 52, r: 12, t: 16, b: 32 };
  const iW = W - PAD.l - PAD.r, iH = H - PAD.t - PAD.b;
  const midY = PAD.t + iH / 2;
  const toX = (i: number) => PAD.l + (i / Math.max(gaps.length - 1, 1)) * iW;
  const toY = (v: number) => midY - (v / maxG) * (iH / 2);
  const linePath = gaps.map((v, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${toX(gaps.length - 1).toFixed(1)},${midY} L${PAD.l},${midY} Z`;
  const isOverfitting = isOverfittingTrend(summaries);

  const handleDownload = async () => {
    if (!svgRef.current) { error(t('common.error'), t('analysisPanel.charts.common.chartMissing')); return; }
    try {
      await downloadSvgAsPng(svgRef.current, 'overfitting-gap-chart.png');
      success(t('analysisPanel.charts.common.downloadedTitle'), 'overfitting-gap-chart.png');
    } catch (err) { error(t('common.error'), String(err)); }
  };

  return (
    <div className={`rounded-xl border p-4 ${isOverfitting ? 'bg-amber-500/8 border-amber-500/25' : 'bg-white/5 border-white/10'}`}>
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-medium text-gray-300 flex items-center gap-2">
          {t('analysisPanel.charts.overfitting.title')}
          {isOverfitting && (
            <span className="text-xs px-2 py-0.5 bg-amber-500/20 text-amber-400 border border-amber-500/30 rounded-full inline-flex items-center gap-1.5">
              <AlertTriangle className="w-3.5 h-3.5" />
              {t('analysisPanel.charts.overfitting.gapBadge')}
            </span>
          )}
        </span>
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-400">{t('analysisPanel.charts.overfitting.currentLabel')} <span className={isOverfitting ? 'text-amber-400 font-semibold' : 'text-gray-300'}>{gaps[gaps.length - 1] >= 0 ? '+' : ''}{gaps[gaps.length - 1].toFixed(4)}</span></span>
          <button onClick={handleDownload} className="p-1.5 text-gray-400 hover:text-white hover:bg-white/10 rounded-lg transition-all" title={t('analysisPanel.charts.overfitting.exportTooltip')}>
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: 160 }}>
        <defs>
          <linearGradient id="gapFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isOverfitting ? '#f59e0b' : '#34d399'} stopOpacity="0.28" />
            <stop offset="100%" stopColor={isOverfitting ? '#f59e0b' : '#34d399'} stopOpacity="0.02" />
          </linearGradient>
        </defs>
        <line x1={PAD.l} x2={W - PAD.r} y1={midY} y2={midY} stroke="rgba(255,255,255,0.18)" strokeWidth="1.5" />
        <text x={PAD.l - 6} y={midY + 3.5} textAnchor="end" fill="rgba(255,255,255,0.3)" fontSize="9">0</text>
        {[0.25, 0.75].map(f => (
          <g key={f}>
            <line x1={PAD.l} x2={W - PAD.r} y1={PAD.t + iH * f} y2={PAD.t + iH * f} stroke="rgba(255,255,255,0.05)" strokeWidth="1" />
            <text x={PAD.l - 6} y={PAD.t + iH * f + 3.5} textAnchor="end" fill="rgba(255,255,255,0.2)" fontSize="8.5">
              {f < 0.5 ? `+${(maxG * (1 - f * 2)).toFixed(3)}` : `−${(maxG * (f * 2 - 1)).toFixed(3)}`}
            </text>
          </g>
        ))}
        <path d={areaPath} fill="url(#gapFill)" />
        <path d={linePath} fill="none" stroke={isOverfitting ? '#f59e0b' : '#34d399'} strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
        {gaps.map((v, i) => <circle key={i} cx={toX(i)} cy={toY(v)} r="3" fill={isOverfitting ? '#f59e0b' : '#34d399'} stroke="rgba(0,0,0,0.4)" strokeWidth="1" />)}
        {paired.map((s, i) => <text key={i} x={toX(i)} y={H - 5} textAnchor="middle" fill="rgba(255,255,255,0.25)" fontSize="9">E{s.epoch}</text>)}
      </svg>
      <p className="text-xs text-gray-500 mt-2">
        {isOverfitting
          ? t('analysisPanel.charts.overfitting.warningText')
          : t('analysisPanel.charts.overfitting.okText')}
      </p>
    </div>
  );
}

// ── 4. Loss-Verbesserung pro Epoche (ΔTrain als Balkendiagramm) ──────────────

function EpochImprovementChart({ summaries }: { summaries: EpochSummary[] }) {
  if (summaries.length < 2) return null;
  const { t } = useLanguage();
  const improvements = summaries.slice(1).map((s, i) => {
    const prev = summaries[i].avg_train_loss ?? 0, curr = s.avg_train_loss ?? 0;
    return { epoch: s.epoch, delta: prev - curr, pct: prev > 0 ? ((prev - curr) / prev) * 100 : 0 };
  });
  const maxDelta = Math.max(...improvements.map(x => Math.abs(x.delta)), 0.0001);
  return (
    <div className="bg-white/5 rounded-xl border border-white/10 p-4">
      <span className="text-sm font-medium text-gray-300 block mb-3">{t('analysisPanel.charts.epochImprovement.title')}</span>
      <div className="space-y-2">
        {improvements.map(x => {
          const isGood = x.delta > 0;
          const barPct = (Math.abs(x.delta) / maxDelta) * 100;
          return (
            <div key={x.epoch} className="flex items-center gap-3">
              <span className="text-xs text-gray-500 w-8 shrink-0">E{x.epoch}</span>
              <div className="flex-1 bg-white/5 rounded-full h-2.5 overflow-hidden">
                <div
                  className={`h-2.5 rounded-full transition-all ${isGood ? 'bg-gradient-to-r from-emerald-500 to-emerald-500' : 'bg-gradient-to-r from-red-500 to-red-500'}`}
                  style={{ width: `${barPct}%` }}
                />
              </div>
              <div className="flex items-center gap-1.5 w-28 justify-end">
                <span className={`text-xs font-mono font-semibold ${isGood ? 'text-emerald-400' : 'text-red-400'}`}>
                  {isGood ? '↓' : '↑'}{Math.abs(x.delta).toFixed(4)}
                </span>
                <span className="text-xs text-gray-600">({Math.abs(x.pct).toFixed(1)}%)</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ── 5. Learning Rate Schedule mit Warmup-Erkennung ───────────────────────────

function LrScheduleChart({ logs }: { logs: LogEntry[] }) {
  const { success, error } = useNotification();
  const { t } = useLanguage();
  const svgRef = useRef<SVGSVGElement>(null);
  const lrs = logs.filter(l => l.learning_rate > 0).map(l => l.learning_rate);
  if (lrs.length < 2) return null;
  const W = 400; const H = 130;
  const PAD = { l: 56, r: 12, t: 16, b: 30 };
  const iW = W - PAD.l - PAD.r, iH = H - PAD.t - PAD.b;
  const maxLr = Math.max(...lrs), minLr = Math.min(...lrs);
  const toX = (i: number) => PAD.l + (i / Math.max(lrs.length - 1, 1)) * iW;
  const toY = (v: number) => PAD.t + iH - ((v - minLr) / (maxLr - minLr || 1)) * iH;
  const linePath = lrs.map((v, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${toX(lrs.length - 1).toFixed(1)},${(PAD.t + iH).toFixed(1)} L${PAD.l},${(PAD.t + iH).toFixed(1)} Z`;
  const peakIdx = lrs.indexOf(maxLr);
  const hasWarmup = peakIdx > 0 && peakIdx < lrs.length * 0.4;

  const handleDownload = async () => {
    if (!svgRef.current) { error(t('common.error'), t('analysisPanel.charts.common.chartMissing')); return; }
    try {
      await downloadSvgAsPng(svgRef.current, 'lr-schedule-chart.png');
      success(t('analysisPanel.charts.common.downloadedTitle'), 'lr-schedule-chart.png');
    } catch (err) { error(t('common.error'), String(err)); }
  };

  return (
    <div className="bg-white/5 rounded-xl border border-white/10 p-4">
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-medium text-gray-300">{t('analysisPanel.charts.lrSchedule.title')}</span>
        <div className="flex items-center gap-3">
          <span className="text-xs text-gray-400 font-mono">{lrs[0]?.toExponential(2)} → {lrs[lrs.length - 1]?.toExponential(2)}</span>
          <button onClick={handleDownload} className="p-1.5 text-gray-400 hover:text-white hover:bg-white/10 rounded-lg transition-all" title={t('analysisPanel.charts.bigLoss.exportTooltip')}>
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: 150 }}>
        <defs>
          <linearGradient id="lrFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#a78bfa" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75].map(f => (
          <g key={f}>
            <line x1={PAD.l} x2={W - PAD.r} y1={PAD.t + iH * f} y2={PAD.t + iH * f} stroke="rgba(255,255,255,0.05)" strokeWidth="1" />
            <text x={PAD.l - 6} y={PAD.t + iH * f + 3.5} textAnchor="end" fill="rgba(255,255,255,0.25)" fontSize="8.5">
              {(minLr + (maxLr - minLr) * (1 - f)).toExponential(1)}
            </text>
          </g>
        ))}
        {hasWarmup && (
          <g>
            <line x1={toX(peakIdx)} x2={toX(peakIdx)} y1={PAD.t} y2={PAD.t + iH} stroke="rgba(251,191,36,0.4)" strokeWidth="1.5" strokeDasharray="4,3" />
            <text x={toX(peakIdx) + 4} y={PAD.t + 11} fill="rgba(251,191,36,0.6)" fontSize="8.5">{t('analysisPanel.charts.lrSchedule.warmupLabel')}</text>
          </g>
        )}
        <path d={areaPath} fill="url(#lrFill)" />
        <path d={linePath} fill="none" stroke="#a78bfa" strokeWidth="2.2" strokeLinejoin="round" strokeLinecap="round" />
        <text x={PAD.l} y={H - 6} textAnchor="start" fill="rgba(255,255,255,0.2)" fontSize="9">{t('analysisPanel.charts.lrSchedule.axisStart')}</text>
        <text x={W - PAD.r} y={H - 6} textAnchor="end" fill="rgba(255,255,255,0.2)" fontSize="9">{t('analysisPanel.charts.lrSchedule.axisEnd')}</text>
      </svg>
    </div>
  );
}

// ── 6. Gradient Norm mit Exploding-Gradient-Warnung ──────────────────────────

function GradNormChart({ logs }: { logs: LogEntry[] }) {
  const { success, error } = useNotification();
  const { t } = useLanguage();
  const svgRef = useRef<SVGSVGElement>(null);
  const norms = logs.filter(l => l.grad_norm != null).map(l => l.grad_norm!);
  if (!norms.length) return null;
  const W = 400; const H = 130;
  const PAD = { l: 52, r: 16, t: 16, b: 30 };
  const iW = W - PAD.l - PAD.r, iH = H - PAD.t - PAD.b;
  const maxN = Math.max(...norms, 1) * 1.1;
  const avgN = norms.reduce((a, b) => a + b, 0) / norms.length;
  const DANGER = 5.0;
  const hasSpike = maxN > DANGER;
  const toX = (i: number) => PAD.l + (i / Math.max(norms.length - 1, 1)) * iW;
  const toY = (v: number) => PAD.t + iH - (v / maxN) * iH;
  const linePath = norms.map((v, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${toX(norms.length - 1).toFixed(1)},${(PAD.t + iH).toFixed(1)} L${PAD.l},${(PAD.t + iH).toFixed(1)} Z`;
  const dangerY = toY(Math.min(DANGER, maxN));

  const handleDownload = async () => {
    if (!svgRef.current) { error(t('common.error'), t('analysisPanel.charts.common.chartMissing')); return; }
    try {
      await downloadSvgAsPng(svgRef.current, 'grad-norm-chart.png');
      success(t('analysisPanel.charts.common.downloadedTitle'), 'grad-norm-chart.png');
    } catch (err) { error(t('common.error'), String(err)); }
  };

  return (
    <div className={`rounded-xl border p-4 ${hasSpike ? 'bg-red-500/8 border-red-500/20' : 'bg-white/5 border-white/10'}`}>
      <div className="flex items-center justify-between mb-3">
        <span className="text-sm font-medium text-gray-300 flex items-center gap-2">
          {t('analysisPanel.charts.gradNorm.title')}
          {hasSpike && (
            <span className="text-xs px-2 py-0.5 bg-red-500/20 text-red-400 border border-red-500/30 rounded-full inline-flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5" />
              {t('analysisPanel.charts.gradNorm.spikeBadge')}
            </span>
          )}
        </span>
        <div className="flex items-center gap-3">
          <span className="text-xs text-gray-400">{t('analysisPanel.charts.gradNorm.maxLabel')} <span className={hasSpike ? 'text-red-400 font-semibold' : 'text-gray-300'}>{Math.max(...norms).toFixed(3)}</span> · {t('analysisPanel.charts.gradNorm.avgLabel')} {avgN.toFixed(3)}</span>
          <button onClick={handleDownload} className="p-1.5 text-gray-400 hover:text-white hover:bg-white/10 rounded-lg transition-all" title={t('analysisPanel.charts.gradNorm.exportTooltip')}>
            <Download className="w-4 h-4" />
          </button>
        </div>
      </div>
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ height: 150 }}>
        <defs>
          <linearGradient id="gradFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={hasSpike ? '#ef4444' : '#f59e0b'} stopOpacity="0.25" />
            <stop offset="100%" stopColor={hasSpike ? '#ef4444' : '#f59e0b'} stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75].map(f => (
          <g key={f}>
            <line x1={PAD.l} x2={W - PAD.r} y1={PAD.t + iH * f} y2={PAD.t + iH * f} stroke="rgba(255,255,255,0.05)" strokeWidth="1" />
            <text x={PAD.l - 6} y={PAD.t + iH * f + 3.5} textAnchor="end" fill="rgba(255,255,255,0.25)" fontSize="8.5">
              {(maxN * (1 - f)).toFixed(2)}
            </text>
          </g>
        ))}
        {DANGER <= maxN && (
          <g>
            <line x1={PAD.l} x2={W - PAD.r} y1={dangerY} y2={dangerY} stroke="rgba(239,68,68,0.5)" strokeWidth="1.5" strokeDasharray="5,3" />
            <text x={W - PAD.r + 2} y={dangerY + 3} fill="rgba(239,68,68,0.7)" fontSize="8.5">5.0</text>
          </g>
        )}
        <path d={areaPath} fill="url(#gradFill)" />
        <path d={linePath} fill="none" stroke={hasSpike ? '#ef4444' : '#f59e0b'} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
      </svg>
      {hasSpike && <p className="text-xs text-red-400/80 mt-2 inline-flex items-start gap-2"><Zap className="w-4 h-4 flex-shrink-0 mt-0.5" />{t('analysisPanel.charts.gradNorm.spikeWarning')}</p>}
    </div>
  );
}

// ── 7. Epoch-Dauer als horizontale Balken ────────────────────────────────────

function EpochDurationBar({ summaries }: { summaries: EpochSummary[] }) {
  const { t } = useLanguage();
  if (!summaries.length) return null;
  const durations = summaries.map(s => s.duration_seconds);
  const maxDur = Math.max(...durations);
  return (
    <div className="bg-white/5 rounded-xl border border-white/10 p-4">
      <span className="text-sm font-medium text-gray-300 block mb-3">{t('analysisPanel.charts.epochDuration.title')}</span>
      <div className="space-y-1.5">
        {summaries.map(s => (
          <div key={s.epoch} className="flex items-center gap-3">
            <span className="text-xs text-gray-500 w-8 shrink-0">E{s.epoch}</span>
            <div className="flex-1 bg-white/5 rounded-full h-2">
              <div className="h-2 rounded-full bg-gradient-to-r from-[var(--ft-accent)] to-[var(--ft-accent)] transition-all" style={{ width: `${(s.duration_seconds / maxDur) * 100}%` }} />
            </div>
            <span className="text-xs text-gray-400 w-14 text-right">{formatDuration(s.duration_seconds)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Report Renderer
// ─────────────────────────────────────────────────────────────────────────────

export function ReportText({ text }: { text: string }) {
  // Der Berichtstext kommt vom Sprachmodell und wird als HTML eingesetzt.
  // Ohne Escaping würde darin enthaltenes Markup direkt ausgeführt.
  const escapeHtml = (input: string): string =>
    input
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  // Inline-Code stand vorher mit sichtbaren Backticks im Chat (`p = 0.30`).
  // Code wird erst geparkt, damit ein * darin nicht als Kursiv gilt und
  // **`x`** trotzdem fett wird.
  const renderInline = (input: string): string => {
    const codes: string[] = [];
    return escapeHtml(input)
      .replace(/`([^`\n]+)`/g, (_m, c: string) => `\u0000${codes.push(c) - 1}\u0000`)
      .replace(/\*\*(.*?)\*\*/g, '<strong class="text-white">$1</strong>')
      .replace(/\*(.*?)\*/g, '<em class="text-gray-200">$1</em>')
      .replace(/\u0000(\d+)\u0000/g, (_m, n: string) =>
        `<code class="px-1.5 py-0.5 bg-white/10 rounded text-[12px] font-mono text-purple-300">${codes[Number(n)]}</code>`);
  };

  // Überschriften werden als React-Child gerendert, nicht als HTML. Dort darf
  // kein Markup zurückkommen – sonst stünden die <strong>-Tags sichtbar da.
  const plainInline = (input: string): string =>
    input.replace(/\*\*(.*?)\*\*/g, '$1').replace(/\*(.*?)\*/g, '$1').replace(/`([^`\n]+)`/g, '$1');

  const renderParagraph = (line: string, key: number) => (
    <p key={key} className="text-gray-300" dangerouslySetInnerHTML={{ __html: renderInline(line) }} />
  );

  return (
    <div className="space-y-1 text-sm leading-relaxed min-w-0 max-w-full">
      {(() => {
        const lines = text.split('\n');
        const nodes: ReactNode[] = [];
        let i = 0;
        while (i < lines.length) {
          const line = lines[i];
          // `**## Titel**`: manche Modelle setzen die Ueberschrift zusaetzlich
          // fett — dann stand die Raute sichtbar im Bericht.
          const trimmed = unwrapBoldHeading(line.trim());
          if (!trimmed) {
            nodes.push(<div key={i} className="h-2" />);
            i++;
            continue;
          }
          if (trimmed.startsWith('```')) {
            const lang = trimmed.slice(3).trim();
            const code: string[] = [];
            i++;
            while (i < lines.length && !lines[i].trim().startsWith('```')) {
              code.push(lines[i]);
              i++;
            }
            i++;
            // Ein nicht geschlossener Fence hinterließ bisher eine leere Box.
            if (code.join('').trim() !== '') {
              nodes.push(
                <pre key={i} className="my-2 max-w-full min-w-0 overflow-x-auto rounded-xl border border-white/10 bg-black/30 p-3 text-xs text-gray-200">
                  {lang ? <div className="mb-2 text-[10px] uppercase tracking-wide text-gray-500">{lang}</div> : null}
                  <code className="block whitespace-pre">{code.join('\n')}</code>
                </pre>
              );
            }
            continue;
          }
          if (/^\d+\.\s/.test(trimmed)) {
            const items: string[] = [];
            // Leerzeilen zwischen den Punkten dürfen die Liste nicht beenden,
            // sonst startet die Nummerierung in jedem Block wieder bei 1.
            while (i < lines.length) {
              if (/^\d+\.\s/.test(lines[i].trim())) {
                items.push(lines[i].trim().replace(/^\d+\.\s+/, ''));
                i++;
                continue;
              }
              if (lines[i].trim() === '') {
                let k = i;
                while (k < lines.length && lines[k].trim() === '') k++;
                if (k < lines.length && /^\d+\.\s/.test(lines[k].trim())) { i = k; continue; }
              }
              break;
            }
            nodes.push(
              <ol key={`ol-${i}`} className="space-y-1 my-1.5">
                {items.map((item, j) => (
                  <li key={j} className="flex items-start gap-2">
                    <span className="text-purple-400 flex-shrink-0 font-medium text-xs w-4">{j + 1}.</span>
                    <span dangerouslySetInnerHTML={{ __html: renderInline(item) }} />
                  </li>
                ))}
              </ol>
            );
            continue;
          }
          if (/^[-*•]\s/.test(trimmed)) {
            const items: string[] = [];
            const isBullet = (l: string) => /^[-*•]\s/.test(l.trim());
            while (i < lines.length) {
              if (isBullet(lines[i])) {
                items.push(lines[i].trim().slice(2).trim());
                i++;
                continue;
              }
              if (lines[i].trim() === '') {
                let k = i;
                while (k < lines.length && lines[k].trim() === '') k++;
                if (k < lines.length && isBullet(lines[k])) { i = k; continue; }
              }
              break;
            }
            nodes.push(
              <ul key={`ul-${i}`} className="space-y-1 my-1.5 list-none pl-0">
                {items.map((item, j) => (
                  <li key={j} className="flex items-start gap-2">
                    {/* Punkt als Form statt Zeichen: das • sass je nach Schrift
                        klein und versetzt unter der Grundlinie. */}
                    <span aria-hidden className="mt-[0.6em] w-1.5 h-1.5 rounded-full bg-purple-400 shrink-0" />
                    <span dangerouslySetInnerHTML={{ __html: renderInline(item) }} />
                  </li>
                ))}
              </ul>
            );
            continue;
          }
          if (trimmed.startsWith('### ')) {
            nodes.push(<h4 key={i} className="text-sm font-semibold text-purple-300 mt-3 mb-1">{plainInline(trimmed.slice(4))}</h4>);
          } else if (trimmed.startsWith('## ')) {
            nodes.push(<h3 key={i} className="text-base font-bold text-white mt-4 mb-1">{plainInline(trimmed.slice(3))}</h3>);
          } else if (trimmed.startsWith('# ')) {
            nodes.push(<h2 key={i} className="text-lg font-bold text-white mt-5 mb-2">{plainInline(trimmed.slice(2))}</h2>);
          } else {
            nodes.push(renderParagraph(line, i));
          }
          i++;
        }
        return nodes;
      })()}
    </div>
  );
}

/**
 * Architekturen ohne Textsequenz — dort ist `max_seq_length` bedeutungslos.
 * Betrifft Bildmodelle (torchvision und HuggingFace) sowie Audiomodelle.
 */
function isImageArchitecture(arch?: string): boolean {
  if (!arch) return false;
  // yolo* gehoert dazu: bei einem Detektor ist "max_seq_length 128" sinnlos.
  // canvas: Canvas-Netze werten das Formularfeld nicht aus (Sequenzlaenge steht im Graph).
  return /^(resnet|efficientnet|vit|deit|beit|swin|convnext|regnet|mobilenet|mobilevit|levit|poolformer|cvt|wav2vec2|hubert|wavlm|unispeech|sew|whisper|ast|yolo|canvas)/i
    .test(arch);
}

// ─────────────────────────────────────────────────────────────────────────────
// AI System Prompt
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Die uebernehmbaren Felder als Prompt-Zeilen. Aus SETTABLE_CONFIG abgeleitet,
 * damit Vorschlag und Uebernahme nicht auseinanderlaufen: die feste Vorlage
 * nannte frueher neun Felder, obwohl die Trainings-Config deutlich mehr kennt.
 */
function settableFieldList(unavailable: ReadonlySet<string> = new Set()): string {
  return Object.entries(SETTABLE_CONFIG)
    .filter(([key]) => !unavailable.has(key))
    .map(([key, meta]) => {
      if (meta.type === 'enum') return `- ${key}: ${(meta.values ?? []).map(v => `"${v}"`).join(' | ')}`;
      if (meta.type === 'bool') return `- ${key}: true | false`;
      if (meta.type === 'text') return `- ${key}: string`;
      return `- ${key}: number`;
    })
    .join('\n');
}

/**
 * Wie tief jeder Abschnitt des Berichts ausfallen soll.
 *
 * Der Bericht hat sechs feste Abschnitte plus JSON-Block. Eine pauschale
 * "hoechstens 3 Saetze"-Vorgabe (wie im Chat) wuerde diese Struktur
 * zerlegen — deshalb skaliert hier die Tiefe PRO ABSCHNITT mit dem Budget.
 */
function analysisDepthHint(budget: TokenBudget, language: string): string {
  const de = language === 'de';
  switch (budget) {
    case 'minimal':
      return de ? 'Halte jeden Abschnitt auf 1–2 Sätze. Der JSON-Block bleibt Pflicht.'
                : 'Keep every section to 1-2 sentences. The JSON block is still mandatory.';
    case 'balanced':
      return de ? 'Halte jeden Abschnitt auf 2–3 Sätze.'
                : 'Keep every section to 2-3 sentences.';
    case 'quality':
      return de ? 'Je Abschnitt 3–5 Sätze, jede Empfehlung mit kurzer Begründung.'
                : '3-5 sentences per section, each recommendation with a short rationale.';
    case 'max':
      return de ? 'Ausführlich: je Abschnitt so viel wie nötig, Empfehlungen mit Begründung und Zahlen.'
                : 'Thorough: as much as needed per section, recommendations with rationale and numbers.';
    default:
      return de ? 'Maximale Tiefe: Alternativen, Trade-offs und Risiken benennen, alles mit Zahlen belegen.'
                : 'Maximum depth: name alternatives, trade-offs and risks, back everything with numbers.';
  }
}

/**
 * System-Prompt fuer den Chat UNTER dem Bericht: gleiche Rolle und gleiche
 * Formatregeln, aber ohne die Pflicht-Abschnitte des Berichts.
 */
function buildAnalysisChatSystemPrompt(language: string, taskHint = '', canvas = false,
                                       unavailable: ReadonlySet<string> = new Set()) {
  const de = language === 'de';
  const taskBlock = (taskHint ? `\nThis run is: ${taskHint}. Judge it by the metrics that matter for THAT task.` : '')
    + (canvas ? `\n${canvasPromptBlock(language)}` : '');
  return `You are an experienced machine learning engineer and model training expert.
${de ? 'Antworte ausschließlich auf Deutsch.' : 'Answer exclusively in English.'}${taskBlock}
${de ? 'Beantworte die Frage des Users direkt und mit den konkreten Zahlen aus den Trainingsdaten.' : "Answer the user's question directly, using the concrete numbers from the training data."}

Formatting rules:
- No emojis. Use plain glyphs (-, *, >) if you need a marker.
- Close every code fence you open.
- Flat lists, no nested numbering.
- ${de ? 'Nur wenn der User nach neuen Parametern fragt: einen ```json-Block mit den zu ändernden Feldern anhängen.' : 'Only when the user asks for new parameters: append a ```json block with the fields to change.'}

${chatFieldRule(language, settableFieldList(unavailable), canvas)}`;
}

function buildAnalysisSystemPrompt(language: string, taskHint = '', budget: TokenBudget = 'balanced',
                                   unavailable: ReadonlySet<string> = new Set(), canvas = false) {
  const responseInstruction = language === 'de'
    ? 'Antworte ausschließlich auf Deutsch.'
    : 'Answer exclusively in English.';
  const sectionTitles = language === 'de'
    ? {
        summary: '## Gesamtbewertung',
        good: '## Was lief gut',
        issues: '## Erkannte Probleme & Schwächen',
        suggestions: '## Detaillierte Verbesserungsvorschläge',
        params: '## Empfohlene Parameter für das nächste Training',
        forecast: '## Prognose',
        summaryText: 'Bewerte das Training mit einer Note (1–10) und begründe sie mit konkreten Zahlen.',
        goodText: 'Beziehe dich auf konkrete Werte.',
        issuesText: 'Analysiere: Overfitting, Underfitting, instabile Gradienten, schlechte Konvergenz, fehlendes Val-Set.',
        suggestionsText: 'Für jedes Problem eine konkrete Lösung mit Begründung.',
        forecastText: 'Was erwartest du vom nächsten Training?',
      }
    : {
        summary: '## Overall Assessment',
        good: '## What Went Well',
        issues: '## Issues & Weaknesses',
        suggestions: '## Detailed Improvement Suggestions',
        params: '## Recommended Parameters for the Next Training Run',
        forecast: '## Forecast',
        summaryText: 'Rate the training from 1 to 10 and justify it with concrete numbers.',
        goodText: 'Refer to concrete values.',
        issuesText: 'Analyze overfitting, underfitting, unstable gradients, poor convergence, and a missing validation set.',
        suggestionsText: 'Provide a concrete solution with justification for each problem.',
        forecastText: 'What do you expect from the next training run?',
      };

  // Ohne diesen Absatz bewertete die KI jeden Lauf als NLP-Feintuning und
  // empfahl Felder, die es beim jeweiligen Task gar nicht gibt.
  const taskBlock = taskHint
    ? `\n\nThis run is: ${taskHint}.
Judge it by the metrics that matter for THAT task (e.g. mAP50/mAP50-95 for object detection, accuracy/F1 for classification).
Only recommend parameters that are meaningful for this task — leave out fields that do not apply (e.g. max_seq_length or LoRA for a CNN detector).`
      + (canvas ? `\n${canvasPromptBlock(language)}` : '')
    : '';

  return `You are an experienced machine learning engineer and model training expert.
${responseInstruction}${taskBlock}
Write the entire answer in that one language — never mix in words from another language.

Formatting rules:
- Write every heading exactly as "## Title" — never wrap it in ** as well
  ("**## Title**" renders the hashes as visible text).
- Do NOT use emojis anywhere in the answer. The application UI is emoji-free.
  If you need a marker, use a plain text glyph such as -, *, > or the section headings.
- Close every code fence you open, and never leave a trailing unclosed \`\`\`.
- Keep code blocks short and avoid long unbroken lines.
- Use flat lists. Do not nest ordered lists inside ordered lists;
  prefer a single level of numbering so the numbers stay consecutive.

Depth: ${analysisDepthHint(budget, language)}

Your analysis MUST include the following sections:

${sectionTitles.summary}
${sectionTitles.summaryText}

${sectionTitles.good}
${sectionTitles.goodText}

${sectionTitles.issues}
${sectionTitles.issuesText}

${sectionTitles.suggestions}
${sectionTitles.suggestionsText}

${sectionTitles.params}
Use a \`\`\`json block with only the fields you want to change.
Every field the user can set is allowed — these and no others:
${settableFieldList(unavailable)}
Example: {"epochs": 4, "learning_rate": 0.00002, "optimizer": "sgd", "fp16": true}

${sectionTitles.forecast}
${sectionTitles.forecastText}`;
}

// ─────────────────────────────────────────────────────────────────────────────
// Props + Main Component
// ─────────────────────────────────────────────────────────────────────────────

interface AnalysisPanelProps { initialVersionId?: string | null; }

export default function AnalysisPanel({ initialVersionId }: AnalysisPanelProps) {
  const { currentTheme } = useTheme();
  const { success, error: notifyError } = useNotification();
  const { settings: aiSettings } = useAISettings();
  const { setCurrentPageContent } = usePageContext();
  const { t, language } = useLanguage();

  // PROVIDER_META.label ist der deutsche Fallback („Ollama (Lokal)“). Nur die
  // Einträge mit labelKey haben übersetzbare Anteile — der Rest sind Markennamen.
  const providerLabel = (provider: AIProvider | string): string => {
    const meta = PROVIDER_META[provider as AIProvider];
    if (!meta) return String(provider);
    return meta.labelKey ? t(meta.labelKey, meta.label) : meta.label;
  };

  const [modelsWithVersions, setModelsWithVersions] = useState<ModelWithVersionTree[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [selectedVersionId, setSelectedVersionId] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetrics | null>(null);
  const [versionDetails, setVersionDetails] = useState<VersionDetails | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [fullData, setFullData] = useState<FullTrainingData | null>(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);

  const [report, setReport] = useState<AIAnalysisReport | null>(null);
  const [generatingReport, setGeneratingReport] = useState(false);
  /** Persistente Fehlermeldung der KI-Analyse — Toasts blenden zu schnell aus. */
  const [aiAnalysisError, setAiAnalysisError] = useState<string | null>(null);
  /** true, wenn die letzte Analyse am Token-Limit abgeschnitten wurde. */
  const [aiTruncated, setAiTruncated] = useState(false);
  const [aiRecommendedParams, setAiRecommendedParams] = useState<Record<string, any> | null>(null);

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  // Text der letzten fehlgeschlagenen Chat-Anfrage — für "Erneut senden"
  const [chatRetryText, setChatRetryText] = useState<string | null>(null);
  const [showChat, setShowChat] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  const [templates, setTemplates] = useState<MetricsTemplate[]>([]);
  const [showTemplates, setShowTemplates] = useState(false);
  const [showSaveTemplate, setShowSaveTemplate] = useState(false);
  const [templateName, setTemplateName] = useState('');
  const [templateDesc, setTemplateDesc] = useState('');
  const [savingAITemplate, setSavingAITemplate] = useState(false);

  const [showEpochTable, setShowEpochTable] = useState(false);
  const [showLogTable, setShowLogTable] = useState(false);
  const [enableSmoothing, setEnableSmoothing] = useState(false);
  const [tooltip, setTooltip] = useState<{ x: number; y: number; label: string; value: string } | null>(null);

  const aiProvider = aiSettings.provider as AIProvider;
  const aiApiKey = aiSettings.apiKey;
  const aiModel = aiSettings.provider === 'ollama' ? aiSettings.ollamaModel : aiSettings.selectedModel;
  const aiEnabled = aiSettings.enabled;

  // ── Effects ────────────────────────────────────────────────────────────────

  useEffect(() => { loadModels(); loadTemplates(); }, []);

  useEffect(() => {
    if (!selectedModelId) { setSelectedVersionId(null); return; }
    const m = modelsWithVersions.find(x => x.id === selectedModelId);
    if (!m?.versions.length) { setSelectedVersionId(null); return; }
    setSelectedVersionId([...m.versions].sort((a, b) => b.version_number - a.version_number)[0].id);
  }, [selectedModelId, modelsWithVersions]);

  useEffect(() => {
    if (selectedVersionId) loadAnalysisData();
    else { setMetrics(null); setVersionDetails(null); setLogs([]); setFullData(null); setReport(null); setChatMessages([]); setAiRecommendedParams(null); }
  }, [selectedVersionId]);

  useEffect(() => {
    if (!initialVersionId || !modelsWithVersions.length) return;
    for (const m of modelsWithVersions) {
      if (m.versions.some(v => v.id === initialVersionId)) { setSelectedModelId(m.id); setSelectedVersionId(initialVersionId); break; }
    }
  }, [initialVersionId, modelsWithVersions]);

  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }); }, [chatMessages]);

  useEffect(() => {
    const selectedModel = modelsWithVersions.find(m => m.id === selectedModelId);
    const selectedVersion = selectedModel?.versions.find(v => v.id === selectedVersionId);
    
    const lines: string[] = [
      '=== FrameTrain Analyse-Panel ===',
      '',
      '--- SEITENZWECK ---',
      'Analysiere Trainingsergebnisse mit Charts, KI-generierten Berichten und Performance-Metriken.',
      'Wähle Modell & Version → Lade Trainingsdaten → Analysiere Charts & KI-Report → Erhalte Verbesserungsvorschläge.',
      '',
      '--- MODELL & VERSION ---',
    ];

    if (!selectedModel) {
      lines.push(`✗ ${t('analysisPanel.emptyState.noModel.title')} → ${t('analysisPanel.modelSelector.modelLabel')}`);
    } else {
      lines.push(`✓ ${t('analysisPanel.modelSelector.modelLabel')}: ${selectedModel.name}`);
      if (selectedVersion) {
        lines.push(`✓ ${t('analysisPanel.modelSelector.versionLabel')}: ${selectedVersion.name} (v${selectedVersion.version_number})`);
      } else {
        lines.push(`⚠ ${t('analysisPanel.modelSelector.versionLabel')}: (${t('common.notSelected')})`);
      }
    }

    lines.push('');
    lines.push('--- TRAININGSDATEN ---');

    if (!metrics) {
      lines.push(`⏳ ${t('analysisPanel.emptyState.noData.description')}`);
    } else {
      lines.push(`✓ ${t('analysisPanel.derivedStats.title')}`);
      lines.push(`  Epochen: ${metrics.total_epochs}`);
      lines.push(`  Final Train Loss: ${metrics.final_train_loss.toFixed(6)}`);
      if (metrics.final_val_loss) lines.push(`  Final Val Loss: ${metrics.final_val_loss.toFixed(6)}`);
      if (logs.length > 0) lines.push(`  ${t('analysisPanel.derivedStats.logEntries')}: ${logs.length}`);

      // Genau die Kennzahlen, die oben auf der Seite in grossen Ziffern stehen.
      // Sie fehlten hier — auf die Frage "wie hoch ist mein Overfitting-Gap"
      // nannte der Coach deshalb eine erfundene Zahl und verwies den User
      // darauf, sie selbst im Chart abzulesen.
      const ds = fullData?.derived_stats;
      if (ds) {
        const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
        const lossRed = num(ds.loss_reduction_pct);
        const gap     = num(ds.overfitting_gap_pct);
        const grad    = num(ds.avg_grad_norm);
        if (lossRed !== null) lines.push(`  Loss-Reduktion: ${lossRed}%`);
        if (gap !== null) {
          lines.push(`  Overfitting-Gap (Val - Train): ${gap}%${Math.abs(gap) > 20 ? ' — auffällig hoch' : ''}`);
        }
        if (grad !== null) lines.push(`  Ø Gradient-Norm: ${grad}`);
      }
      const summary = fullData?.training_summary as Record<string, unknown> | undefined;
      if (summary) {
        const dur = summary.training_duration_seconds;
        if (typeof dur === 'number' && Number.isFinite(dur)) {
          lines.push(`  Dauer: ${formatDuration(dur)}`);
        }
        if (typeof summary.status === 'string') lines.push(`  Status: ${summary.status}`);
      }
    }

    if (loadingAnalysis) {
      lines.push(`⏳ ${t('analysisPanel.aiAnalysis.generatingSubtext')}`);
    }

    // Modelltyp, Config und bei Canvas der Graph. Fehlten hier: Im App-Durchgang
    // mit 1.2.74 empfahl der Coach fuer ein CSV-Canvas-Netz (Dense 4 -> 2)
    // "Dense-Layer von 256 auf 128 Neuronen", "Weight-Decay auf 1e-4 fuer mehr
    // Regularisierung" (eingestellt: 0.01) und "Lernrate auf 5e-4 erhoehen"
    // (eingestellt: 1e-3) — er kannte weder Graph noch Werte.
    const coachCfg = fullData?.config;
    const coachCanvas = isCanvasTask(coachCfg?.task_type);
    if (coachCfg) {
      lines.push('');
      lines.push('--- MODELLTYP & TRAININGSWERTE ---');
      lines.push(`Task: ${coachCfg.task_type ?? 'unbekannt'} | Architektur: ${fullData?.model_info?.architecture ?? 'unbekannt'}`);
      lines.push(`epochs=${coachCfg.epochs} batch_size=${coachCfg.batch_size} learning_rate=${coachCfg.learning_rate} optimizer=${coachCfg.optimizer} scheduler=${coachCfg.scheduler} weight_decay=${coachCfg.weight_decay}`);
      if (coachCanvas) {
        const s = fullData?.training_summary;
        const graph = canvasGraphSummary(coachCfg.canvas_graph, s && s.total_epochs > 0 ? s.total_steps / s.total_epochs : null);
        if (graph) lines.push(graph);
        lines.push(canvasPromptBlock(language));
        lines.push('Alle Trainingswerte und Architektur-Aenderungen setzt der User im Synapse Builder — das Trainings-Formular und Templates wirken bei Canvas nicht.');
        lines.push(canvasSettingsLocation(language));
      } else {
        lines.push(`warmup_ratio=${coachCfg.warmup_ratio} dropout=${coachCfg.dropout} label_smoothing=${coachCfg.label_smoothing} grad_accum=${coachCfg.gradient_accumulation_steps}`);
      }
    }

    lines.push('');
    lines.push('--- AI-BERICHT & EMPFEHLUNGEN ---');

    if (generatingReport) {
      lines.push(`${t('analysisPanel.aiAnalysis.generatingText').replace('{provider}', providerLabel(aiProvider))}`);
    } else if (report) {
      lines.push(`✓ ${t('analysisPanel.aiAnalysis.title')} (${report.generated_at})`);
      if (aiRecommendedParams) {
        lines.push(`✓ ${t('analysisPanel.aiAnalysis.recommendedParams.title')}`);
      }
    } else if (metrics && !generatingReport) {
      lines.push(`(${t('analysisPanel.aiAnalysis.startButton')})`);
    } else {
      lines.push(`(${t('analysisPanel.emptyState.noData.title')})`);
    }

    if (showChat) {
      lines.push(`${t('analysisPanel.aiAnalysis.chat.toggleShow')}`);
      lines.push(`  Messages: ${chatMessages.length}`);
    }

    lines.push('');
    lines.push('--- VERFÜGBARE CHARTS ---');
    if (metrics) {
      lines.push(`• ${t('analysisPanel.charts.bigLoss.legendTrain')} vs ${t('analysisPanel.charts.bigLoss.legendVal')}`);
      lines.push(`• ${t('analysisPanel.charts.overfitting.title')}`);
      lines.push(`• ${t('analysisPanel.charts.epochImprovement.title')}`);
      lines.push(`• ${t('analysisPanel.charts.lrSchedule.title')}`);
      lines.push(`• ${t('analysisPanel.charts.gradNorm.title')}`);
      lines.push(`• ${t('analysisPanel.charts.epochDuration.title')}`);
    }

    lines.push('');
    lines.push('--- UI LAYOUT ---');
    lines.push(`**${t('common.positionTop')}**`);
    lines.push(`  • [${t('analysisPanel.modelSelector.modelLabel')}]`);
    lines.push(`  • [${t('analysisPanel.modelSelector.versionLabel')}]`);
    lines.push(`  • [${t('analysisPanel.aiAnalysis.startButton')}]`);
    lines.push('');
    lines.push(`**${t('common.positionMiddle')}**`);
    lines.push(`  • ${t('analysisPanel.charts.bigLoss.legendTrain')} vs ${t('analysisPanel.charts.bigLoss.legendVal')}`);
    lines.push(`  • ${t('analysisPanel.charts.epochLoss.title')}`);
    lines.push(`  • ${t('analysisPanel.charts.overfitting.title')}`);
    lines.push(`  • ${t('analysisPanel.charts.lrSchedule.title')}`);
    lines.push(`  • ${t('analysisPanel.charts.gradNorm.title')}`);
    lines.push(`  • ${t('analysisPanel.charts.epochDuration.title')}`);
    lines.push('');
    lines.push(`**${t('common.positionRight')}**`);
    lines.push(`  • ${t('analysisPanel.aiAnalysis.title')}`);
    lines.push(`  • ${t('analysisPanel.aiAnalysis.chat.toggleShow')}`);
    lines.push('');
    lines.push('--- VERFÜGBARE AKTIONEN ---');
    if (!selectedVersion || !metrics) {
      lines.push('1. Öffne [Modell Dropdown] oben links');
      lines.push('2. Wähle [Version Dropdown] das damit erscheint');
    } else {
      lines.push('1. **Charts erforschen:** Hover über Points für Details, Download-Icons nutzen');
      if (!report) {
        lines.push('2. Klick [KI-Analyse Button] oben rechts → wartet auf KI-Bericht');
      } else {
        lines.push('2. Lies **KI-Bericht** rechts: Bewertung, Probleme, konkrete Empfehlungen');
        lines.push('3. Nutze **Chat Panel** für spezifische Fragen stellen');
        // Nur Bezeichnungen, die es wirklich gibt — der Coach zitierte vorher
        // woertlich einen Button "Copy/Apply empfohlene Parameter", den es nie gab.
        // Zwei getrennte Wege, zwei getrennte Zeilen. In einem Satz vermischte
        // das Modell die Namen und schickte den User im KI-Bericht zu einem
        // "Übernehmen"-Button, den es dort nicht gibt.
        if (coachCanvas) {
          // Bei Canvas ist der Template-Button ausgeblendet, und [[apply:recommended]]
          // schriebe nur wirkungslose Formularwerte.
          lines.push('4. Canvas-Modell: Unter den empfohlenen Parametern steht nur ein Hinweis, KEIN Template-Button. Empfehlungen setzt der User im Synapse Builder um — biete [[apply:recommended]] NICHT an.');
        } else {
          lines.push(`4. Empfehlungen sichern: Im KI-Bericht steht unter den empfohlenen Parametern NUR der Button [${t('analysisPanel.aiAnalysis.recommendedParams.saveButton')}] — er legt ein Template an, einen Übernehmen-Button gibt es dort nicht.`);
          lines.push('5. Empfehlungen direkt ins Training: nur über den Button, den DU (der Coach) per [[apply:recommended]] unter deiner Antwort anbietest.');
        }
      }
    }

    setCurrentPageContent(lines.join('\n'), 'analysis');
  }, [modelsWithVersions, selectedModelId, selectedVersionId, metrics, fullData, report, aiRecommendedParams, loadingAnalysis, generatingReport, chatMessages.length, showChat, logs.length, setCurrentPageContent, language]);

  // KI-Empfehlungen als Brücke für das Training bereitstellen ([[apply:recommended]]).
  useEffect(() => {
    setRecommendedParams(aiRecommendedParams, fullData?.config?.task_type ?? null);
  }, [aiRecommendedParams, fullData?.config?.task_type]);

  // ── Loaders ────────────────────────────────────────────────────────────────

  const loadModels = async () => {
    try {
      setLoading(true);
      const list = await invoke<ModelWithVersionTree[]>('list_models_with_version_tree');
      setModelsWithVersions(list);
      // Von "Zur Analyse" uebergebene Version hat Vorrang. Vorher ueberschrieb
      // die Vorwahl unten (nach dem await) die Auswahl wieder — Dev-Train-Laeufe
      // stehen nicht im Trainingsverlauf, die Seite sprang auf ein anderes Modell.
      const wanted = initialVersionId
        ? list.find(m => m.versions.some(v => v.id === initialVersionId))
        : undefined;
      if (wanted) { setSelectedModelId(wanted.id); return; }
      const focus = takeModelFocus('analysis');
      if (focus && list.some(m => m.id === focus.modelId)) { setSelectedModelId(focus.modelId); return; }
      // Vorwahl: das zuletzt erfolgreich trainierte Modell. Vorher war es das
      // erste mit irgendeiner Version — die Root-Version eines nie trainierten
      // Modells (z.B. yolo-obb) zeigte dann nur "No Training Data".
      let lastTrained: string | undefined;
      try {
        const history = await invoke<{ model_id?: string; status: string; completed_at?: string | null; created_at: string }[]>('get_training_history');
        lastTrained = history
          .filter(j => j.status === 'completed' && j.model_id && list.some(m => m.id === j.model_id))
          .sort((a, b) => (b.completed_at ?? b.created_at).localeCompare(a.completed_at ?? a.created_at))[0]?.model_id;
      } catch { /* ohne Verlauf: Fallback unten */ }
      const preferred = (lastTrained ? list.find(m => m.id === lastTrained) : undefined)
        ?? list.find(m => m.versions.some(v => !v.is_root))
        ?? list.find(m => m.versions.length > 0) ?? list[0];
      if (preferred) setSelectedModelId(preferred.id);
    }
    catch (e: any) { notifyError(t('common.error'), String(e)); }
    finally { setLoading(false); }
  };

  const loadTemplates = async () => {
    try { setTemplates(await invoke<MetricsTemplate[]>('get_metrics_templates')); } catch { setTemplates([]); }
  };

  const loadAnalysisData = async () => {
    if (!selectedVersionId) return;
    setLoadingAnalysis(true);
    try {
      const [metricsRes, detailsRes, logsRes, fullDataRes, reportRes] = await Promise.allSettled([
        invoke<TrainingMetrics>('get_training_metrics', { versionId: selectedVersionId }),
        invoke<VersionDetails>('get_version_details', { versionId: selectedVersionId }),
        invoke<LogEntry[]>('get_training_logs', { versionId: selectedVersionId }),
        invoke<FullTrainingData | null>('get_training_full_data', { versionId: selectedVersionId }),
        invoke<AIAnalysisReport | null>('get_ai_analysis_report', { versionId: selectedVersionId }),
      ]);
      setMetrics(metricsRes.status === 'fulfilled' ? metricsRes.value : null);
      setVersionDetails(detailsRes.status === 'fulfilled' ? detailsRes.value : null);
      setLogs(logsRes.status === 'fulfilled' ? stepLogs(logsRes.value) : []);
      setFullData(fullDataRes.status === 'fulfilled' ? fullDataRes.value : null);
      // Ein leerer Bericht ist kein Bericht. Fruehere Laeufe haben leere
      // Antworten (Thinking hatte das ganze Budget verbraucht) als "Erfolg"
      // gespeichert; die Seite zeigte danach eine leere Karte ohne jede
      // Moeglichkeit zu verstehen, was passiert ist.
      if (reportRes.status === 'fulfilled' && reportRes.value?.report_text?.trim()) {
        const r = reportRes.value;
        setReport(r);
        setChatMessages([{ role: 'assistant', content: r.report_text }]);
        setAiRecommendedParams(recommendedFor(r.report_text));
      } else { setReport(null); setChatMessages([]); setAiRecommendedParams(null); }
    } finally { setLoadingAnalysis(false); }
  };

  // ── AI Context ─────────────────────────────────────────────────────────────

  function buildFullContext(): string {
    const modelName = modelsWithVersions.find(m => m.id === selectedModelId)?.name || 'Unbekannt';
    const lines: string[] = [`=== TRAININGSANALYSE: ${modelName} (${versionDetails?.version_name || selectedVersionId}) ===`];
    if (fullData) {
      const s = fullData.training_summary, cfg = fullData.config, hw = fullData.hardware, mi = fullData.model_info, ds = fullData.dataset_info, st = fullData.derived_stats || {};
      lines.push(`\nFinal Train Loss: ${s.final_train_loss} | Val: ${s.final_val_loss ?? 'N/A'} | Epochen: ${s.total_epochs} | Steps: ${s.total_steps}`);
      lines.push(`Dauer: ${formatDuration(s.training_duration_seconds)}`);
      const ctxLossRed = asFiniteNumber(st.loss_reduction_pct);
      const ctxGap     = asFiniteNumber(st.overfitting_gap_pct);
      const ctxAvgNorm = asFiniteNumber(st.avg_grad_norm);
      const ctxMaxNorm = asFiniteNumber(st.max_grad_norm);
      if (ctxLossRed !== null) lines.push(`Loss-Reduktion: ${ctxLossRed}% | Overfitting-Gap: ${ctxGap ?? 'N/A'}%`);
      if (ctxAvgNorm !== null) lines.push(`\u00d8 Grad Norm: ${ctxAvgNorm} | Max: ${ctxMaxNorm ?? 'N/A'}`);
      lines.push(`\nConfig: epochs=${cfg.epochs} batch=${cfg.batch_size} lr=${cfg.learning_rate} opt=${cfg.optimizer} sched=${cfg.scheduler}`);
      if (isCanvasTask(cfg.task_type)) {
        // Canvas: Die Formularfelder (Dropout, Warmup, Sequenzlaenge, LoRA)
        // wertet das Plugin nicht aus — die KI bewertete sonst Werte, die das
        // Netz gar nicht hat. Stattdessen die tatsaechliche Graph-Struktur.
        lines.push(`Trainingswerte (aus dem Synapse Builder): weight_decay=${cfg.weight_decay} max_grad_norm=${cfg.max_grad_norm} grad_accum=${cfg.gradient_accumulation_steps} label_smoothing=${cfg.label_smoothing}`);
        const graph = canvasGraphSummary(cfg.canvas_graph, s.total_epochs > 0 ? s.total_steps / s.total_epochs : null);
        if (graph) lines.push(graph);
        lines.push(canvasSettingsLocation(language));
      } else {
        // Diese Felder fehlten im Prompt. Die KI bemaengelte daraufhin ein
        // "fehlendes Warm-up", obwohl warmup_ratio gesetzt war — sie konnte es
        // schlicht nicht sehen.
        lines.push(`Regularisierung: warmup_ratio=${cfg.warmup_ratio} warmup_steps=${cfg.warmup_steps} weight_decay=${cfg.weight_decay} max_grad_norm=${cfg.max_grad_norm} label_smoothing=${cfg.label_smoothing} dropout=${cfg.dropout}`);
        lines.push(`Ablauf: max_steps=${cfg.max_steps} grad_accum=${cfg.gradient_accumulation_steps} eval_strategy=${cfg.eval_strategy} eval_steps=${cfg.eval_steps} grad_checkpointing=${cfg.gradient_checkpointing}`);
        lines.push(`LoRA: ${cfg.use_lora} | fp16: ${cfg.fp16} | seq_len: ${cfg.max_seq_length}`);
      }
      lines.push(`Hardware: ${hw.device?.toUpperCase()} ${hw.system_ram_gb}GB RAM | Val-Set: ${ds.has_validation ? 'Ja' : 'NEIN'}`);
      // Ohne Architektur und Datenmenge bewertete die KI ins Blaue hinein.
      // Ohne den Task-Typ bewertete die KI jeden Lauf als NLP-Feintuning und
      // empfahl max_seq_length/LoRA — bei einem YOLO-Detektor Unsinn.
      lines.push(`Modell: architecture=${mi?.architecture ?? 'unbekannt'} task=${cfg.task_type ?? 'unbekannt'} num_labels=${mi?.num_labels ?? 'N/A'} lora_active=${mi?.lora_active ?? false}`);
      lines.push(`Daten: n_train=${ds.n_train ?? 'N/A'} n_val=${ds.n_val ?? 'N/A'}`);
      // Die Qualitaetsmetriken lagen vor, wurden aber nie mitgeschickt — die
      // KI konnte deshalb gar nicht beurteilen, wie gut das Modell wirklich ist.
      // Die Detektions-Metriken fehlten selbst danach noch: bei einem YOLO-Lauf
      // sah die KI nur den Loss und redete deshalb ueber die Config statt
      // ueber mAP — genau die Zahl, an der ein Detektor gemessen wird.
      const pct = (v?: number | null) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : null);
      const metricLine = (label: string, pairs: Array<[string, number | null | undefined]>) => {
        const parts = pairs.map(([k, v]) => [k, pct(v)] as const).filter(([, v]) => v !== null);
        if (parts.length === 0) return null;
        return `${label}: ${parts.map(([k, v]) => `${k}=${v}`).join(' ')}`;
      };
      const dm = fullData.detection_metrics;
      const cm = fullData.classification_metrics;
      const detLine = dm ? metricLine('Detektion (mAP)', [
        ['mAP50', dm.map50], ['mAP50-95', dm.map50_95],
        ['precision', dm.precision], ['recall', dm.recall],
      ]) : null;
      const clsLine = cm ? metricLine('Qualitaet', [
        ['accuracy', cm.accuracy], ['f1', cm.f1],
        ['precision', cm.precision], ['recall', cm.recall],
      ]) : null;
      // Bei Objekterkennung ersetzt mAP die Accuracy — wie in der Oberflaeche.
      if (detLine) lines.push(detLine);
      else if (clsLine) lines.push(clsLine);
      else lines.push('Qualitaetsmetriken: keine vorhanden (nur Loss verfuegbar).');
      if (fullData.epoch_summaries?.length > 0) {
        // Ein 300-Epochen-Lauf schob vorher 300 Zeilen in den Prompt — bei
        // kleinem Budget bestand die Anfrage fast nur noch daraus. Anfang,
        // Ende und eine gleichmaessige Stichprobe reichen fuer die Bewertung.
        const picked = sampleEpochs(fullData.epoch_summaries, epochLineBudget(aiSettings.tokenBudget ?? 'balanced'));
        lines.push(`\nEpochen${picked.length < fullData.epoch_summaries.length ? ` (Stichprobe aus ${fullData.epoch_summaries.length})` : ''}:`);
        for (const e of picked) lines.push(`E${e.epoch}: Ø=${e.avg_train_loss?.toFixed(4)} Min=${e.min_train_loss?.toFixed(4)} Val=${e.val_loss?.toFixed(4) ?? 'N/A'}`);
      }
    } else if (metrics) {
      lines.push(`Train Loss: ${metrics.final_train_loss} | Epochen: ${metrics.total_epochs}`);
      if (logs.length > 0) lines.push(`Logs: ${logs[0].train_loss.toFixed(4)} → ${logs[logs.length - 1].train_loss.toFixed(4)}`);
    }
    return lines.join('\n');
  }

  // ── KI-Analyse ─────────────────────────────────────────────────────────────

  /**
   * Kurzbeschreibung des Task-Typs fuer den System-Prompt. Ohne sie schlug die
   * KI bei einem YOLO-Lauf NLP-Parameter (max_seq_length, LoRA) vor.
   */
  const isCanvasRun = isCanvasTask(fullData?.config?.task_type);
  /** Felder, die fuer den Task des gewaehlten Laufs keine Wirkung haben. */
  const unavailableFields = unavailableAnalysisFields(fullData?.config?.task_type, Object.keys(SETTABLE_CONFIG));
  const recommendedFor = (text: string) => {
    const params = extractAIRecommendedParams(text);
    if (!params) return null;
    const filtered = withoutUnavailableFields(params as Record<string, never>, unavailableFields) as Record<string, unknown>;
    return Object.keys(filtered).length ? filtered : null;
  };

  function taskHint(): string {
    const task = String(fullData?.config?.task_type ?? '').trim();
    const arch = String(fullData?.model_info?.architecture ?? '').trim();
    const parts = [task && `task_type=${task}`, arch && `architecture=${arch}`].filter(Boolean);
    return parts.join(', ');
  }

  const runAIAnalysis = async () => {
    if (!selectedVersionId) return;
    if (!aiEnabled) { notifyError(t('analysisPanel.aiAnalysis.notEnabledTitle'), t('analysisPanel.aiAnalysis.notEnabledDescription')); return; }
    const meta = PROVIDER_META[aiProvider];
    if (meta.needsKey && !aiApiKey.trim()) { notifyError(t('common.error'), `${meta.label}-Key konfigurieren.`); return; }
    setGeneratingReport(true);
    setAiAnalysisError(null);
    setAiTruncated(false);
    try {
      const resolvedModel = resolveModel(aiProvider, aiSettings.selectedModel, aiSettings.ollamaModel);
      // Das eingestellte Token-Budget galt hier nicht: 6000 waren fest
      // verdrahtet. Bei "Minimal" war das viel zu teuer, bei "Unlimited" zu
      // knapp — der Bericht brach mitten im Satz ab, samt halbem JSON-Block.
      const budget = TOKEN_BUDGET_CONFIG[aiSettings.tokenBudget ?? 'balanced'];
      const text = await callAIClient(aiSettings, {
        system: buildAnalysisSystemPrompt(language, taskHint(), aiSettings.tokenBudget ?? 'balanced', unavailableFields, isCanvasRun),
        messages: [{ role: 'user', content: `Analysiere folgendes Training:\n\n${buildFullContext()}` }],
        maxTokens: budget.maxTokens,
        temperature: 0.4,
        responseLanguage: language,
        // Kein 'chat': der Bericht hat feste Abschnitte, die Tiefe steuert
        // analysisDepthHint pro Abschnitt.
        onTruncated: () => setAiTruncated(true),
      });
      await invoke('save_ai_analysis_report', { versionId: selectedVersionId, reportText: text, provider: aiProvider, model: resolvedModel, language });
      const newReport: AIAnalysisReport = { version_id: selectedVersionId, report_text: text, provider: aiProvider, model: resolvedModel, language, generated_at: new Date().toISOString() };
      setReport(newReport); setAiRecommendedParams(recommendedFor(text));
      setChatMessages([{ role: 'assistant', content: text }]); setShowChat(true);
      success(t('common.success'), t('analysisPanel.aiAnalysis.createdWith', { provider: providerLabel(aiProvider) }));
    } catch (e: any) {
      // Ohne sichtbaren Zustand wirkte ein Fehlschlag wie "der Button tut
      // nichts" — genau so verhielt sich die Seite bei einem abgekuendigten
      // Provider-Modell.
      setAiAnalysisError(String(e));
      notifyError(t('common.error'), String(e));
    }
    finally { setGeneratingReport(false); }
  };

  const sendChatMessage = async (retryText?: string) => {
    const isRetry = typeof retryText === 'string';
    const text = (isRetry ? retryText : chatInput).trim();
    if (!text || chatLoading || !report) return;
    const meta = PROVIDER_META[aiProvider];
    if (meta.needsKey && !aiApiKey.trim()) { notifyError(t('common.error'), ''); return; }
    // Retry: letzte (Fehler-)Antwort entfernen — die User-Nachricht steht bereits im Verlauf
    const base = isRetry && chatMessages[chatMessages.length - 1]?.role === 'assistant'
      ? chatMessages.slice(0, -1)
      : chatMessages;
    const updated = isRetry ? base : [...base, { role: 'user', content: text } as ChatMessage];
    setChatMessages(updated);
    if (!isRetry) setChatInput('');
    setChatRetryText(null);
    setChatLoading(true);
    try {
      // Der Chat bekam frueher den KOMPLETTEN Bericht-Prompt inklusive der
      // sechs Pflicht-Abschnitte. Auf die Frage "warum ist die mAP so
      // niedrig?" antwortete die KI deshalb mit einem neuen Gesamtbericht
      // statt mit einer Antwort. Hier zaehlt nur Rolle, Task und Datenlage.
      const sys = `${buildAnalysisChatSystemPrompt(language, taskHint(), isCanvasRun, unavailableFields)}\n\n${language === 'de' ? 'Vorherige Analyse' : 'Previous analysis'}:\n${report.report_text}\n\n${language === 'de' ? 'Trainingsdaten' : 'Training data'}:\n${buildFullContext()}`;
      const chatBudget = TOKEN_BUDGET_CONFIG[aiSettings.tokenBudget ?? 'balanced'];
      const reply = await callAIClient(aiSettings, {
        system: sys, messages: updated,
        maxTokens: chatBudget.maxTokens,
        temperature: 0.6, responseLanguage: language, style: 'chat',
      });
      // Nicht setzbare oder hier wirkungslose Felder aus JSON-Bloecken entfernen.
      const cleaned = sanitizeChatJson(reply, Object.keys(SETTABLE_CONFIG), unavailableFields);
      setChatMessages(prev => [...prev, { role: 'assistant', content: cleaned }]);
    } catch (e: any) {
      setChatMessages(prev => [...prev, { role: 'assistant', content: `${t('common.error')}: ${String(e)}` }]);
      setChatRetryText(text);
    }
    finally { setChatLoading(false); }
  };

  // ── Templates ──────────────────────────────────────────────────────────────

  const saveCurrentParamsAsTemplate = async () => {
    if (!templateName.trim() || !fullData?.config) return;
    try {
      const tmpl = await invoke<MetricsTemplate>('save_metrics_template', { name: templateName, description: templateDesc, config: fullData.config, source: 'user' });
      setTemplates(prev => [...prev, tmpl]); setShowSaveTemplate(false); setTemplateName(''); setTemplateDesc('');
      success(t('common.success'), templateName);
    } catch (e: any) { notifyError(t('common.error'), String(e)); }
  };

  const saveAIRecommendationAsTemplate = async () => {
    if (!aiRecommendedParams) return;
    setSavingAITemplate(true);
    try {
      const name = `${t('analysisPanel.templates.sourceAI')} · ${versionDetails?.version_name || selectedVersionId?.slice(0, 8) || 'Analyse'}`;
      const desc = t('analysisPanel.templates.aiDescription', {
        date: report ? formatDate(report.generated_at, language) : formatDate(new Date().toISOString(), language),
        provider: providerLabel(aiProvider),
      });
      const tmpl = await invoke<MetricsTemplate>('save_metrics_template', { name, description: desc, config: aiRecommendedParams, source: 'ai' });
      setTemplates(prev => [...prev, tmpl]);
      success(t('common.success'), t('analysisPanel.templates.savedDetail', { name }));
    } catch (e: any) { notifyError(t('common.error'), String(e)); }
    finally { setSavingAITemplate(false); }
  };

  const deleteTemplate = async (id: string) => {
    try { await invoke('delete_metrics_template', { templateId: id }); setTemplates(prev => prev.filter(t => t.id !== id)); }
    catch (e: any) { notifyError(t('common.error'), String(e)); }
  };

  const handleExport = async () => {
    if (!metrics) return;
    const base = String(versionDetails?.version_name || selectedVersionId || 'model')
      .trim().replace(/[^A-Za-z0-9._-]+/g, '_');
    try {
      const path = await saveDialog({
        defaultPath: `${t('analysisPanel.exportFilePrefix')}_${base}.json`,
        filters: [{ name: 'JSON', extensions: ['json'] }],
      });
      if (!path) return;
      const contents = JSON.stringify({ metrics, logs, fullData, report, exported_at: new Date().toISOString() }, null, 2);
      await invoke('write_analysis_export', { path, contents });
      success(t('analysisPanel.exportSavedTitle'), path);
    } catch (e: unknown) {
      notifyError(t('common.error'), e instanceof Error ? e.message : String(e));
    }
  };

  // ── Computed ───────────────────────────────────────────────────────────────

  const epochSummaries = fullData?.epoch_summaries || [];
  const derivedStats   = fullData?.derived_stats;
  const lossReductionPct = asFiniteNumber(derivedStats?.loss_reduction_pct);
  const overfittingGapPct = asFiniteNumber(derivedStats?.overfitting_gap_pct);
  const avgGradNorm      = asFiniteNumber(derivedStats?.avg_grad_norm);
  const totalLogEntries  = asFiniteNumber(derivedStats?.total_log_entries);
  const hasDerivedStats  = [lossReductionPct, overfittingGapPct, avgGradNorm, totalLogEntries]
    .some(v => v !== null);
  const hasVal         = logs.some(l => l.val_loss != null) || epochSummaries.some(s => s.val_loss != null);
  const hasGradNorm    = logs.some(l => l.grad_norm != null);
  // Bei Objekterkennung ersetzt die mAP-Karte die Klassifikations-Karte.
  // Nur mit mAP ist es ein Detektor; aeltere Analysen trugen hier auch die
  // Precision/Recall eines Textklassifikators ein.
  const hasDetectionMetrics = [fullData?.detection_metrics?.map50, fullData?.detection_metrics?.map50_95]
    .some(v => typeof v === 'number' && v > 0);

  // ── Early Returns ──────────────────────────────────────────────────────────

  // ── Rechtsklick-Menue und ⌘E ──
  useContextMenuActions(() => {
    const g = t('sidebar.nav.analysis');
    return [
      { id: 'an-ai', group: g, label: t('analysisPanel.aiAnalysis.startButton'), icon: Sparkles,
        disabled: !aiEnabled || !metrics || generatingReport,
        onSelect: () => { void runAIAnalysis(); } },
      { id: 'an-export', group: g, label: t('analysisPanel.header.exportButton'), icon: Download, shortcut: '⌘E',
        disabled: !metrics, onSelect: () => { void handleExport(); } },
      { id: 'an-templates', group: g, label: t('analysisPanel.menu.templates'), icon: BookOpen,
        onSelect: () => setShowTemplates(true) },
      { id: 'an-refresh', group: g, label: t('common.refresh'), icon: RefreshCw,
        disabled: !selectedVersionId || loadingAnalysis, onSelect: () => { void loadAnalysisData(); } },
    ];
  });
  usePageShortcuts({ e: metrics ? () => { void handleExport(); } : undefined });

  if (loading) return <div className="flex items-center justify-center py-24"><Loader2 className="w-8 h-8 text-gray-400 animate-spin" /></div>;
  if (!modelsWithVersions.length) return (
    <div className="space-y-6">
      <h1 className="ft-h1">{t('analysisPanel.title')}</h1>
      <div className="bg-white/5 rounded-2xl border border-white/10 p-14 text-center">
        <Layers className="w-12 h-12 text-gray-400 mx-auto mb-4 opacity-40" />
        <h3 className="text-xl font-semibold text-white mb-2">{t('analysisPanel.emptyState.noModel.title')}</h3>
        <p className="text-gray-400 text-sm">{t('analysisPanel.emptyState.noModel.description')}</p>
      </div>
    </div>
  );

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <div className="space-y-6 pb-12">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="ft-h1">{t('analysisPanel.title')}</h1>
          <p className="text-gray-400 mt-1 text-sm">{t('analysisPanel.subtitle')}</p>
        </div>
        <div className="flex items-center gap-2">
            <button onClick={() => setShowTemplates(p => !p)} className="flex items-center gap-1.5 px-3 py-2 bg-white/5 hover:bg-white/10 rounded-lg text-gray-300 text-sm border border-white/10 transition-all">
            <BookOpen className="w-4 h-4" /><span>{t('analysisPanel.header.templatesButton', { count: String(templates.length) })}</span>
            </button>
          {metrics && (
            <button onClick={handleExport} className="flex items-center gap-1.5 px-3 py-2 bg-white/5 hover:bg-white/10 rounded-lg text-gray-300 text-sm border border-white/10 transition-all">
              <Download className="w-4 h-4" />{t('analysisPanel.header.exportButton')}
            </button>
          )}
          <button onClick={loadAnalysisData} disabled={!selectedVersionId || loadingAnalysis} className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-gray-400 hover:text-white transition-all disabled:opacity-40" title={t('analysisPanel.header.refreshButton')}>
            <RefreshCw className={`w-5 h-5 ${loadingAnalysis ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Templates Panel */}
      {showTemplates && (
        <div className="bg-white/5 rounded-xl border border-white/10 p-5">
          <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2"><BookOpen className="w-4 h-4" />{t('analysisPanel.templates.title')}</h3>
          {templates.length === 0 ? (
            <p className="text-gray-500 text-sm text-center py-5">{t('analysisPanel.templates.emptyText')}</p>
          ) : (
            <div className="space-y-2">
              {templates.map(template => (
                <div key={template.id} className="flex items-center justify-between p-3 bg-white/5 rounded-lg border border-white/5">
                  <div>
                    <div className="text-white font-medium text-sm">{tplName(template, t)}</div>
                    {template.description && <div className="text-gray-400 text-xs mt-0.5">{tplDescription(template, t)}</div>}
                    <div className="text-gray-600 text-xs mt-0.5 flex items-center gap-1.5">
                      {template.source === 'ai' ? <Bot className="w-3.5 h-3.5" /> : <User className="w-3.5 h-3.5" />}
                      <span>{template.source === 'ai' ? t('analysisPanel.templates.sourceAI') : t('analysisPanel.templates.sourceUser')}</span>
                      <span>·</span>
                      <span>{formatDate(template.created_at, language)}</span>
                    </div>
                  </div>
                  <button onClick={() => deleteTemplate(template.id)} className="p-1.5 text-gray-500 hover:text-red-400 transition-colors"><Trash2 className="w-3.5 h-3.5" /></button>
                </div>
              ))}
            </div>
          )}
          {fullData?.config && (
            <div className="mt-3 pt-3 border-t border-white/10">
              {!showSaveTemplate ? (
                  <button onClick={() => setShowSaveTemplate(true)} className={`flex items-center gap-2 px-4 py-2 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-lg text-white text-sm hover:opacity-90 transition-all`}>
                  <Save className="w-4 h-4" />{t('analysisPanel.templates.saveCurrentButton')}
                  </button>
                ) : (
                <div className="space-y-2">
                  <input value={templateName} onChange={e => setTemplateName(e.target.value)} placeholder={t('analysisPanel.templates.nameInput')} className="w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm focus:outline-none focus:border-white/30" />
                  <input value={templateDesc} onChange={e => setTemplateDesc(e.target.value)} placeholder={t('analysisPanel.templates.descriptionInput')} className="w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm focus:outline-none focus:border-white/30" />
                  <div className="flex gap-2">
                    <button onClick={saveCurrentParamsAsTemplate} disabled={!templateName.trim()} className={`flex-1 py-2 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-lg text-white text-sm disabled:opacity-40`}>{t('analysisPanel.templates.saveButton')}</button>
                    <button onClick={() => setShowSaveTemplate(false)} className="px-4 py-2 bg-white/5 rounded-lg text-gray-300 text-sm hover:bg-white/10">{t('analysisPanel.templates.cancelButton')}</button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Modell & Version */}
      <div className="bg-white/5 rounded-xl border border-white/10 p-4">
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-xs text-gray-400 mb-1.5">{t('analysisPanel.modelSelector.modelLabel')}</label>
            <div className="relative">
              <select value={selectedModelId || ''} onChange={e => setSelectedModelId(e.target.value)} className="w-full px-3 py-2.5 bg-white/5 border border-white/10 rounded-lg text-white text-sm appearance-none focus:outline-none focus:border-white/30">
                {modelsWithVersions.map(m => <option key={m.id} value={m.id} className="bg-slate-800">{m.name}</option>)}
              </select>
              <ChevronDown className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400 pointer-events-none" />
            </div>
          </div>
          <div>
            <label className="block text-xs text-gray-400 mb-1.5 flex items-center gap-1"><GitBranch className="w-3 h-3" />{t('analysisPanel.modelSelector.versionLabel')}</label>
            <div className="relative">
              <select value={selectedVersionId || ''} onChange={e => setSelectedVersionId(e.target.value)} disabled={!modelsWithVersions.find(m => m.id === selectedModelId)?.versions.length} className="w-full px-3 py-2.5 bg-white/5 border border-white/10 rounded-lg text-white text-sm appearance-none focus:outline-none focus:border-white/30 disabled:opacity-50">
                {modelsWithVersions.find(m => m.id === selectedModelId)?.versions.map(v => (
                  <option key={v.id} value={v.id} className="bg-slate-800">
                    {v.is_root ? t('analysisPanel.modelSelector.versionOriginalPrefix') : ''}{v.name}{v.is_root ? t('analysisPanel.modelSelector.versionOriginalSuffix') : t('analysisPanel.modelSelector.versionSuffix').replace('{n}', String(v.version_number))}
                  </option>
                )) || <option value="">–</option>}
              </select>
              <ChevronDown className="absolute right-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400 pointer-events-none" />
            </div>
          </div>
        </div>
      </div>

      {loadingAnalysis && <div className="flex items-center justify-center py-14"><Loader2 className="w-10 h-10 text-purple-400 animate-spin" /></div>}

      {!loadingAnalysis && selectedVersionId && !metrics && (
        <div className="bg-white/5 rounded-2xl border border-white/10 p-14 text-center">
          <AlertCircle className="w-12 h-12 text-amber-400 mx-auto mb-3 opacity-80" />
          <h3 className="text-lg font-semibold text-white mb-1">{t('analysisPanel.emptyState.noData.title')}</h3>
          <p className="text-gray-400 text-sm">{t('analysisPanel.emptyState.noData.description')}</p>
        </div>
      )}

      {!loadingAnalysis && metrics && (
        <div className="space-y-5">

          {/* ── Metriken-Karten ─────────────────────────────────────────────── */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            {[
              { label: t('analysisPanel.metricCards.finalTrainLoss'), value: metrics.final_train_loss.toFixed(4), sub: t('analysisPanel.metricCards.valLabel').replace('{value}', metrics.final_val_loss?.toFixed(4) || 'N/A'), icon: <TrendingDown className="w-4 h-4 text-blue-400" />, color: 'text-blue-400' },
              { label: t('analysisPanel.metricCards.epochsSteps'), value: t('analysisPanel.metricCards.epochsValue', { count: metrics.total_epochs }), sub: t('analysisPanel.metricCards.stepsLabel', { count: metrics.total_steps.toLocaleString() }), icon: <Activity className="w-4 h-4 text-purple-400" />, color: 'text-purple-400' },
              { label: t('analysisPanel.metricCards.duration'), title: t('analysisPanel.metricCards.durationHint'), value: formatDuration(metrics.training_duration_seconds), sub: metrics.best_epoch ? t('analysisPanel.metricCards.bestEpoch').replace('{epoch}', String(metrics.best_epoch)) : '–', icon: <Clock className="w-4 h-4 text-yellow-400" />, color: 'text-yellow-400' },
              { label: t('analysisPanel.metricCards.status'), value: t('analysisPanel.metricCards.statusDone'), sub: formatDate(metrics.created_at, language), icon: <CheckCircle className="w-4 h-4 text-green-400" />, color: 'text-green-400' },
            ].map((c, i) => (
              <div key={i} className="bg-white/5 rounded-xl border border-white/10 p-4" title={'title' in c ? c.title : undefined}>
                <div className="flex items-center justify-between mb-2">{c.icon}<span className="text-xs text-gray-400">{c.label}</span></div>
                <div className={`text-xl font-bold ${c.color}`}>{c.value}</div>
                <div className="text-xs text-gray-500 mt-0.5">{c.sub}</div>
              </div>
            ))}
          </div>

          {/* ── Abgeleitete Statistiken ─────────────────────────────────────── */}
          {hasDerivedStats && (
            <div className="bg-white/5 rounded-xl border border-white/10 p-4">
              <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2"><Zap className="w-4 h-4 text-yellow-400" />{t('analysisPanel.derivedStats.title')}</h3>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                {lossReductionPct !== null && (
                  <div className="bg-emerald-500/10 border border-emerald-500/20 rounded-lg p-3 text-center">
                    <div className="text-gray-400 mb-0.5">{t('analysisPanel.derivedStats.lossReduction')}</div>
                    <div className="text-emerald-400 font-bold text-lg">{lossReductionPct}%</div>
                  </div>
                )}
                {overfittingGapPct !== null && (() => {
                  // Mit Epochen-Verlauf entscheidet der Trend (wie im Indikator), sonst die Prozentschwelle.
                  const warn = isOverfittingTrend(epochSummaries) ?? Math.abs(overfittingGapPct) > 20;
                  return (
                    <div className={`rounded-lg p-3 text-center ${warn ? 'bg-amber-500/10 border border-amber-500/20' : 'bg-white/5 border border-white/10'}`} title={t('analysisPanel.derivedStats.overfittingGapHint')}>
                      <div className="text-gray-400 mb-0.5">{t('analysisPanel.derivedStats.overfittingGap')}</div>
                      <div className={`font-bold text-lg ${warn ? 'text-amber-400' : 'text-white'}`}>{overfittingGapPct > 0 ? '+' : ''}{overfittingGapPct}%</div>
                    </div>
                  );
                })()}
                {avgGradNorm !== null && (
                  <div className="bg-white/5 border border-white/10 rounded-lg p-3 text-center">
                    <div className="text-gray-400 mb-0.5">{t('analysisPanel.derivedStats.avgGradNorm')}</div>
                    <div className="text-white font-bold text-lg">{avgGradNorm}</div>
                  </div>
                )}
                {totalLogEntries !== null && (
                  <div className="bg-white/5 border border-white/10 rounded-lg p-3 text-center">
                    <div className="text-gray-400 mb-0.5">{t('analysisPanel.derivedStats.logEntries')}</div>
                    <div className="text-white font-bold text-lg">{totalLogEntries}</div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── Charts ─────────────────────────────────────────────────────── */}
          {(logs.length > 1 || epochSummaries.length > 0) && (
            <div className="space-y-4">
              {/* Smoothing Toggle */}
              <div className="bg-white/5 rounded-xl border border-white/10 p-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Zap className="w-4 h-4 text-blue-400" />
                  <span className="text-sm text-gray-300">{t('analysisPanel.smoothing.label')}</span>
                  <span className="text-xs text-gray-500">{t('analysisPanel.smoothing.description')}</span>
                </div>
                <button
                  onClick={() => setEnableSmoothing(!enableSmoothing)}
                  className={`relative w-11 h-6 rounded-full transition-all ${enableSmoothing ? 'bg-blue-500' : 'bg-white/10'}`}
                >
                  <div className={`absolute top-0.5 w-5 h-5 rounded-full bg-white shadow transition-transform ${enableSmoothing ? 'translate-x-5' : 'translate-x-0.5'}`} />
                </button>
              </div>

              {/* 1. Großer Loss-Chart – volle Breite, immer zuerst */}
              {logs.length > 1 && (
                <div className="grid grid-cols-1">
                  <BigLossChart logs={logs} label={t(hasVal ? 'analysisPanel.charts.bigLoss.titleWithVal' : 'analysisPanel.charts.bigLoss.title', { n: logs.length })} enableSmoothing={enableSmoothing} />
                </div>
              )}

              {/* 2. Epoch-Level + Overfitting-Gap nebeneinander */}
              {epochSummaries.length > 0 && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <EpochLossLineChart summaries={epochSummaries} enableSmoothing={enableSmoothing} />
                  {hasVal
                    ? <OverfittingGapChart summaries={epochSummaries} />
                    : <EpochDurationBar summaries={epochSummaries} />
                  }
                </div>
              )}

              {/* 3. Loss-Verbesserung + LR-Schedule nebeneinander */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {epochSummaries.length > 1 && <EpochImprovementChart summaries={epochSummaries} />}
                {logs.length > 1 && <LrScheduleChart logs={logs} />}
              </div>

              {/* 4. Gradient Norm + (optional) Epoch-Dauer wenn Val schon woanders ist */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {hasGradNorm && <GradNormChart logs={logs} />}
                {hasVal && epochSummaries.length > 0 && <EpochDurationBar summaries={epochSummaries} />}
              </div>

              {/* 4a. Detektions-Metriken (YOLO). Accuracy sagt bei einem
                   Detektor nichts aus — hier zaehlt mAP. */}
              {(() => {
                const dm = fullData?.detection_metrics;
                if (!dm || !hasDetectionMetrics) return null;
                const entries: Array<[string, number | null | undefined]> = [
                  [t('analysisPanel.detection.map50'), dm.map50],
                  [t('analysisPanel.detection.map5095'), dm.map50_95],
                  [t('analysisPanel.classification.precision'), dm.precision],
                  [t('analysisPanel.classification.recall'), dm.recall],
                ];
                const available = entries.filter(([, v]) => typeof v === 'number' && v > 0);
                if (available.length === 0) return null;
                return (
                  <div className="bg-white/5 rounded-xl border border-white/10 p-4">
                    <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
                      <Target className="w-4 h-4 text-orange-400" />
                      {t('analysisPanel.detection.title')}
                    </h3>
                    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                      {available.map(([label, value]) => (
                        <div key={label} className="rounded-lg bg-black/20 border border-white/5 p-3">
                          <p className="text-gray-400 text-xs mb-1">{label}</p>
                          <p className="text-white text-lg font-semibold tabular-nums">
                            {((value as number) * 100).toFixed(1)}%
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })()}

              {/* 4b. Klassifikations-Metriken.
                   Die Engine liefert accuracy/f1/precision/recall im
                   Manifest wie im complete-Event — angezeigt wurde bisher
                   ausschliesslich der Loss, also gerade nicht die Zahl, an
                   der man ein Klassifikationsmodell beurteilt. */}
              {fullData?.classification_metrics && !hasDetectionMetrics && (
                (() => {
                  const cm = fullData.classification_metrics;
                  const entries: Array<[string, number | null | undefined]> = [
                    [t('analysisPanel.classification.accuracy'), cm.accuracy],
                    [t('analysisPanel.classification.f1'), cm.f1],
                    [t('analysisPanel.classification.precision'), cm.precision],
                    [t('analysisPanel.classification.recall'), cm.recall],
                  ];
                  const available = entries.filter(([, v]) => typeof v === 'number' && v > 0);
                  if (available.length === 0) return null;
                  return (
                    <div className="bg-white/5 rounded-xl border border-white/10 p-4">
                      <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
                        <Target className="w-4 h-4 text-emerald-400" />
                        {t('analysisPanel.classification.title')}
                      </h3>
                      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                        {available.map(([label, value]) => (
                          <div key={label} className="rounded-lg bg-black/20 border border-white/5 p-3">
                            <p className="text-gray-400 text-xs mb-1">{label}</p>
                            <p className="text-white text-lg font-semibold tabular-nums">
                              {((value as number) * 100).toFixed(1)}%
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  );
                })()
              )}

              {/* 4c. Aufgabenspezifische Kennzahlen: LLM, Spracherkennung,
                   Embeddings, NER, Segmentierung … — mit Vorher-Wert, wo
                   das Plugin vor dem Training gemessen hat. */}
              {(() => {
                const tiles = buildTaskMetricTiles(fullData?.task_metrics);
                if (tiles.length === 0) return null;
                return (
                  <div className="bg-white/5 rounded-xl border border-white/10 p-4">
                    <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
                      <Target className="w-4 h-4 text-violet-400" />
                      {t('analysisPanel.taskMetrics.title')}
                    </h3>
                    <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
                      {tiles.map(tile => {
                        const better = improved(tile);
                        return (
                          <div key={tile.key} className="rounded-lg bg-black/20 border border-white/5 p-3">
                            <p className="text-gray-400 text-xs mb-1 truncate" title={tile.key}>
                              {t(`analysisPanel.taskMetrics.labels.${tile.key}`, tile.key)}
                            </p>
                            <p className="text-white text-lg font-semibold tabular-nums">{formatMetric(tile.value, tile.rate)}</p>
                            {tile.before !== undefined && (
                              <p className={`text-[11px] tabular-nums ${better === undefined ? 'text-gray-500' : better ? 'text-emerald-400' : 'text-red-400'}`}>
                                {t('analysisPanel.taskMetrics.before').replace('{value}', formatMetric(tile.before, tile.rate))}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}

              {/* 5. Hardware + Dataset Info */}
              {fullData && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="bg-white/5 rounded-xl border border-white/10 p-4">
                    <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2"><Cpu className="w-4 h-4 text-blue-400" />{t('analysisPanel.hardware.title')}</h3>
                    <div className="space-y-1.5 text-xs">
                      {Object.entries(fullData.hardware).map(([k, v]) =>
                        v !== null && v !== undefined ? (
                          <div key={k} className="flex justify-between"><span className="text-gray-400">{k}</span><span className="text-white font-medium">{String(v)}</span></div>
                        ) : null
                      )}
                    </div>
                  </div>
                  <div className="bg-white/5 rounded-xl border border-white/10 p-4">
                    <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2"><Database className="w-4 h-4 text-purple-400" />{t('analysisPanel.datasetModel.title')}</h3>
                    <div className="space-y-1.5 text-xs">
                      {Object.entries({ ...fullData.dataset_info, ...fullData.model_info })
                        // Sequenzlaenge gibt es nur bei Textmodellen. Bei einem
                        // Bild-Training stand hier "max_seq_length 128", ohne
                        // dass der Wert irgendetwas bedeutet haette.
                        .filter(([k]) => !(k === 'max_seq_length' && isImageArchitecture(fullData.model_info?.architecture)))
                        .map(([k, v]) =>
                        v !== null && v !== undefined ? (
                          <div key={k} className="flex justify-between"><span className="text-gray-400">{k}</span><span className="text-white font-medium">{String(v)}</span></div>
                        ) : null
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ── Epoch-Tabelle ───────────────────────────────────────────────── */}
          {epochSummaries.length > 0 && (
            <div className="bg-white/5 rounded-xl border border-white/10 overflow-hidden">
              <button onClick={() => setShowEpochTable(p => !p)} className="w-full flex items-center justify-between p-4 hover:bg-white/5 transition-colors">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2"><Target className="w-4 h-4" />{t('analysisPanel.epochTable.title', { count: String(fullData?.training_summary?.total_epochs ?? epochSummaries.length) })}</h3>
                {showEpochTable ? <ChevronUp className="w-4 h-4 text-gray-400" /> : <ChevronDown className="w-4 h-4 text-gray-400" />}
              </button>
              {showEpochTable && (
                <div className="p-4 pt-0 overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-left text-gray-400 border-b border-white/10">
                        {[t('analysisPanel.epochTable.colEpoch'), t('analysisPanel.epochTable.colAvgTrainLoss'), t('analysisPanel.epochTable.colMinLoss'), t('analysisPanel.epochTable.colValLoss'), t('analysisPanel.epochTable.colDuration'), t('analysisPanel.epochTable.colSteps')].map(h => <th key={h} className="pb-2 pr-4">{h}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {epochSummaries.map((e, i) => (
                        <tr key={i} className="border-b border-white/5 hover:bg-white/5 transition-colors">
                          <td className="py-2 pr-4 text-white font-medium">{e.epoch}</td>
                          <td className="py-2 pr-4 text-blue-400">{e.avg_train_loss?.toFixed(4) || '–'}</td>
                          <td className="py-2 pr-4 text-emerald-400">{e.min_train_loss?.toFixed(4) || '–'}</td>
                          <td className="py-2 pr-4 text-purple-400">{e.val_loss?.toFixed(4) || 'N/A'}</td>
                          <td className="py-2 pr-4 text-gray-300">{formatDuration(e.duration_seconds)}</td>
                          <td className="py-2 text-gray-400">{e.steps}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* ── KI-Analyse ──────────────────────────────────────────────────── */}
          <div className="bg-gradient-to-br from-purple-500/10 via-blue-500/5 to-transparent rounded-2xl border border-purple-500/20 p-6 space-y-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-xl bg-purple-500/20 border border-purple-500/30 flex items-center justify-center"><Brain className="w-5 h-5 text-purple-400" /></div>
                <div>
                  <h2 className="text-lg font-bold text-white">{t('analysisPanel.aiAnalysis.title')}</h2>
                  <p className="text-xs text-gray-400">
                    {report ? `${providerLabel(report.provider)} · ${report.model} · ${formatDate(report.generated_at, language)}`
                      : aiEnabled ? `${providerLabel(aiProvider)} · ${aiModel}` : t('analysisPanel.aiAnalysis.notEnabledDescription')}
                  </p>
                </div>
              </div>
              {report && (
                <div className="flex items-center gap-2">
                  <button onClick={runAIAnalysis} disabled={generatingReport || !aiEnabled} className="flex items-center gap-1.5 px-3 py-1.5 bg-white/5 hover:bg-white/10 rounded-lg text-xs text-gray-300 border border-white/10 transition-all disabled:opacity-40">
                    <RotateCcw className="w-3 h-3" />{t('analysisPanel.aiAnalysis.reanalyzeButton')}
                  </button>
                  <button onClick={async () => {
                    try { await invoke('delete_ai_analysis_report', { versionId: selectedVersionId }); setReport(null); setChatMessages([]); setShowChat(false); setAiRecommendedParams(null); }
                    catch (e: any) { notifyError(t('common.error'), String(e)); }
                  }} className="p-1.5 bg-white/5 hover:bg-red-500/20 rounded-lg text-gray-400 hover:text-red-400 border border-white/10 transition-all">
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </div>

            {!aiEnabled && !report && (
              <div className="flex items-center gap-3 p-4 bg-amber-500/10 border border-amber-500/20 rounded-xl">
                <AlertCircle className="w-5 h-5 text-amber-400 shrink-0" />
                <div>
                  <div className="text-amber-300 text-sm font-medium">{t('analysisPanel.aiAnalysis.notEnabledTitle')}</div>
                  <div className="text-amber-400/70 text-xs mt-0.5">{t('analysisPanel.aiAnalysis.notEnabledDescription')}</div>
                </div>
              </div>
            )}

            {aiAnalysisError && !generatingReport && (
              <div className="flex items-start gap-2.5 p-3 rounded-xl bg-red-500/10 border border-red-500/30 mb-3">
                <AlertCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" />
                <div className="min-w-0 space-y-1">
                  <p className="text-red-300 text-xs font-medium">{t('analysisPanel.aiAnalysis.failedTitle')}</p>
                  <p className="text-red-200/80 text-xs break-words">{aiAnalysisError}</p>
                </div>
              </div>
            )}

            {aiTruncated && !generatingReport && (
              <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 mb-3">
                <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                <p className="text-amber-200/90 text-xs break-words">
                  {language === 'de'
                    ? 'Die Antwort wurde am Token-Limit abgeschnitten. In den Einstellungen ein groesseres Token-Budget waehlen und neu erzeugen.'
                    : 'The answer was cut off at the token limit. Pick a larger token budget in settings and regenerate.'}
                </p>
              </div>
            )}

            {!report && !generatingReport && aiEnabled && (
              <button onClick={runAIAnalysis} className={`w-full py-4 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-xl text-white font-semibold text-base hover:opacity-90 transition-all flex items-center justify-center gap-3 shadow-lg`}>
                <Sparkles className="w-5 h-5" />{t('analysisPanel.aiAnalysis.startButton')}
              </button>
            )}

            {generatingReport && (
              <div className="flex flex-col items-center justify-center gap-3 py-10 text-gray-300">
                <Loader2 className="w-8 h-8 animate-spin text-purple-400" />
                <span className="text-sm">{t('analysisPanel.aiAnalysis.generatingText').replace('{provider}', providerLabel(aiProvider))}</span>
                <span className="text-xs text-gray-500">{t('analysisPanel.aiAnalysis.generatingSubtext')}</span>
                {/* Bei hohem Budget denkt das Modell laenger — ohne Hinweis
                    wirkt die Seite haengend. */}
                {(aiSettings.tokenBudget === 'max' || aiSettings.tokenBudget === 'unlimited') && (
                  <span className="text-xs text-gray-500 max-w-sm text-center">{t('common.aiDeepThinking')}</span>
                )}
              </div>
            )}

            {report && !generatingReport && (
              <div className="space-y-4">
                {/* Gespeicherte Berichte bleiben in der Sprache ihrer Erstellung.
                    Statt stillschweigend fremdsprachigen Fließtext zu zeigen,
                    wird das benannt. Berichte ohne language-Feld stammen aus
                    älteren Versionen und werden nicht markiert. */}
                {report.language && report.language !== language && (
                  <div className="flex items-start gap-2 rounded-xl border border-amber-500/20 bg-amber-500/10 px-4 py-3">
                    <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                    <span className="text-xs text-amber-200">{t('analysisPanel.aiAnalysis.otherLanguageHint')}</span>
                  </div>
                )}
                <div className="bg-black/20 rounded-xl p-5 border border-white/10 max-h-[36rem] overflow-y-auto">
                  <ReportText text={report.report_text} />
                </div>

                {aiRecommendedParams ? (
                  <div className="p-4 bg-gradient-to-r from-white/[0.03] to-white/[0.03] border border-purple-500/30 rounded-xl">
                    <div className="flex items-start gap-3 mb-3">
                      <Sparkles className="w-5 h-5 text-purple-400 shrink-0 mt-0.5" />
                      <div>
                        <div className="text-sm font-semibold text-white">{t('analysisPanel.aiAnalysis.recommendedParams.title')}</div>
                        <div className="text-xs text-gray-400 mt-0.5">{t('analysisPanel.aiAnalysis.recommendedParams.countLabel', { count: String(Object.keys(aiRecommendedParams).length) })}</div>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5 mb-3">
                      {Object.entries(aiRecommendedParams).slice(0, 7).map(([k, v]) => (
                        <span key={k} className="px-2 py-0.5 bg-purple-500/20 rounded text-xs text-purple-200 font-mono">{k}: {String(v)}</span>
                      ))}
                      {Object.keys(aiRecommendedParams).length > 7 && (
                        <span className="px-2 py-0.5 bg-white/10 rounded text-xs text-gray-400">{t('analysisPanel.aiAnalysis.recommendedParams.moreLabel').replace('{n}', String(Object.keys(aiRecommendedParams).length - 7))}</span>
                      )}
                    </div>
                    {isCanvasRun ? (
                      // Ein Training-Template setzt Formularwerte — die ignoriert
                      // das Canvas-Plugin. Die Werte gehoeren in den Synapse Builder.
                      <div className="flex items-start gap-2 px-3 py-2.5 rounded-lg bg-white/5 border border-white/10 text-xs text-gray-300">
                        <Info className="w-3.5 h-3.5 mt-0.5 flex-shrink-0 text-purple-300" />
                        <span>{t('analysisPanel.aiAnalysis.recommendedParams.canvasHint')}</span>
                      </div>
                    ) : (
                    <button onClick={saveAIRecommendationAsTemplate} disabled={savingAITemplate} className={`w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-lg text-white text-sm font-medium hover:opacity-90 transition-all disabled:opacity-40`}>
                      {savingAITemplate ? <><Loader2 className="w-4 h-4 animate-spin" />{t('analysisPanel.aiAnalysis.recommendedParams.savingButton')}</> : <><Save className="w-4 h-4" />{t('analysisPanel.aiAnalysis.recommendedParams.saveButton')}</>}
                    </button>
                    )}
                  </div>
                ) : fullData?.config && (
                  <div className="text-xs text-gray-500 text-center py-2">
                    <Info className="w-3.5 h-3.5 inline mr-1" />{t('analysisPanel.noJsonNote')}
                  </div>
                )}

                <button onClick={() => setShowChat(p => !p)} className="w-full flex items-center justify-center gap-2 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-gray-300 hover:text-white transition-all text-sm font-medium">
                  <MessageSquare className="w-4 h-4" />
                  {showChat ? t('analysisPanel.aiAnalysis.chat.toggleHide') : t('analysisPanel.aiAnalysis.chat.toggleShow')}
                  {showChat ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                </button>

                <button
                  onClick={() => {
                    const excerpt = report.report_text.length > 900 ? report.report_text.slice(0, 900) + '\n…' : report.report_text;
                    openAICoach({
                      newChat: true,
                      prefill: `Ich bin auf der Analyse-Seite und habe diese KI-Analyse erhalten (Auszug):\n\n${excerpt}\n\nHilf mir bitte, konkrete nächste Schritte abzuleiten (Parameter, nächste Experimente, Risiken).`,
                      titleHint: 'Analyse-Followup',
                    });
                  }}
                  className="w-full flex items-center justify-center gap-2 py-3 bg-violet-500/10 hover:bg-violet-500/15 border border-violet-500/20 rounded-xl text-violet-200 hover:text-white transition-all text-sm font-medium"
                >
                  <Brain className="w-4 h-4" />
                  {t('analysisPanel.aiAnalysis.coach.button')}
                </button>

                {showChat && (
                  <div className="bg-black/20 rounded-xl border border-white/10 overflow-hidden">
                    <div className="h-96 overflow-y-auto p-4 space-y-3">
                      {chatMessages.length <= 1 && !chatLoading && (
                        <div className="text-center text-gray-500 text-sm py-10">
                          <MessageSquare className="w-8 h-8 mx-auto mb-2 opacity-40" />
                          {t('analysisPanel.aiAnalysis.chat.emptyHint')}
                        </div>
                      )}
                      {chatMessages.slice(1).map((msg, i) => (
                        <div key={i} className={`flex gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : ''}`}>
                          <div className={`w-7 h-7 rounded-full shrink-0 flex items-center justify-center ${msg.role === 'user' ? 'bg-purple-500/30' : 'bg-blue-500/20'}`}>
                            {msg.role === 'user' ? <User className="w-3.5 h-3.5 text-purple-300" /> : <Bot className="w-3.5 h-3.5 text-blue-300" />}
                          </div>
                          <div className={`max-w-[80%] rounded-xl px-3 py-2 text-sm leading-relaxed ${msg.role === 'user' ? 'bg-purple-500/20 text-white' : 'bg-white/5 text-gray-300'}`}>
                            {msg.role === 'assistant' ? <ReportText text={msg.content} /> : <div className="whitespace-pre-wrap">{msg.content}</div>}
                          </div>
                        </div>
                      ))}
                      {chatLoading && (
                        <div className="flex gap-3">
                          <div className="w-7 h-7 rounded-full bg-blue-500/20 flex items-center justify-center"><Bot className="w-3.5 h-3.5 text-blue-300" /></div>
                          <div className="bg-white/5 rounded-xl px-3 py-2"><Loader2 className="w-4 h-4 animate-spin text-gray-400" /></div>
                        </div>
                      )}
                      {chatRetryText && !chatLoading && (
                        <div className="pl-10">
                          <button
                            onClick={() => sendChatMessage(chatRetryText)}
                            className="px-3 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-500/30 text-red-200 text-xs font-medium transition-all"
                          >
                            {t('aiCoach.retryButton')}
                          </button>
                        </div>
                      )}
                      <div ref={chatEndRef} />
                    </div>
                    <div className="border-t border-white/10 p-3">
                      <GradientChatInput
                        value={chatInput}
                        onChange={setChatInput}
                        onSend={sendChatMessage}
                        loading={chatLoading}
                        placeholder={t('analysisPanel.aiAnalysis.chat.inputPlaceholder')}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* ── Training Logs ──────────────────────────────────────────────── */}
          {logs.length > 0 && (
            <div className="bg-white/5 rounded-xl border border-white/10 overflow-hidden">
              <button onClick={() => setShowLogTable(p => !p)} className="w-full flex items-center justify-between p-4 hover:bg-white/5 transition-colors">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2"><FileText className="w-4 h-4" />{t('analysisPanel.logTable.title', { count: String(logs.length) })}</h3>
                {showLogTable ? <ChevronUp className="w-4 h-4 text-gray-400" /> : <ChevronDown className="w-4 h-4 text-gray-400" />}
              </button>
              {showLogTable && (
                <div className="p-4 pt-0 max-h-72 overflow-y-auto">
                  <table className="w-full text-xs">
                    <thead className="sticky top-0 bg-slate-900">
                      <tr className="text-left text-gray-400 border-b border-white/10">
                        {[t('analysisPanel.logTable.colEpoch'), t('analysisPanel.logTable.colStep'), t('analysisPanel.logTable.colTrainLoss'), t('analysisPanel.logTable.colValLoss'), t('analysisPanel.logTable.colLr'), t('analysisPanel.logTable.colGradNorm'), t('analysisPanel.logTable.colTime')].map(h => <th key={h} className="pb-2 pr-3">{h}</th>)}
                      </tr>
                    </thead>
                    <tbody>
                      {logs.map((l, i) => (
                        <tr key={i} className="border-b border-white/5 hover:bg-white/5 transition-colors">
                          <td className="py-1.5 pr-3 text-white">{l.epoch}</td>
                          <td className="py-1.5 pr-3 text-gray-300">{l.step}</td>
                          <td className="py-1.5 pr-3 text-blue-400 font-medium">{l.train_loss.toFixed(4)}</td>
                          <td className="py-1.5 pr-3 text-emerald-400">{l.val_loss?.toFixed(4) || '–'}</td>
                          <td className="py-1.5 pr-3 text-amber-400 font-mono">{l.learning_rate.toExponential(2)}</td>
                          <td className="py-1.5 pr-3 text-purple-400">{l.grad_norm?.toFixed(3) || '–'}</td>
                          <td className="py-1.5 text-gray-500">{new Date(l.timestamp).toLocaleTimeString(dateLocale(language))}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

        </div>
      )}
    </div>
  );
}
