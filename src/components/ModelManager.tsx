// ModelManager.tsx – Modell-Verwaltung mit Plugin-Erkennung
// Portiert & erweitert aus desktop-app2

import { useState, useEffect, useCallback, useRef } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open } from '@tauri-apps/plugin-dialog';
import {
  Upload,
  FolderOpen,
  Download,
  Trash2,
  Search,
  HardDrive,
  Cloud,
  CheckCircle,
  AlertCircle,
  Loader2,
  FileBox,
  Cpu,
  Calendar,
  ExternalLink,
  X,
  RefreshCw,
  Puzzle,
  Ban,
  Heart,
  AlertTriangle,
  Plus,
  Play,
  Database,
  FlaskConical,
  Server,
} from 'lucide-react';
import { useContextMenuActions, type ContextMenuAction } from '../ui/contextMenuRegistry';
import { usePageShortcuts } from '../ui/usePageShortcuts';
import { navigateToModel, type AppView } from '../ui/navigationEvents';
import { useTheme } from '../contexts/ThemeContext';
import { useNotification } from '../contexts/NotificationContext';
import { usePageContext } from '../contexts/PageContext';
import { onCoachCommand, consumePendingCoachCommand, type CoachCommand } from '../ai/coachToolEvents';
import { useLanguage, type Language } from '../contexts/LanguageContext';
import { useEscapeKey } from '../hooks/useEscapeKey';
import { detectPlugin, detectPluginForModel, PLUGINS, type ModelDetectionInfo } from '../plugins/registry';
import type { ModelConfig } from '../plugins/types';
import { dateLocale } from '../utils/dateLocale';
import { submitSupportTicket } from '../utils/supportTicket';
import ModalPortal from './ui/ModalPortal';
import BlankModelPanel from './BlankModelPanel';
import { pluginName, pluginDescription } from '../plugins/pluginText';

// ============ Types ============

interface ModelInfo {
  id: string;
  name: string;
  source: 'local' | 'huggingface';
  source_path: string | null;
  size_bytes: number;
  file_count: number;
  created_at: string;
  model_type: string | null;
  /** Beim Import von Hand zugeordnetes Plugin, falls die Erkennung nichts fand. */
  plugin_override?: string | null;
  /** Ordner des Modells auf der Festplatte. */
  local_path?: string;
}

interface HuggingFaceModel {
  id: string;
  author?: string;
  downloads?: number;
  likes?: number;
  pipeline_tag?: string;
}

type ImportMode = 'local' | 'huggingface' | 'new';

// ============ Helpers ============

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function formatDate(dateString: string, language: Language): string {
  return new Date(dateString).toLocaleDateString(dateLocale(language), {
    day: '2-digit', month: '2-digit', year: 'numeric',
    hour: '2-digit', minute: '2-digit',
  });
}

function formatDownloads(n: number | undefined): string {
  if (!n) return '0';
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
  return n.toString();
}

// ============ Plugin-Badge ============

/**
 * HuggingFace-`pipeline_tag` -> Architektur-Hinweis.
 *
 * Der Tag steht in den Suchergebnissen bereits zur Verfügung und ist ein
 * verlässlicheres Signal als der Modellname. Ohne ihn wurde z.B.
 * `distilbert/distilgpt2` als Encoder geführt und erst beim Trainingsstart
 * abgewiesen — nach über 1,5 GB Download.
 */
/**
 * Aufgabenarten, für die es kein Plugin gibt.
 *
 * Seq2Seq (Übersetzung, Zusammenfassung) und Audio sind seit 1.2.17 abgedeckt
 * und stehen deshalb nicht mehr hier — sonst wies der Import-Dialog Modelle ab,
 * die inzwischen trainierbar sind, noch bevor die Erkennung überhaupt lief.
 * Textgenerierung (Decoder-LLMs) trainiert seit dem causal-lm-Plugin ebenfalls.
 */
const UNSUPPORTED_PIPELINE_TAGS: Record<string, string> = {
  // SpeechT5 und VITS / MMS-TTS erkennt das Plugin text-to-speech am Namen;
  // hier landen nur die uebrigen TTS-Modelle.
  'text-to-speech': 'Sprachsynthese mit einer Architektur, die FrameTrain nicht kennt (trainierbar: microsoft/speecht5_tts; nur zum Testen: VITS / MMS-TTS)',
  'text-to-audio': 'Audiogenerierung',
  'image-to-image': 'Bild-zu-Bild',
  // Bekannte Detektoren (YOLO, RT-DETR, DETR, YOLOS) erkennt detectPlugin vorher;
  // hier landen nur unbekannte Architekturen wie OWLv2 oder Grounding DINO.
  'object-detection': 'Objekterkennung mit einer Architektur ohne Plugin (unterstützt: YOLO/RT-DETR über Ultralytics sowie DETR, RT-DETR und YOLOS im HuggingFace-Format)',
  'image-segmentation': 'Bildsegmentierung',
};

/** Aufgabenarten, die ein Plugin auch ohne bekannten Modellnamen trainiert. */
const SUPPORTED_PIPELINE_TAGS = new Set([
  'text-generation', 'conversational',
  // Diffusion-LoRA (text_to_image_lora) und Vision-Language-Modelle
  'text-to-image', 'image-text-to-text', 'image-to-text', 'visual-question-answering',
]);

/** Prüft ein HF-Suchergebnis, bevor irgendetwas heruntergeladen wird. */
export function checkHfModelSupport(
  modelId: string,
  pipelineTag?: string,
): { supported: boolean; reason?: string } {
  // Zuerst die Plugin-Erkennung: ein echtes YOLO-Modell traegt den
  // pipeline_tag "object-detection", wird aber vom YOLO-Plugin trainiert.
  // Frueher gewann der Tag — dann stand bei Ultralytics/YOLO11 "Für Training
  // nicht geeignet ... dafür ein YOLO-Modell nutzen".
  const result = detectPlugin(modelId);
  if (result.supported) return { supported: true };
  // Ein Decoder-LLM mit unbekanntem Namen: das LLM-Plugin laedt jede
  // AutoModelForCausalLM-Architektur (mit Hinweis, wenn sie ungeprueft ist).
  if (pipelineTag && SUPPORTED_PIPELINE_TAGS.has(pipelineTag)) return { supported: true };

  const tagReason = pipelineTag ? UNSUPPORTED_PIPELINE_TAGS[pipelineTag] : undefined;
  if (tagReason) {
    return {
      supported: false,
      // Der Satz nannte frueher nur Sequenzklassifikation. Seit 1.2.17 kommen
      // Bild, Audio und Seq2Seq dazu — die alte Formulierung log den Nutzer an.
      reason: `Dieses Modell ist für ${tagReason} gedacht. FrameTrain trainiert derzeit Textklassifikation (BERT & verwandte), NER/Token-Klassifikation, Sentence Embeddings, Bild-, Audio- und Videoklassifikation, Seq2Seq (T5/BART) Decoder-LLMs (Llama, Qwen, Mistral, Gemma, Phi), Stable-Diffusion-LoRA, Vision-Language-Modelle sowie Objekterkennung (YOLO, RT-DETR, DETR, YOLOS).`,
    };
  }
  return { supported: false, reason: (result as { supported: false; reason: string }).reason };
}

/**
 * Zeigt das Plugin eines Modells — entweder fuer ein importiertes Modell
 * (`model`, inklusive manueller Zuordnung) oder fuer eine reine
 * HuggingFace-ID aus der Suche (`modelNameOrPath`).
 */
function PluginBadge({ model, modelNameOrPath, configJson }: {
  model?: ModelDetectionInfo;
  modelNameOrPath?: string;
  configJson?: ModelConfig;
}) {
  const result = model
    ? detectPluginForModel(model)
    : detectPlugin(modelNameOrPath ?? '', configJson);
  const { t } = useLanguage();
  if (result.supported) {
    const manual = Boolean(model?.plugin_override);
    return (
      <span
        className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/15 border border-emerald-500/30 text-emerald-400"
        title={manual ? t('modelManager.pluginAssignedManually') : undefined}
      >
        <Puzzle className="w-3 h-3" />
        {pluginName(result.plugin, t)}
        {manual && <span className="text-emerald-500/70">·</span>}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium bg-white/5 border border-white/10 text-gray-500">
      <Ban className="w-3 h-3" />
      {t('modelManager.noPlugin')}
    </span>
  );
}

// ============ Unbekanntes Modell: Plugin zuordnen ============

/**
 * Fragt direkt nach dem Import, welches Plugin zu einem nicht erkannten
 * Modell gehoert.
 *
 * Vorher fiel das erst viel spaeter auf — im Labor oder im Tests-Bereich stand
 * dann nur "wird noch nicht unterstuetzt", ohne Weg nach vorn. Hier gibt es
 * drei Ausgaenge: Plugin zuordnen, ohne Plugin weiterarbeiten (Dev Train /
 * Dev Test) oder sagen, welches Plugin fehlt.
 */
export function UnknownModelDialog({ model, mode = 'unknown', userId, userEmail, onClose, onAssigned }: {
  model: ModelInfo;
  /** 'unknown' direkt nach dem Import, 'change' beim Korrigieren einer Erkennung. */
  mode?: 'unknown' | 'change';
  /** Fuer das Support-Ticket, in dem der Plugin-Wunsch beim Manager landet. */
  userId?: string;
  userEmail?: string;
  onClose: () => void;
  onAssigned: () => void;
}) {
  const { t } = useLanguage();
  const { success, error, warning } = useNotification();
  const [step, setStep] = useState<'choose' | 'request'>('choose');
  // Beim Korrigieren steht die aktuelle Zuordnung schon zur Wahl.
  const detected = detectPluginForModel(model);
  const [pluginId, setPluginId] = useState<string | null>(
    mode === 'change' && detected.supported ? detected.plugin.id : null,
  );
  const [note, setNote] = useState('');
  const [busy, setBusy] = useState(false);
  useEscapeKey(onClose);
  // Die aktuelle Zuordnung steht oft weit unten — beim Oeffnen dorthin rollen.
  const initialRef = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    initialRef.current?.scrollIntoView?.({ block: 'center' });
  }, []);

  // Canvas-Netze entstehen im Synapse Builder, nicht beim Import — als
  // Auswahl waeren sie hier nur eine falsche Faehrte.
  const choices = PLUGINS.filter((p) => p.id !== 'canvas');

  const assign = async () => {
    if (!pluginId) return;
    setBusy(true);
    try {
      await invoke('set_model_plugin', { modelId: model.id, pluginId });
      const chosen = choices.find((p) => p.id === pluginId);
      const name = chosen ? pluginName(chosen, t) : pluginId;
      success(
        t('modelManager.unknownModel.assignedTitle'),
        t('modelManager.unknownModel.assignedDetail', { model: model.name, plugin: name }),
      );
      onAssigned();
    } catch (err: unknown) {
      error(t('common.error'), err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  /** Nimmt eine von Hand gesetzte Zuordnung zurueck – danach zaehlt wieder die Erkennung. */
  const clearAssignment = async () => {
    setBusy(true);
    try {
      await invoke('set_model_plugin', { modelId: model.id, pluginId: null });
      success(t('modelManager.unknownModel.clearedTitle'), t('modelManager.unknownModel.clearedDetail', { model: model.name }));
      onAssigned();
    } catch (err: unknown) {
      error(t('common.error'), err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  /**
   * Speichert den Wunsch lokal und schickt ihn als Support-Ticket an den
   * Manager. Die lokale Ablage kommt zuerst: ohne Netz waere der Wunsch sonst
   * verloren, und der Nutzer hat ihn schon getippt.
   */
  const sendRequest = async () => {
    setBusy(true);
    try {
      await invoke('record_plugin_request', {
        modelName: model.name, modelType: model.model_type ?? null, note,
      });
    } catch (err: unknown) {
      error(t('common.error'), err instanceof Error ? err.message : String(err));
      setBusy(false);
      return;
    }

    try {
      await submitSupportTicket({
        userId: userId ?? '',
        email: userEmail,
        subject: t('modelManager.unknownModel.ticketSubject', { name: model.name }),
        message: t('modelManager.unknownModel.ticketBody', {
          name: model.name,
          type: model.model_type ?? t('modelManager.unknownModel.unknownType'),
          note,
        }),
      });
      success(t('modelManager.unknownModel.requestSentTitle'), t('modelManager.unknownModel.requestSentDetail'));
    } catch {
      // Kein Netz oder Manager nicht erreichbar: der Wunsch liegt lokal, und
      // der Nutzer erfaehrt genau das — statt einer Erfolgsmeldung, die nicht
      // stimmt.
      warning(t('modelManager.unknownModel.requestOfflineTitle'), t('modelManager.unknownModel.requestOfflineDetail'));
    } finally {
      setBusy(false);
      onClose();
    }
  };

  return (
    <ModalPortal><div className="fixed inset-0 z-[9999] flex items-center justify-center" style={{ background: 'rgba(0,0,0,0.75)', backdropFilter: 'blur(8px)' }}>
      <div className="bg-slate-900 border border-white/10 rounded-2xl shadow-2xl w-full max-w-lg mx-4 overflow-hidden flex flex-col max-h-[85vh]">
        <div className="h-1 bg-gradient-to-r from-amber-500 to-amber-500" />
        <div className="p-6 pb-4 flex items-start gap-4">
          <div className="w-10 h-10 rounded-full bg-amber-500/20 border border-amber-500/40 flex items-center justify-center flex-shrink-0">
            <Puzzle className="w-5 h-5 text-amber-400" />
          </div>
          <div className="min-w-0">
            <h2 className="text-white font-semibold text-lg">
              {t(mode === 'change' ? 'modelManager.unknownModel.changeTitle' : 'modelManager.unknownModel.title')}
            </h2>
            <p className="text-gray-400 text-sm mt-1.5 leading-relaxed">
              {t(mode === 'change' ? 'modelManager.unknownModel.changeDescription' : 'modelManager.unknownModel.description', {
                name: model.name,
                type: model.model_type ?? t('modelManager.unknownModel.unknownType'),
              })}
            </p>
          </div>
        </div>

        {step === 'choose' ? (
          <>
            <div className="px-6 pb-2 overflow-y-auto flex-1 space-y-2">
              {choices.map((p) => (
                <button
                  key={p.id}
                  ref={mode === 'change' && detected.supported && detected.plugin.id === p.id ? initialRef : undefined}
                  onClick={() => setPluginId(p.id)}
                  className={`w-full text-left p-3 rounded-xl border transition-all ${
                    pluginId === p.id
                      ? 'bg-emerald-500/15 border-emerald-500/40'
                      : 'bg-white/5 border-white/10 hover:bg-white/10'
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <span className="text-white text-sm font-medium">{pluginName(p, t)}</span>
                    {pluginId === p.id && <CheckCircle className="w-4 h-4 text-emerald-400" />}
                  </div>
                  <p className="text-gray-400 text-xs mt-1 leading-relaxed">
                    {pluginDescription(p, t)}
                  </p>
                </button>
              ))}
            </div>
            <div className="p-6 pt-4 space-y-3 border-t border-white/10">
              <div className="flex gap-3">
                <button
                  onClick={onClose}
                  className="flex-1 py-2.5 px-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-white text-sm font-medium transition-all"
                >
                  {t('modelManager.unknownModel.later')}
                </button>
                <button
                  onClick={assign}
                  disabled={!pluginId || busy}
                  className="flex-1 py-2.5 px-4 bg-emerald-500/20 hover:bg-emerald-500/30 disabled:opacity-40 disabled:cursor-not-allowed border border-emerald-500/40 rounded-xl text-emerald-300 text-sm font-medium transition-all"
                >
                  {busy ? <Loader2 className="w-4 h-4 animate-spin mx-auto" /> : t('modelManager.unknownModel.assign')}
                </button>
              </div>
              <div className="flex items-center justify-center gap-4">
                <button
                  onClick={() => setStep('request')}
                  className="text-xs text-gray-500 hover:text-gray-300 transition-colors"
                >
                  {t('modelManager.unknownModel.noneFits')}
                </button>
                {model.plugin_override && (
                  <button
                    onClick={clearAssignment}
                    disabled={busy}
                    className="text-xs text-gray-500 hover:text-gray-300 transition-colors"
                  >
                    {t('modelManager.unknownModel.clear')}
                  </button>
                )}
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="px-6 pb-2 overflow-y-auto flex-1 space-y-4">
              <div className="p-3 rounded-xl bg-white/5 border border-white/10">
                <p className="text-gray-300 text-sm leading-relaxed">{t('modelManager.unknownModel.devHint')}</p>
              </div>
              <div>
                <label className="block text-gray-400 text-xs mb-1.5">{t('modelManager.unknownModel.requestLabel')}</label>
                <textarea
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  rows={3}
                  placeholder={t('modelManager.unknownModel.requestPlaceholder')}
                  className="w-full px-3 py-2 bg-white/5 border border-white/10 rounded-xl text-white text-sm placeholder-gray-600 focus:outline-none focus:border-white/30 transition-colors resize-none"
                />
              </div>
            </div>
            <div className="px-6 pb-1">
              <p className="text-gray-500 text-[11px] leading-relaxed">
                {t('modelManager.unknownModel.sendNotice')}
              </p>
            </div>
            <div className="p-6 pt-3 flex gap-3 border-t border-white/10">
              <button
                onClick={() => setStep('choose')}
                className="flex-1 py-2.5 px-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-white text-sm font-medium transition-all"
              >
                {t('common.back')}
              </button>
              <button
                onClick={sendRequest}
                disabled={busy || !note.trim()}
                className="flex-1 py-2.5 px-4 bg-amber-500/20 hover:bg-amber-500/30 disabled:opacity-40 disabled:cursor-not-allowed border border-amber-500/40 rounded-xl text-amber-300 text-sm font-medium transition-all"
              >
                {busy ? <Loader2 className="w-4 h-4 animate-spin mx-auto" /> : t('modelManager.unknownModel.sendRequest')}
              </button>
            </div>
          </>
        )}
      </div>
    </div></ModalPortal>
  );
}

// ============ Delete Confirm Dialog ============

interface DeleteDialogProps {
  modelName: string;
  onConfirm: () => void;
  onCancel: () => void;
}

function DeleteConfirmDialog({ modelName, onConfirm, onCancel }: DeleteDialogProps) {
  const { t } = useLanguage();
  useEscapeKey(onCancel);
  return (
    <ModalPortal><div className="fixed inset-0 z-[9999] flex items-center justify-center" style={{ background: 'rgba(0,0,0,0.75)', backdropFilter: 'blur(8px)' }}>
      <div className="bg-slate-900 border border-white/10 rounded-2xl shadow-2xl w-full max-w-sm mx-4 overflow-hidden">
        <div className="h-1 bg-gradient-to-r from-red-500 to-red-500" />
        <div className="p-6 space-y-5">
          <div className="flex items-start gap-4">
            <div className="w-10 h-10 rounded-full bg-red-500/20 border border-red-500/40 flex items-center justify-center flex-shrink-0">
              <Trash2 className="w-5 h-5 text-red-400" />
            </div>
            <div>
              <h2 className="text-white font-semibold text-lg">{t('modelManager.deleteDialog.title')}</h2>
              <p className="text-gray-400 text-sm mt-1.5 leading-relaxed">
                <span className="text-white">{t('modelManager.deleteDialog.description').replace('{name}', modelName)}</span><br />
              </p>
            </div>
          </div>
          <div className="flex gap-3">
            <button onClick={onCancel} className="flex-1 py-2.5 px-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-white text-sm font-medium transition-all">
            {t('common.cancel')}
            </button>
            <button onClick={onConfirm} className="flex-1 py-2.5 px-4 bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 rounded-xl text-red-300 text-sm font-medium transition-all">
            {t('common.delete')}
            </button>
          </div>
        </div>
      </div>
    </div></ModalPortal>
  );
}

// ============ Main Component ============

export default function ModelManager({ userId, userEmail }: { userId?: string; userEmail?: string } = {}) {
  const { currentTheme } = useTheme();
  const { success, error, warning, info } = useNotification();
  const { setCurrentPageContent } = usePageContext();
  const { t } = useLanguage();

  // Models
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [loading, setLoading] = useState(true);

  // Delete dialog
  const [deleteTarget, setDeleteTarget] = useState<ModelInfo | null>(null);
  // Modell, das gerade importiert wurde und keinem Plugin zuzuordnen war.
  const [unknownModel, setUnknownModel] = useState<ModelInfo | null>(null);
  const [pluginDialogMode, setPluginDialogMode] = useState<'unknown' | 'change'>('unknown');

  // Import modal
  const [showImportModal, setShowImportModal] = useState(false);
  const [importMode, setImportMode] = useState<ImportMode>('local');
  useEscapeKey(() => setShowImportModal(false), showImportModal);

  // ── Local import ──
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [modelName, setModelName] = useState('');
  const [dirInfo, setDirInfo] = useState<{ size: number; files: number } | null>(null);
  const [isValidModel, setIsValidModel] = useState(false);
  const [importing, setImporting] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  // ── HuggingFace import ──
  const [hfQuery, setHfQuery] = useState('');
  const [hfResults, setHfResults] = useState<HuggingFaceModel[]>([]);
  const [hfSearching, setHfSearching] = useState(false);
  const [selectedHfModel, setSelectedHfModel] = useState<HuggingFaceModel | null>(null);
  const [hfModelName, setHfModelName] = useState('');
  const [downloading, setDownloading] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<{
    status: string;
    currentFile: string;
    currentFileIndex: number;
    totalFiles: number;
    downloadedBytes: number;
    totalBytes: number;
    progressPercent: number;
    speedMbs: number;
    elapsedSecs: number;
    etaSecs: number;
    message: string;
  } | null>(null);
  const downloadIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const searchTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // ── Load ──
  useEffect(() => { loadModels(); }, []);

  // ── AI-Coach Context (dynamisch) ──
  useEffect(() => {
    const lines: string[] = [
      '=== FrameTrain Modell-Manager ===',
      '',
      '--- AKTUELLE SEITE ---',
      'Zentrale Verwaltung für lokale und HuggingFace-Modelle.',
      'Modelle sind die Grundlage für das Training und die Tests.',
      '',
      '--- VERFÜGBARE MODELLE ---',
    ];

    if (loading) {
      lines.push('Status: Modelle werden geladen...');
    } else if (models.length === 0) {
      lines.push('Status: Keine Modelle vorhanden');
      lines.push('Nächster Schritt: Füge dein erstes Modell hinzu (Button "Modell hinzufügen")');
    } else {
      lines.push(`Status: ${models.length} Modell${models.length !== 1 ? 'e' : ''} verfügbar`);
      lines.push('');
      models.forEach(m => {
        const plugin = detectPluginForModel(m);
        const pluginInfo = plugin.supported ? `[✓ ${plugin.plugin.name}]` : '[⚠ Kein Plugin]';
        lines.push(
          `• **${m.name}** (${m.source === 'huggingface' ? '☁️ HF' : '💾 Lokal'}) · ${pluginInfo}`
        );
        lines.push(`  Type: ${m.model_type ?? '?'} | Size: ${formatBytes(m.size_bytes)} | Files: ${m.file_count}`);
        if (m.source === 'huggingface' && m.source_path) {
          lines.push(`  Source: huggingface.co/${m.source_path}`);
        }
      });
    }

    lines.push('');
    lines.push('--- AKTIVE AKTIONEN ---');

    if (importing) {
      lines.push('🔄 Importiere Modell von lokalem Ordner...');
      lines.push(`   • Ordner: ${selectedPath}`);
      lines.push(`   • Name: ${modelName}`);
      lines.push('   → Bitte warten Sie, bis der Import abgeschlossen ist');
    } else if (hfSearching) {
      lines.push('🔍 Suche HuggingFace-Modelle...');
      lines.push(`   • Suchbegriff: "${hfQuery}"`);
    } else if (downloading) {
      lines.push('📥 Download läuft...');
      if (downloadProgress) {
        lines.push(`   • Modell: ${selectedHfModel?.id}`);
        lines.push(`   • Fortschritt: ${downloadProgress.progressPercent}%`);
        lines.push(`   • Download: ${formatBytes(downloadProgress.downloadedBytes)} / ${formatBytes(downloadProgress.totalBytes)}`);
        lines.push(`   • Geschwindigkeit: ${downloadProgress.speedMbs.toFixed(1)} MB/s`);
        lines.push(`   • Verbleibend: ~${Math.ceil(downloadProgress.etaSecs)}s`);
        lines.push(`   • Datei: ${downloadProgress.currentFileIndex}/${downloadProgress.totalFiles}`);
      }
      lines.push('   → Bitte warten Sie, bis der Download abgeschlossen ist');
    } else {
      lines.push('(Keine laufenden Aktionen)');
    }

    lines.push('');
    lines.push('--- MODAL-STATUS ---');

    if (showImportModal) {
      lines.push(`✓ Import-Modal ist offen`);
      lines.push(`  • Aktueller Tab: ${importMode === 'local' ? 'Lokaler Ordner' : 'HuggingFace'}`);

      if (importMode === 'local') {
        lines.push('  • Local Mode:');
        if (selectedPath) {
          lines.push(`    - Ordner: ${selectedPath}`);
          lines.push(`    - Name: ${modelName || '(nicht gesetzt)'}`);
          lines.push(`    - Valid: ${isValidModel ? '✓ Ja' : '⚠ Nein'}`);
          if (dirInfo) {
            lines.push(`    - Files: ${dirInfo.files}, Size: ${formatBytes(dirInfo.size)}`);
          }
        } else {
          lines.push('    - Kein Ordner gewählt → Drag & Drop oder "Ordner durchsuchen"');
        }
      } else {
        lines.push('  • HuggingFace Mode:');
        if (hfResults.length > 0) {
          lines.push(`    - ${hfResults.length} Modelle gefunden`);
          if (selectedHfModel) {
            lines.push(`    - Ausgewählt: ${selectedHfModel.id}`);
            lines.push(`    - Lokaler Name: ${hfModelName || '(nicht gesetzt)'}`);
          } else {
            lines.push('    - Wähle ein Modell aus der Liste');
          }
        } else if (hfQuery.trim().length > 0) {
          lines.push(`    - Suche: "${hfQuery}" (mind. 2 Zeichen)`);
        } else {
          lines.push('    - Gib Suchbegriff ein (z.B. bert, mistral, xlm-roberta)');
        }
      }
    } else {
      lines.push('(Modal ist geschlossen)');
    }

    if (deleteTarget) {
      lines.push('');
      lines.push('⚠️ Lösch-Bestätigung ausstehend');
      lines.push(`   • Zu löschen: "${deleteTarget.name}"`);
      lines.push('   • Bestätigung: (Modal am Bildschirm)');
    }

    lines.push('');
    lines.push('--- VERFÜGBARE AKTIONEN ---');
    lines.push('1. **Modell hinzufügen** (oben rechts)');
    lines.push('   → Lokal: Ordner mit Model-Dateien hinzufügen');
    lines.push('   → HuggingFace: Von HF herunterladen (z.B. bert, mistral)');
    lines.push('2. **Modell ansehen** → Plugin-Support, Größe, Typ');
    lines.push('3. **Modell löschen** → Mit Bestätigung (hover auf Karte)');
    lines.push('4. **Aktualisieren** (oben links) → Modell-Liste neu laden');
    lines.push('5. **Mit anderen Seiten arbeiten:**');
    lines.push('   → Training: Wähle Modell zum Trainieren');
    lines.push('   → Tests: Wähle Modell zum Testen');
    lines.push('   → Laboratory: Teste Samples mit Modell');

    lines.push('');
    lines.push('--- TIPPS FÜR DEN AI-COACH ---');
    lines.push('• KI kann dir helfen, das richtige Modell zu wählen');
    lines.push('• KI kann Plugins erkennen und kompatible Konfigurationen vorschlagen');
    lines.push('• Bei Download-Fehlern: KI kann dir weitere Schritte empfehlen');
    lines.push('• Bei Speicherplatz-Problemen: Frag den Coach um Hilfe');

    setCurrentPageContent(lines.join('\n'), 'models');
  }, [
    models,
    loading,
    showImportModal,
    importMode,
    selectedPath,
    modelName,
    dirInfo,
    isValidModel,
    hfQuery,
    hfResults,
    hfSearching,
    selectedHfModel,
    hfModelName,
    importing,
    downloading,
    downloadProgress,
    deleteTarget,
    setCurrentPageContent,
  ]);

  // ── Debounced HuggingFace search ──
  useEffect(() => {
    if (searchTimeoutRef.current) clearTimeout(searchTimeoutRef.current);
    if (hfQuery.trim().length < 2) { setHfResults([]); setHfSearching(false); return; }

    setHfSearching(true);
    searchTimeoutRef.current = setTimeout(async () => {
      try {
        const results = await invoke<HuggingFaceModel[]>('search_huggingface_models', {
          query: hfQuery.trim(), limit: 15,
        });
        setHfResults(results);
      } catch { /* still ok */ } finally { setHfSearching(false); }
    }, 300);

    return () => { if (searchTimeoutRef.current) clearTimeout(searchTimeoutRef.current); };
  }, [hfQuery]);

  // ── AI-Coach: [[hf:query]] / [[open:add-model]] ──────────────────────────
  const coachCmdRef = useRef<(cmd: CoachCommand) => void>(() => {});
  coachCmdRef.current = (cmd: CoachCommand) => {
    if (cmd.kind === 'hfSearch') {
      setShowImportModal(true);
      setImportMode('huggingface');
      setHfQuery(cmd.query);   // triggert die debounced Suche automatisch
    } else if (cmd.kind === 'openDialog' && cmd.target === 'add-model') {
      setShowImportModal(true);
    }
  };
  useEffect(() => {
    const handle = (cmd: CoachCommand) => coachCmdRef.current(cmd);
    const pendingCmd = consumePendingCoachCommand(c => c.kind === 'hfSearch' || (c.kind === 'openDialog' && c.target === 'add-model'));
    if (pendingCmd) handle(pendingCmd);
    return onCoachCommand(handle);
  }, []);

  // ── Download Progress Listener ──
  useEffect(() => {
    let unlisten: (() => void) | null = null;

    const setupListener = async () => {
      try {
        const { listen } = await import('@tauri-apps/api/event');
        unlisten = await listen<{
          status: string;
          current_file: string;
          current_file_index: number;
          total_files: number;
          downloaded_bytes: number;
          total_bytes: number;
          progress_percent: number;
          speed_mbs: number;
          elapsed_secs: number;
          eta_secs: number;
          message: string;
        }>('model-download-progress', (event) => {
          const progress = event.payload;
          setDownloadProgress({
            status: progress.status,
            currentFile: progress.current_file,
            currentFileIndex: progress.current_file_index,
            totalFiles: progress.total_files,
            downloadedBytes: progress.downloaded_bytes,
            totalBytes: progress.total_bytes,
            progressPercent: progress.progress_percent,
            speedMbs: progress.speed_mbs,
            elapsedSecs: progress.elapsed_secs,
            etaSecs: progress.eta_secs,
            message: progress.message,
          });

          if (progress.status === 'complete') {
            setDownloading(false);
          } else if (progress.status === 'error') {
            setDownloading(false);
          }
        });
      } catch {
        // Fallback: keine Events verfügbar
      }
    };

    setupListener();

    return () => {
      if (unlisten) {
        unlisten();
      }
    };
  }, []);

  // ── Rechtsklick-Menue und ⌘N ──
  const modalOffen = showImportModal || !!deleteTarget || !!unknownModel;
  useContextMenuActions(({ target }) => {
    if (modalOffen) return [];
    const aktionen: ContextMenuAction[] = [];
    const id = target?.closest('[data-model-id]')?.getAttribute('data-model-id');
    const m = id ? models.find(x => x.id === id) : undefined;
    if (m) {
      const geheZu = (view: AppView) => () => navigateToModel(view, { modelId: m.id });
      aktionen.push(
        { id: 'mm-train', group: m.name, label: t('modelManager.menu.train'), icon: Play, onSelect: geheZu('training') },
        { id: 'mm-datasets', group: m.name, label: t('modelManager.menu.datasets'), icon: Database, onSelect: geheZu('dataset') },
        { id: 'mm-test', group: m.name, label: t('modelManager.menu.test'), icon: FlaskConical, onSelect: geheZu('tests') },
        { id: 'mm-host', group: m.name, label: t('modelManager.menu.host'), icon: Server, onSelect: geheZu('hosting') },
        { id: 'mm-plugin', group: m.name, label: t('modelManager.menu.changePlugin'), icon: Puzzle,
          onSelect: () => { setPluginDialogMode('change'); setUnknownModel(m); } },
        { id: 'mm-finder', group: m.name, label: t('modelManager.menu.revealInFinder'), icon: FolderOpen,
          disabled: !m.local_path,
          onSelect: () => { if (m.local_path) void invoke('open_path_in_finder', { path: m.local_path }).catch(() => {}); } },
        { id: 'mm-delete', group: m.name, label: t('common.delete'), icon: Trash2, danger: true,
          onSelect: () => setDeleteTarget(m) },
      );
    }
    aktionen.push(
      { id: 'mm-import', group: t('sidebar.nav.models'), label: t('common.import'), icon: Upload, shortcut: '⌘N',
        onSelect: () => setShowImportModal(true) },
      { id: 'mm-refresh', group: t('sidebar.nav.models'), label: t('common.refresh'), icon: RefreshCw,
        onSelect: () => { void loadModels(); } },
    );
    return aktionen;
  });
  usePageShortcuts({ n: () => setShowImportModal(true) }, !modalOffen);

  // ──────────────────────────────────────────
  // Load
  // ──────────────────────────────────────────
  const loadModels = async () => {
    try {
      setLoading(true);
      const list = await invoke<ModelInfo[]>('list_models');
      setModels(list);
    } catch (err: unknown) {
      error(t('modelManager.notifications.loadError'), err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  // ──────────────────────────────────────────
  // Local Import
  // ──────────────────────────────────────────
  const validateAndSetPath = async (path: string) => {
    setSelectedPath(path);
    setModelName(path.split(/[/\\]/).pop() ?? t('modelManager.defaultModelName'));
    try {
      const isValid = await invoke<boolean>('validate_model_directory', { path });
      setIsValidModel(isValid);
      if (!isValid) warning(t('modelManager.notifications.validationWarning'), t('modelManager.notifications.validationWarningDetail'));
      const [size, files] = await invoke<[number, number]>('get_directory_size', { path });
      setDirInfo({ size, files });
    } catch (err: unknown) {
      error(t('modelManager.notifications.validationError'), err instanceof Error ? err.message : String(err));
      setIsValidModel(false);
      setDirInfo(null);
    }
  };

  const handleBrowseFolder = async () => {
    try {
      const selected = await open({ directory: true, multiple: false, title: t('modelManager.importModal.local.browseFolderTitle') });
      if (selected && typeof selected === 'string') await validateAndSetPath(selected);
    } catch (err: unknown) {
      error(t('common.error'), String(err));
    }
  };

  /**
   * Fragt direkt nach dem Import nach dem Plugin, wenn die Erkennung nichts
   * gefunden hat. Frueher lief man damit erst im Training, im Tests-Bereich
   * oder im Labor auf — dort, wo es nicht mehr weitergeht.
   */
  const askForPluginIfUnknown = (newModel: ModelInfo) => {
    if (!detectPluginForModel(newModel).supported) { setPluginDialogMode('unknown'); setUnknownModel(newModel); }
  };

  const handleLocalImport = async () => {
    if (!selectedPath || !modelName.trim()) { warning(t('modelManager.notifications.missingFields'), t('modelManager.notifications.missingFieldsLocal')); return; }
    setImporting(true);
    try {
      const newModel = await invoke<ModelInfo>('import_local_model', {
        sourcePath: selectedPath, modelName: modelName.trim(),
      });
      success(t('modelManager.notifications.importSuccess'), t('modelManager.notifications.importSuccessDetail').replace('{name}', newModel.name));
      resetLocalImport();
      setShowImportModal(false);
      await loadModels();
      askForPluginIfUnknown(newModel);
    } catch (err: unknown) {
      error(t('modelManager.notifications.importError'), err instanceof Error ? err.message : String(err));
    } finally {
      setImporting(false);
    }
  };

  const resetLocalImport = () => {
    setSelectedPath(null); setModelName(''); setDirInfo(null); setIsValidModel(false);
  };

  // ── Drag & Drop ──
  const handleDragOver = useCallback((e: React.DragEvent) => { e.preventDefault(); setIsDragging(true); }, []);
  const handleDragLeave = useCallback((e: React.DragEvent) => { e.preventDefault(); setIsDragging(false); }, []);
  const handleDrop = useCallback(async (e: React.DragEvent) => {
    e.preventDefault(); setIsDragging(false);
    const file = e.dataTransfer.items?.[0]?.getAsFile?.();
    const path = file && (file as unknown as { path?: string }).path;
    if (path) await validateAndSetPath(path);
    else info(t('modelManager.notifications.dragDropInfo'), t('modelManager.notifications.dragDropInfoDetail'));
  }, []);

  // ──────────────────────────────────────────
  // HuggingFace Import
  // ──────────────────────────────────────────
  const handleHfSelect = (m: HuggingFaceModel) => {
    setSelectedHfModel(m);
    setHfModelName(m.id.split('/').pop() ?? m.id);
  };

  const handleHfDownload = async () => {
    if (!selectedHfModel || !hfModelName.trim()) { warning(t('modelManager.notifications.missingFields'), t('modelManager.notifications.missingFieldsHF')); return; }
    setDownloading(true);
    setDownloadProgress(null);

    // Speichere die model_id für potentiellen Cleanup bei Abbruch
    const modelIdForCleanup = `hf_${Date.now().toString().slice(-12)}`;

    try {
      const newModel = await invoke<ModelInfo>('download_huggingface_model', {
        repoId: selectedHfModel.id, modelName: hfModelName.trim(),
      });
      success(t('modelManager.notifications.downloadSuccess'), t('modelManager.notifications.downloadSuccessDetail').replace('{name}', newModel.name));
      setSelectedHfModel(null); setHfModelName(''); setHfQuery(''); setHfResults([]);
      setShowImportModal(false);
      setDownloadProgress(null);
      await loadModels();
      askForPluginIfUnknown(newModel);
    } catch (err: unknown) {
      error(t('modelManager.notifications.downloadError'), String(err));
    } finally {
      setDownloading(false);
    }
  };

  const handleCancelDownload = async () => {
    setDownloading(false);
    setDownloadProgress(null);
    
    // Versuche die unvollständigen Dateien zu löschen
    // Der model_id ist leider nicht einfach verfügbar, aber der Cleanup passiert auch automatisch bei Errors
    info(t('modelManager.notifications.cancelInfo'), t('modelManager.notifications.cancelInfoDetail'));
  };

  // ──────────────────────────────────────────
  // Delete
  // ──────────────────────────────────────────
  const handleDeleteConfirm = async () => {
    if (!deleteTarget) return;
    try {
      await invoke('delete_model', { modelId: deleteTarget.id });
      success(t('modelManager.notifications.deleteSuccess'), t('modelManager.notifications.deleteSuccessDetail').replace('{name}', deleteTarget.name));
      await loadModels();
    } catch (err: unknown) {
      error(t('modelManager.notifications.deleteFailed'), err instanceof Error ? err.message : String(err));
    } finally {
      setDeleteTarget(null);
    }
  };

  // ──────────────────────────────────────────
  // Modal close helper
  // ──────────────────────────────────────────
  const closeModal = () => {
    setShowImportModal(false);
    resetLocalImport();
    setSelectedHfModel(null); setHfModelName(''); setHfQuery(''); setHfResults([]);
    setDownloadProgress(null);
  };

  // ──────────────────────────────────────────
  // Render
  // ──────────────────────────────────────────
  return (
    <div className="space-y-6">

      {/* ── Header ── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="ft-h1">{t('modelManager.title')}</h1>
          <p className="text-gray-400 mt-1">{t('modelManager.subtitle')}</p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={loadModels}
            className="p-2 rounded-xl bg-white/5 hover:bg-white/10 text-gray-400 hover:text-white border border-white/10 transition-all"
            title={t('common.refresh')}
          >
            <RefreshCw className="w-4 h-4" />
          </button>
          <button
            onClick={() => setShowImportModal(true)}
            className={`flex items-center gap-2 px-4 py-2 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-xl text-white text-sm font-medium hover:opacity-90 transition-all`}
          >
            <Upload className="w-4 h-4" />
            {t('common.import')}
          </button>
        </div>
      </div>

      {/* ── Model Grid ── */}
      {loading ? (
        <div className="flex items-center justify-center py-24">
          <Loader2 className="w-8 h-8 text-gray-500 animate-spin" />
        </div>
      ) : models.length === 0 ? (
        <div className="rounded-2xl border border-white/10 bg-white/5 p-16 text-center space-y-4">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-white/5 border border-white/10">
            <FileBox className="w-8 h-8 text-gray-500" />
          </div>
          <div>
            <h3 className="text-white font-semibold text-lg">{t('modelManager.noModels')}</h3>
            <p className="text-gray-400 text-sm mt-1">{t('modelManager.noModelsHint')}</p>
          </div>
          <button
            onClick={() => setShowImportModal(true)}
            className={`inline-flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-xl text-white text-sm font-medium hover:opacity-90 transition-all`}
          >
            <Upload className="w-4 h-4" />
            {t('common.import')}
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {models.map((model) => (
            <ModelCard
              key={model.id}
              model={model}
              onDelete={() => setDeleteTarget(model)}
              onChangePlugin={() => { setPluginDialogMode('change'); setUnknownModel(model); }}
              gradientClass={currentTheme.colors.gradient}
            />
          ))}
        </div>
      )}

      {/* ── Delete Dialog ── */}
      {deleteTarget && (
        <DeleteConfirmDialog
          modelName={deleteTarget.name}
          onConfirm={handleDeleteConfirm}
          onCancel={() => setDeleteTarget(null)}
        />
      )}

      {/* ── Unbekanntes Modell: Plugin zuordnen ── */}
      {unknownModel && (
        <UnknownModelDialog
          model={unknownModel}
          mode={pluginDialogMode}
          userId={userId}
          userEmail={userEmail}
          onClose={() => setUnknownModel(null)}
          onAssigned={() => { setUnknownModel(null); void loadModels(); }}
        />
      )}

      {/* ── Import Modal ── */}
      {showImportModal && (
        <ModalPortal><div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          {/* Hugging Face: feste Hoehe — die Trefferliste nimmt den Rest, Details
              und Download-Knopf bleiben sichtbar, das Fenster waechst nicht mehr. */}
          <div className={`bg-slate-900 rounded-2xl border border-white/10 w-full max-w-2xl overflow-hidden flex flex-col ${importMode === 'huggingface' ? 'h-[min(56rem,94vh)]' : 'max-h-[90vh]'}`}>

            {/* Modal Header */}
            <div className="flex items-center justify-between px-6 py-5 border-b border-white/10 flex-shrink-0">
              <h2 className="text-xl font-bold text-white">{t('common.import')}</h2>
              <button onClick={closeModal} className="p-2 rounded-xl hover:bg-white/5 text-gray-400 hover:text-white transition-all">
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Tabs */}
            <div className="flex border-b border-white/10 flex-shrink-0">
              {(['local', 'huggingface', 'new'] as ImportMode[]).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setImportMode(mode)}
                  className={`flex-1 flex items-center justify-center gap-2 px-4 py-3.5 text-sm font-medium transition-all border-b-2 ${
                    importMode === mode
                      ? 'text-white border-current'
                      : 'text-gray-400 hover:text-white border-transparent'
                  }`}
                  style={importMode === mode ? { borderColor: currentTheme.colors.primary, color: currentTheme.colors.primary } : {}}
                >
                  {mode === 'local' ? <HardDrive className="w-4 h-4" /> : mode === 'new' ? <Plus className="w-4 h-4" /> : <Cloud className="w-4 h-4" />}
                  {mode === 'local' ? t('modelManager.local') : mode === 'new' ? t('modelManager.blankModel.tab') : t('modelManager.huggingface')}
                </button>
              ))}
            </div>

            {/* Modal Body */}
            <div className={`p-6 overflow-y-auto flex-1 min-h-0 ${importMode === 'huggingface' ? 'flex flex-col' : ''}`}>
              {importMode === 'new' ? (
                <BlankModelPanel
                  gradientClass={currentTheme.colors.gradient}
                  onCreated={() => { closeModal(); void loadModels(); }}
                  onError={(msg) => error(t('modelManager.blankModel.create'), msg)}
                />
              ) : importMode === 'local' ? (
                <LocalImportPanel
                  isDragging={isDragging}
                  selectedPath={selectedPath}
                  dirInfo={dirInfo}
                  isValidModel={isValidModel}
                  modelName={modelName}
                  importing={importing}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  onDrop={handleDrop}
                  onBrowse={handleBrowseFolder}
                  onReset={resetLocalImport}
                  onNameChange={setModelName}
                  onImport={handleLocalImport}
                  gradientClass={currentTheme.colors.gradient}
                />
              ) : (
                <HuggingFaceImportPanel
                  query={hfQuery}
                  results={hfResults}
                  searching={hfSearching}
                  selected={selectedHfModel}
                  localName={hfModelName}
                  downloading={downloading}
                  downloadProgress={downloadProgress}
                  onQueryChange={setHfQuery}
                  onSelect={handleHfSelect}
                  onNameChange={setHfModelName}
                  onDownload={handleHfDownload}
                  onCancel={handleCancelDownload}
                  gradientClass={currentTheme.colors.gradient}
                />
              )}
            </div>
          </div>
        </div></ModalPortal>
      )}
    </div>
  );
}

// ──────────────────────────────────────────
// ModelCard
// ──────────────────────────────────────────

interface ModelCardProps {
  model: ModelInfo;
  onDelete: () => void;
  onChangePlugin: () => void;
  gradientClass: string;
}

function ModelCard({ model, onDelete, onChangePlugin, gradientClass }: ModelCardProps) {
  const { t, language } = useLanguage();

  return (
    <div data-model-id={model.id} className="rounded-2xl border border-white/10 bg-white/5 p-5 transition-all group flex flex-col gap-4">
      {/* Top row */}
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3 min-w-0">
          <div className={`p-2 rounded-xl ${model.source === 'huggingface' || model.id?.startsWith('canvas_') ? `bg-gradient-to-r ${gradientClass}` : `bg-gradient-to-r ${gradientClass}`} flex-shrink-0`}>
            {model.id?.startsWith('canvas_')
              ? <span style={{ fontSize: 14, color: 'white' }}>◈</span>
              : model.source === 'huggingface'
                ? <Cloud className="w-4 h-4 text-white" />
                : <HardDrive className="w-4 h-4 text-white" />
            }
          </div>
          <div className="min-w-0">
            <h3 className="font-semibold text-white truncate" title={model.name}>{model.name}</h3>
            <span className="text-xs text-gray-500">
              {model.id?.startsWith('canvas_')
                ? t('modelManager.card.sourceSynapse')
                : model.source === 'huggingface'
                  ? t('modelManager.card.sourceHuggingFace')
                  : t('modelManager.card.sourceLocal')}
            </span>
          </div>
        </div>
        <button
          onClick={onDelete}
          className="p-1.5 rounded-lg text-gray-500 hover:text-red-400 hover:bg-red-500/10 opacity-60 group-hover:opacity-100 focus-visible:opacity-100 transition-all flex-shrink-0"
          title={t('modelManager.card.deleteTooltip')}
        >
          <Trash2 className="w-4 h-4" />
        </button>
      </div>

      {/* Plugin Badge */}
      <div className="flex items-center gap-2">
        <PluginBadge model={model} />
        <button
          onClick={onChangePlugin}
          className="text-[11px] text-gray-400 hover:text-white underline decoration-dotted underline-offset-2 transition-colors"
          title={t('modelManager.unknownModel.changeTitle')}
        >
          {t('modelManager.changePlugin')}
        </button>
      </div>

      {/* Meta */}
      <div className="space-y-1.5 text-sm">
        <div className="flex items-center justify-between text-gray-400">
          <span className="flex items-center gap-1.5">
            <FileBox className="w-3.5 h-3.5" />
            {t('modelManager.card.filesLabel', { count: String(model.file_count) })}
          </span>
          <span>{formatBytes(model.size_bytes)}</span>
        </div>

        {model.model_type && (
          <div className="flex items-center gap-1.5 text-gray-400">
            <Cpu className="w-3.5 h-3.5" />
            <span className="capitalize text-xs">{model.model_type}</span>
          </div>
        )}

        <div className="flex items-center gap-1.5 text-gray-500 text-xs">
          <Calendar className="w-3 h-3" />
          {formatDate(model.created_at, language)}
        </div>

        {model.source_path && (
          <div className="text-xs text-gray-600 truncate pt-0.5">
            {model.source === 'huggingface' ? (
              <a
                href={`https://huggingface.co/${model.source_path}`}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 hover:text-gray-400 transition-colors"
              >
                <ExternalLink className="w-3 h-3 flex-shrink-0" />
                <span className="truncate">{model.source_path}</span>
              </a>
            ) : (
              <span className="truncate" title={model.source_path}>{model.source_path}</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ──────────────────────────────────────────
// LocalImportPanel
// ──────────────────────────────────────────

interface LocalImportPanelProps {
  isDragging: boolean;
  selectedPath: string | null;
  dirInfo: { size: number; files: number } | null;
  isValidModel: boolean;
  modelName: string;
  importing: boolean;
  onDragOver: (e: React.DragEvent) => void;
  onDragLeave: (e: React.DragEvent) => void;
  onDrop: (e: React.DragEvent) => void;
  onBrowse: () => void;
  onReset: () => void;
  onNameChange: (v: string) => void;
  onImport: () => void;
  gradientClass: string;
}

function LocalImportPanel({
  isDragging, selectedPath, dirInfo, isValidModel, modelName, importing,
  onDragOver, onDragLeave, onDrop, onBrowse, onReset, onNameChange, onImport,
  gradientClass,
}: LocalImportPanelProps) {
  const { t } = useLanguage();
  return (
    <div className="space-y-5">
      {/* Drop Zone */}
      <div
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        className={`border-2 border-dashed rounded-2xl p-10 text-center transition-all ${
          isDragging ? 'border-purple-500 bg-purple-500/10' :
          selectedPath ? 'border-emerald-500/50 bg-emerald-500/5' :
          'border-white/15 hover:border-white/30'
        }`}
      >
        {selectedPath ? (
          <div className="space-y-3">
            <CheckCircle className="w-12 h-12 text-emerald-400 mx-auto" />
            <div>
              <p className="text-white font-medium">{t('modelManager.importModal.local.folderSelectedTitle')}</p>
              <p className="text-gray-400 text-sm mt-0.5 break-all">{selectedPath}</p>
            </div>
            {dirInfo && (
              <p className="text-gray-500 text-sm">
                {t('modelManager.importModal.local.folderFilesSummary')
                  .replace('{files}', String(dirInfo.files))
                  .replace('{size}', formatBytes(dirInfo.size))}
              </p>
            )}
            {!isValidModel && (
              <div className="inline-flex items-center gap-2 text-amber-400 text-sm">
                <AlertCircle className="w-4 h-4" />
                {t('modelManager.importModal.local.noModelFilesWarning')}
              </div>
            )}
            <button onClick={onReset} className="text-sm text-gray-400 hover:text-white underline transition-colors">
              {t('modelManager.importModal.local.changeFolderLink')}
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-white/5 border border-white/10">
              <Upload className="w-7 h-7 text-gray-400" />
            </div>
            <div>
              <p className="text-white font-medium">{isDragging ? t('modelManager.importModal.local.dropzoneDragging') : t('modelManager.importModal.local.dropzoneIdle')}</p>
              <p className="text-gray-500 text-sm mt-1">{t('modelManager.importModal.local.dropzoneSubtitle')}</p>
            </div>
            <button
              onClick={onBrowse}
              className="inline-flex items-center gap-2 px-4 py-2 bg-white/10 hover:bg-white/15 rounded-xl text-white text-sm transition-all"
            >
              <FolderOpen className="w-4 h-4" />
              {t('modelManager.importModal.local.browseButton')}
            </button>
          </div>
        )}
      </div>

      {/* Name Input */}
      {selectedPath && (
        <div className="space-y-1.5">
          <label className="block text-sm font-medium text-gray-300">{t('modelManager.importModal.local.nameLabel')}</label>
          <input
            type="text"
            value={modelName}
            onChange={(e) => onNameChange(e.target.value)}
            placeholder={t('modelManager.importModal.local.namePlaceholder')}
            className="w-full px-4 py-3 bg-white/5 border border-white/10 rounded-xl text-white text-sm placeholder:text-gray-600 focus:outline-none focus:border-white/30 transition-all"
          />
        </div>
      )}

      {/* Import Button */}
      {selectedPath && (
        <button
          onClick={onImport}
          disabled={importing || !modelName.trim()}
          className={`w-full flex items-center justify-center gap-2 py-3 rounded-xl bg-gradient-to-r ${gradientClass} text-white text-sm font-medium hover:opacity-90 transition-all disabled:opacity-50 disabled:cursor-not-allowed`}
        >
          {importing ? t('modelManager.importModal.local.importingButton') : t('modelManager.importModal.local.importButton')}
        </button>
      )}
    </div>
  );
}

// ──────────────────────────────────────────
// HuggingFaceImportPanel
// ──────────────────────────────────────────

interface HuggingFaceImportPanelProps {
  query: string;
  results: HuggingFaceModel[];
  searching: boolean;
  selected: HuggingFaceModel | null;
  localName: string;
  downloading: boolean;
  downloadProgress: {
    status: string;
    currentFile: string;
    currentFileIndex: number;
    totalFiles: number;
    downloadedBytes: number;
    totalBytes: number;
    progressPercent: number;
    speedMbs: number;
    elapsedSecs: number;
    etaSecs: number;
    message: string;
  } | null;
  onQueryChange: (v: string) => void;
  onSelect: (m: HuggingFaceModel) => void;
  onNameChange: (v: string) => void;
  onDownload: () => void;
  onCancel: () => void;
  gradientClass: string;
}

function HuggingFaceImportPanel({
  query, results, searching, selected, localName, downloading, downloadProgress,
  onQueryChange, onSelect, onNameChange, onDownload, onCancel, gradientClass,
}: HuggingFaceImportPanelProps) {
  const { t } = useLanguage();
  // Formatiere Zeit von Sekunden zu "mm:ss" oder "h:mm:ss"
  const formatTime = (seconds: number): string => {
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    const s = seconds % 60;
    if (h > 0) return `${h}h ${m}m ${s}s`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  };

  return (
    <div className="flex flex-col gap-5 flex-1 min-h-0">
      {/* Search */}
      <div className="space-y-1.5 flex-none">
        <label className="block text-sm font-medium text-gray-300">{t('common.search')}</label>
        <div className="relative">
          <Search className="absolute left-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder={t('modelManager.importModal.hf.searchPlaceholder')}
            disabled={downloading}
            className="w-full pl-10 pr-10 py-3 bg-white/5 border border-white/10 rounded-xl text-white text-sm placeholder:text-gray-600 focus:outline-none focus:border-white/30 transition-all disabled:opacity-50"
          />
          {searching && <Loader2 className="absolute right-3.5 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-400 animate-spin" />}
        </div>
        {query.trim().length < 2 && (
          <p className="text-gray-600 text-xs">{t('modelManager.importModal.hf.searchHint')}</p>
        )}
      </div>

      {/* Results */}
      {results.length > 0 && !downloading && (
        <div className="flex flex-col gap-2 flex-1 min-h-[10rem]">
          <p className="text-gray-500 text-xs flex-none">{t('modelManager.importModal.hf.resultsCount', { count: results.length.toString() })}</p>
          {/* Die Liste fuellt den Platz, den die Details uebrig lassen. */}
          <div className="space-y-1.5 overflow-y-auto pr-1 flex-1 min-h-0">
            {results.map((m) => (
              <button
                key={m.id}
                onClick={() => onSelect(m)}
                className={`w-full flex items-center justify-between p-3 rounded-xl border text-left transition-all ${
                  selected?.id === m.id
                    ? 'bg-emerald-500/10 border-emerald-500/40'
                    : 'bg-white/5 border-white/10 hover:bg-white/10'
                }`}
              >
                <div className="min-w-0">
                  <p className="text-white text-sm font-medium truncate">{m.id}</p>
                  <div className="flex items-center gap-2 mt-0.5 text-xs text-gray-500">
                    {m.pipeline_tag && (
                      <span className="px-1.5 py-0.5 bg-white/10 rounded-md">{m.pipeline_tag}</span>
                    )}
                    <span>↓ {formatDownloads(m.downloads)}</span>
                    {m.likes ? (
                      <span className="inline-flex items-center gap-1">
                        <Heart className="w-3.5 h-3.5" />
                        {formatDownloads(m.likes)}
                      </span>
                    ) : null}
                  </div>
                </div>
                {selected?.id === m.id && <CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0 ml-2" />}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Selected model details & Download */}
      {selected && (
        <div className="space-y-4 p-4 rounded-2xl border border-white/10 bg-white/5 flex-none">
          <div className="flex items-center gap-3">
            <Cloud className="w-5 h-5 text-gray-400" />
            <div>
              <p className="text-white font-medium text-sm">{selected.id}</p>
              <a
                href={`https://huggingface.co/${selected.id}`}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-gray-500 hover:text-gray-300 flex items-center gap-1 transition-colors"
              >
                {t('modelManager.importModal.hf.viewOnHF')} <ExternalLink className="w-3 h-3" />
              </a>
            </div>
          </div>

          {/* Plugin Preview */}
          <div className="flex items-center gap-2">
            <span className="text-gray-500 text-xs">{t('modelManager.card.pluginLabel')}</span>
            <PluginBadge modelNameOrPath={selected.id} />
          </div>

          {/* Vor dem Download warnen statt erst beim Trainingsstart */}
          {(() => {
            const support = checkHfModelSupport(selected.id, selected.pipeline_tag);
            if (support.supported) return null;
            return (
              <div className="flex items-start gap-2.5 p-3 rounded-xl bg-amber-500/10 border border-amber-500/30">
                <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="text-amber-300 text-xs font-medium">
                    {t('modelManager.importModal.hf.unsupportedTitle')}
                  </p>
                  <p className="text-amber-200/80 text-xs leading-relaxed">{support.reason}</p>
                  <p className="text-amber-200/60 text-xs">
                    {t('modelManager.importModal.hf.unsupportedHint')}
                  </p>
                </div>
              </div>
            );
          })()}

          {/* Download Progress Display */}
          {downloading && downloadProgress ? (
            <div className="space-y-3 p-3 rounded-xl bg-black/30 border border-white/5">
              {/* Status & Percentage */}
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Loader2 className="w-4 h-4 text-white animate-spin" />
                  <span className="text-white text-sm font-medium">{downloadProgress.progressPercent}%</span>
                </div>
                <span className="text-xs text-gray-400">{formatBytes(downloadProgress.downloadedBytes)} / {formatBytes(downloadProgress.totalBytes)}</span>
              </div>

              {/* Progress Bar */}
              <div className="w-full h-2 bg-white/10 rounded-full overflow-hidden">
                <div
                  className={`h-full bg-gradient-to-r ${gradientClass} transition-all duration-300`}
                  style={{ width: `${downloadProgress.progressPercent}%` }}
                />
              </div>

              {/* File Info */}
              <div className="flex items-center justify-between">
                <div className="min-w-0 flex-1">
                  <p className="text-white text-xs truncate" title={downloadProgress.currentFile}>
                    {downloadProgress.currentFile || t('modelManager.importModal.hf.preparingFile')}
                  </p>
                  <p className="text-gray-500 text-xs">
                    {t('modelManager.importModal.hf.fileProgress').replace('{current}', downloadProgress.currentFileIndex.toString()).replace('{total}', downloadProgress.totalFiles.toString())}
                  </p>
                </div>
              </div>

              {/* Speed & ETA */}
              <div className="grid grid-cols-3 gap-2">
                <div className="text-center">
                  <p className="text-gray-500 text-xs">{t('modelManager.importModal.hf.speedLabel')}</p>
                  <p className="text-white text-sm font-medium">{downloadProgress.speedMbs.toFixed(1)} MB/s</p>
                </div>
                <div className="text-center">
                  <p className="text-gray-500 text-xs">{t('modelManager.importModal.hf.elapsedLabel')}</p>
                  <p className="text-white text-sm font-medium">{formatTime(downloadProgress.elapsedSecs)}</p>
                </div>
                <div className="text-center">
                  <p className="text-gray-500 text-xs">{t('modelManager.importModal.hf.remainingLabel')}</p>
                  <p className="text-white text-sm font-medium">{formatTime(downloadProgress.etaSecs)}</p>
                </div>
              </div>

              {/* Cancel Button */}
              <button
                onClick={onCancel}
                className="w-full flex items-center justify-center gap-2 py-2.5 rounded-lg bg-white/5 hover:bg-red-500/10 border border-white/10 hover:border-red-500/30 text-gray-400 hover:text-red-400 text-sm transition-all"
              >
                <X className="w-4 h-4" /> {t('common.cancel')}
              </button>
            </div>
          ) : (
            <>
              {/* Local name input */}
              <div className="space-y-1.5">
                <label className="block text-sm font-medium text-gray-300">{t('modelManager.importModal.hf.localNameLabel')}</label>
                <input
                  type="text"
                  value={localName}
                  onChange={(e) => onNameChange(e.target.value)}
                  placeholder={t('modelManager.importModal.hf.localNamePlaceholder')}
                  className="w-full px-4 py-2.5 bg-white/5 border border-white/10 rounded-xl text-white text-sm placeholder:text-gray-600 focus:outline-none focus:border-white/30 transition-all"
                />
              </div>

              {/* Download button */}
              <button
                onClick={onDownload}
                disabled={!localName.trim()}
                className={`w-full flex items-center justify-center gap-2 py-3 rounded-xl text-white text-sm font-medium transition-all disabled:opacity-50 disabled:cursor-not-allowed ${
                  !localName.trim() ? 'bg-white/5' : `bg-gradient-to-r ${gradientClass} hover:opacity-90`
                }`}
              >
                <Download className="w-4 h-4" /> {t('modelManager.hfDownload')}
              </button>

              <p className="text-xs text-gray-600 text-center">
                {t('modelManager.importModal.hf.downloadNote')}
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}
