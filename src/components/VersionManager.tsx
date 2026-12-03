import { useState, useEffect, useRef } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import { 
  GitBranch,
  Trash2,
  Edit2,
  Calendar,
  HardDrive,
  Cpu,
  FileBox,
  Loader2,
  X,
  Check,
  RefreshCw,
  FolderOpen,
  Clock,
  Star,
  TrendingUp,
  Download,
  Upload,
  FolderDown,
  ChevronDown,
  File,
  FileText,
  FileCode,
  Image,
  Archive,
  AlertCircle,
  BarChart3,
  FlaskConical,
  Server,
} from 'lucide-react';
import { useContextMenuActions, type ContextMenuAction } from '../ui/contextMenuRegistry';
import { navigateToModel, type AppView } from '../ui/navigationEvents';
import { useTheme } from '../contexts/ThemeContext';
import { useNotification } from '../contexts/NotificationContext';
import { usePageContext } from '../contexts/PageContext';
import { useLanguage, type Language } from '../contexts/LanguageContext';
import { useEscapeKey } from '../hooks/useEscapeKey';
import { dateLocale } from '../utils/dateLocale';
import ModalPortal from './ui/ModalPortal';
import { userScopedKey } from '../utils/currentUser';

// ============ Types ============

interface ModelWithVersions {
  id: string;
  name: string;
  root_path: string;
  version_count: number;
  total_size: number;
  model_type: string | null;
  last_updated: string;
}

interface ModelVersion {
  id: string;
  model_id: string;
  version_name: string;
  version_number: number;
  path: string;
  size_bytes: number;
  file_count: number;
  created_at: string;
  is_root: boolean;
  parent_version_id: string | null;
  training_metrics: TrainingMetrics | null;
}

interface TrainingMetrics {
  final_train_loss: number;
  final_val_loss: number | null;
  total_epochs: number;
  total_steps: number;
  best_epoch: number | null;
  training_duration_seconds: number | null;
}

interface VersionFile {
  name: string;
  path: string;
  size_bytes: number;
  is_dir: boolean;
}

// ============ Helper Functions ============

function formatBytes(bytes: number): string {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

function formatDate(dateString: string, language: Language): string {
  const date = new Date(dateString);
  return date.toLocaleDateString(dateLocale(language), {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
  });
}

function formatDuration(seconds: number | null): string {
  if (!seconds) return '-';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = Math.floor(seconds % 60);
  if (hours > 0) return `${hours}h ${minutes}m`;
  // Kurze Laeufe zeigten "0m" — bei 27 Sekunden Trainingszeit sah es aus,
  // als sei die Dauer gar nicht erfasst worden.
  if (minutes > 0) return `${minutes}m ${secs}s`;
  return `${secs}s`;
}

function getFileIcon(name: string, isDir: boolean) {
  if (isDir) return <FolderOpen className="w-3.5 h-3.5 text-yellow-400" />;
  const ext = name.split('.').pop()?.toLowerCase() || '';
  if (['png','jpg','jpeg','gif','webp'].includes(ext)) return <Image className="w-3.5 h-3.5 text-blue-400" />;
  if (['json','yaml','yml','toml','cfg','config','ini'].includes(ext)) return <FileCode className="w-3.5 h-3.5 text-green-400" />;
  if (['txt','md','log'].includes(ext)) return <FileText className="w-3.5 h-3.5 text-gray-400" />;
  if (['bin','safetensors','pt','pth','ckpt','pkl'].includes(ext)) return <Archive className="w-3.5 h-3.5 text-purple-400" />;
  return <File className="w-3.5 h-3.5 text-gray-500" />;
}

// ============ HuggingFace Upload — gemerkte Zugangsdaten ============

// Der Token ist ein Geheimnis und liegt im OS-Schluesselbund (secret_*), genau wie
// der KI-API-Key — dasselbe Konto wie in den Einstellungen. Der Namensraum (nicht
// geheim) bleibt im localStorage, damit der Repo-Vorschlag vorbelegt werden kann.
// Logischer Name; das Backend legt den Token im Konto des angemeldeten Nutzers ab.
const HF_TOKEN_ACCOUNT = 'hf_token';
const HF_OWNER_KEY = 'frametrain.hf.owner';

async function loadHfToken(): Promise<string> {
  try { return (await invoke<string | null>('secret_get', { key: HF_TOKEN_ACCOUNT })) || ''; }
  catch { return ''; }
}
async function saveHfToken(token: string): Promise<void> {
  try { if (token) await invoke('secret_set', { key: HF_TOKEN_ACCOUNT, value: token }); }
  catch { /* Schluesselbund nicht verfuegbar — Upload klappte trotzdem */ }
}
function loadHfOwner(): string {
  try { return localStorage.getItem(userScopedKey(HF_OWNER_KEY)) || ''; } catch { return ''; }
}
function saveHfOwner(owner: string) {
  try { localStorage.setItem(userScopedKey(HF_OWNER_KEY), owner); } catch { /* Privatmodus o.ae. */ }
}

export interface HfProgress {
  /** 0–100; < 0 = unbestimmt (laeuft, aber noch keine Prozentzahl) */
  percent: number;
  phase: string;
  /** Dateiname beim klassischen LFS-Upload, sonst leer */
  message: string;
  /** Xet-Upload: fertig verarbeitete / gesamte Dateien */
  filesDone: number | null;
  filesTotal: number | null;
  /** pipelined_upload: verarbeitete / gesamte Bytes und Tempo (Bytes/s) */
  bytesDone: number | null;
  bytesTotal: number | null;
  speed: number | null;
}

// Statuszeile unter dem Balken. Bei 100 % laeuft noch der Commit auf dem Hub —
// "Wird abgeschlossen" statt eines scheinbar haengenden "100 %".
export function hfStatusText(p: HfProgress | null, t: (key: string) => string): string {
  if (!p || p.percent < 0) {
    // Abschnitte ohne Prozentangabe — sonst stand minutenlang nur "Wird vorbereitet" da
    if (p?.phase === 'create_repo') return t('versionManager.exportModal.hfPhaseRepo');
    if (p?.phase === 'upload') return t('versionManager.exportModal.hfPhaseUpload');
    return t('versionManager.exportModal.hfPreparing');
  }
  if (p.percent >= 100) return t('versionManager.exportModal.hfFinalizing');
  if (p.bytesTotal) {
    const done = p.bytesDone ?? 0;
    const parts = [
      t('versionManager.exportModal.hfBytesProgress')
        .replace('{done}', formatBytes(done))
        .replace('{total}', formatBytes(p.bytesTotal)),
    ];
    if (p.speed && p.speed > 0) {
      parts.push(`${formatBytes(p.speed)}/s`);
      const remaining = Math.max(0, (p.bytesTotal - done) / p.speed);
      parts.push(t('versionManager.exportModal.hfRemaining').replace('{time}', formatElapsed(remaining)));
    }
    return parts.join(' · ');
  }
  if (p.filesTotal) {
    return t('versionManager.exportModal.hfFilesProgress')
      .replace('{done}', String(p.filesDone ?? 0))
      .replace('{total}', String(p.filesTotal));
  }
  return p.message || t('versionManager.exportModal.hfUploading');
}

// Sekunden → "m:ss"
export function formatElapsed(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// Modellname → gueltiger Repo-Slug (HuggingFace erlaubt a-z0-9._-)
function slugifyRepo(name: string): string {
  return name.toLowerCase().trim()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 96) || 'mein-modell';
}

// ============ Version Files Panel ============

function VersionFilesPanel({ versionPath }: { versionPath: string }) {
  const [files, setFiles] = useState<VersionFile[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const { t } = useLanguage();

  useEffect(() => {
    loadFiles();
  }, [versionPath]);

  const loadFiles = async () => {
    setLoading(true);
    setError('');
    try {
      const result = await invoke<VersionFile[]>('list_version_files', { path: versionPath });
      setFiles(result);
    } catch (e: any) {
      // Fallback: versuche Pfad mit read_dir direkt
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center gap-2 px-3 py-4 text-xs text-gray-500">
        <Loader2 className="w-3.5 h-3.5 animate-spin" />
        {t('versionManager.filesPanel.loading')}
      </div>
    );
  }

  if (error) {
    return (
      <div className="px-3 py-3">
        <div className="flex items-start gap-2 p-2.5 bg-red-500/10 border border-red-500/20 rounded-lg">
          <AlertCircle className="w-3.5 h-3.5 text-red-400 shrink-0 mt-0.5" />
          <div>
            <div className="text-xs font-medium text-red-300 mb-0.5">{t('versionManager.filesPanel.errorTitle')}</div>
            <div className="text-[10px] text-red-400/70 font-mono break-all">{error}</div>
          </div>
        </div>
        <div className="mt-2 px-1">
          <div className="text-[10px] text-gray-600 font-mono truncate" title={versionPath}>{versionPath}</div>
        </div>
      </div>
    );
  }

  if (files.length === 0) {
    return (
      <div className="px-3 py-4 text-xs text-gray-500 text-center">
        {t('versionManager.filesPanel.empty')}
      </div>
    );
  }

  // Ordner zuerst, dann Dateien — alphabetisch
  const sorted = [...files].sort((a, b) => {
    if (a.is_dir !== b.is_dir) return a.is_dir ? -1 : 1;
    return a.name.localeCompare(b.name);
  });

  return (
    <div className="divide-y divide-white/[0.05]">
      {sorted.map((f) => (
        <div key={f.path} className="flex items-center gap-2.5 px-3 py-2 hover:bg-white/[0.04] transition-colors">
          <div className="shrink-0">{getFileIcon(f.name, f.is_dir)}</div>
          <span className={`flex-1 text-xs truncate ${f.is_dir ? 'text-yellow-300/80' : 'text-gray-300'}`}>
            {f.name}
          </span>
          {!f.is_dir && f.size_bytes > 0 && (
            <span className="text-[10px] text-gray-600 shrink-0">{formatBytes(f.size_bytes)}</span>
          )}
        </div>
      ))}
      <div className="px-3 py-2 text-[10px] text-gray-600">
        {files.filter(f => !f.is_dir).length === 1
          ? t('versionManager.filesPanel.fileCount', { count: '1' })
          : t('versionManager.filesPanel.fileCountPlural', { count: String(files.filter(f => !f.is_dir).length) })
        }
        {files.filter(f => f.is_dir).length > 0 && (
          ', ' + t('versionManager.filesPanel.folderCount', { count: String(files.filter(f => f.is_dir).length) })
        )}
      </div>
    </div>
  );
}

// ============ Versions Modal ============

interface VersionsModalProps {
  model: ModelWithVersions;
  versions: ModelVersion[];
  onClose: () => void;
  onDelete: (versionId: string) => Promise<void>;
  onRename: (versionId: string, newName: string) => Promise<void>;
  onExport: (versionId: string, versionName: string) => Promise<void>;
  onUploadHf: (versionId: string, repoId: string, token: string, isPrivate: boolean) => Promise<string>;
  onRefresh: () => Promise<void>;
  gradient: string;
  primaryColor: string;
}

function VersionsModal({ 
  model, 
  versions, 
  onClose, 
  onDelete,
  onRename,
  onExport,
  onUploadHf,
  onRefresh,
  gradient,
  primaryColor
}: VersionsModalProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState('');
  const [loading, setLoading] = useState(false);
  const [showExportModal, setShowExportModal] = useState(false);
  const [exportingVersion, setExportingVersion] = useState<ModelVersion | null>(null);
  // HuggingFace-Upload — eigenes ausklappbares Formular im Export-Dialog
  const [showHfForm, setShowHfForm] = useState(false);
  const [hfRepo, setHfRepo] = useState('');
  const [hfToken, setHfToken] = useState('');
  const [hfPrivate, setHfPrivate] = useState(false);
  const [hfUploading, setHfUploading] = useState(false);
  // Live-Fortschritt aus den Backend-Events; percent < 0 = unbestimmt
  const [hfProgress, setHfProgress] = useState<HfProgress | null>(null);
  const uploadingVersionIdRef = useRef<string | null>(null);
  // Mitlaufende Zeit — Lebenszeichen, solange noch keine Prozentzahl da ist
  const [hfElapsed, setHfElapsed] = useState(0);
  // Export-Overlay zuerst, sonst der ganze Versions-Dialog.
  // Waehrend eines laufenden Uploads bleibt der Dialog offen (Abbruch nicht moeglich).
  useEscapeKey(() => {
    if (hfUploading) return;
    if (showExportModal) { setShowExportModal(false); setShowHfForm(false); }
    else onClose();
  });
  const [expandedVersionId, setExpandedVersionId] = useState<string | null>(null);
  const { t, language } = useLanguage();

  // Live-Fortschritt des HuggingFace-Uploads aus dem Backend
  useEffect(() => {
    const unlisten = listen<{
      version_id: string;
      percent: number;
      phase: string;
      message: string;
      files_done: number | null;
      files_total: number | null;
      bytes_done: number | null;
      bytes_total: number | null;
      speed: number | null;
    }>(
      'hf-upload-progress',
      (e) => {
        if (e.payload.version_id !== uploadingVersionIdRef.current) return;
        setHfProgress({
          percent: e.payload.percent,
          phase: e.payload.phase,
          message: e.payload.message,
          filesDone: e.payload.files_done,
          filesTotal: e.payload.files_total,
          bytesDone: e.payload.bytes_done,
          bytesTotal: e.payload.bytes_total,
          speed: e.payload.speed,
        });
      }
    );
    return () => { unlisten.then(f => f()); };
  }, []);

  useEffect(() => {
    if (!hfUploading) { setHfElapsed(0); return; }
    const start = Date.now();
    const id = setInterval(() => setHfElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => clearInterval(id);
  }, [hfUploading]);

  const handleStartEdit = (version: ModelVersion) => {
    setEditingId(version.id);
    setEditName(version.version_name);
  };

  const handleCancelEdit = () => {
    setEditingId(null);
    setEditName('');
  };

  const handleSaveEdit = async (versionId: string) => {
    if (!editName.trim()) return;
    setLoading(true);
    try {
      await onRename(versionId, editName.trim());
      setEditingId(null);
      setEditName('');
    } catch (err) {
      // Error is handled by parent
    } finally {
      setLoading(false);
    }
  };

  const handleDelete = async (versionId: string, versionName: string) => {
    if (!confirm(t('versionManager.versionsModal.deleteConfirm').replace('{name}', versionName))) return;
    setLoading(true);
    try {
      await onDelete(versionId);
    } catch (err) {
      // Error is handled by parent
    } finally {
      setLoading(false);
    }
  };

  const handleExportClick = (version: ModelVersion) => {
    setExportingVersion(version);
    // HuggingFace-Formular vorbelegen: Vorschlag "owner/modell" sofort setzen,
    // Token aus dem Schluesselbund nachladen (asynchron).
    const owner = loadHfOwner();
    const slug = slugifyRepo(model.name);
    setHfRepo(owner ? `${owner}/${slug}` : slug);
    setHfToken('');
    setHfPrivate(false);
    setShowHfForm(false);
    setShowExportModal(true);
    loadHfToken().then(setHfToken);
  };

  const handleUploadHf = async () => {
    if (!exportingVersion) return;
    const repo = hfRepo.trim();
    const token = hfToken.trim();
    if (!repo || !token) return; // Button ist ohnehin deaktiviert
    uploadingVersionIdRef.current = exportingVersion.id;
    setHfProgress({
      percent: -1, phase: 'starting', message: '',
      filesDone: null, filesTotal: null, bytesDone: null, bytesTotal: null, speed: null,
    });
    setHfUploading(true);
    try {
      await onUploadHf(exportingVersion.id, repo, token, hfPrivate);
      // Erst nach Erfolg merken — ein falscher Token wird nicht konserviert
      await saveHfToken(token);
      if (repo.includes('/')) saveHfOwner(repo.split('/')[0]);
      setShowExportModal(false);
      setShowHfForm(false);
      setExportingVersion(null);
    } catch (err) {
      // Fehler zeigt die Elternkomponente als Notification
    } finally {
      setHfUploading(false);
      setHfProgress(null);
      uploadingVersionIdRef.current = null;
    }
  };

  const openHfTokenPage = () => {
    const url = 'https://huggingface.co/settings/tokens';
    openUrl(url).catch(() => { try { window.open(url, '_blank'); } catch { /* ignore */ } });
  };

  const handleExportLocal = async () => {
    if (!exportingVersion) return;
    setLoading(true);
    try {
      await onExport(exportingVersion.id, exportingVersion.version_name);
      setShowExportModal(false);
      setExportingVersion(null);
    } catch (err) {
      // Error is handled by parent
    } finally {
      setLoading(false);
    }
  };

  // Rechtsklick auf eine Version: dieselben Aktionen wie die Knoepfe der Karte
  // plus die Wege in Analyse, Tests und Hosting mit genau dieser Version.
  useContextMenuActions(({ target }) => {
    if (showExportModal) return [];
    const id = target?.closest('[data-version-id]')?.getAttribute('data-version-id');
    const v = id ? versions.find(x => x.id === id) : undefined;
    if (!v) return [];
    const geheZu = (view: AppView) => () => navigateToModel(view, { modelId: model.id, versionId: v.id });
    const aktionen: ContextMenuAction[] = [
      { id: 'vm-rename', group: v.version_name, label: t('versionManager.menu.rename'), icon: Edit2,
        onSelect: () => handleStartEdit(v) },
      { id: 'vm-export', group: v.version_name, label: t('versionManager.menu.export'), icon: Download,
        onSelect: () => handleExportClick(v) },
      { id: 'vm-analysis', group: v.version_name, label: t('versionManager.menu.analysis'), icon: BarChart3,
        onSelect: geheZu('analysis') },
      { id: 'vm-test', group: v.version_name, label: t('versionManager.menu.test'), icon: FlaskConical,
        onSelect: geheZu('tests') },
      { id: 'vm-host', group: v.version_name, label: t('versionManager.menu.host'), icon: Server,
        onSelect: geheZu('hosting') },
      { id: 'vm-finder', group: v.version_name, label: t('versionManager.menu.revealInFinder'), icon: FolderOpen,
        disabled: !v.path,
        onSelect: () => { void invoke('open_path_in_finder', { path: v.path }).catch(() => {}); } },
    ];
    if (!v.is_root) {
      aktionen.push({ id: 'vm-delete', group: v.version_name, label: t('common.delete'), icon: Trash2, danger: true,
        onSelect: () => { void handleDelete(v.id, v.version_name); } });
    }
    return aktionen;
  });

  // Sort: root first, then by version number desc
  const sortedVersions = [...versions].sort((a, b) => {
    if (a.is_root) return -1;
    if (b.is_root) return 1;
    return b.version_number - a.version_number;
  });

  return (
    <ModalPortal><div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-50 flex items-center justify-center p-4">
      <div className="bg-slate-900 rounded-2xl border border-white/10 w-full max-w-4xl max-h-[85vh] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-white/10">
          <div className="flex items-center gap-3">
            <GitBranch className="w-6 h-6 text-purple-400" />
            <div>
              <h2 className="text-xl font-bold text-white">{model.name}</h2>
              <p className="text-sm text-gray-400">{versions.length === 1 ? t('versionManager.versionsModal.versionsCount', { count: '1' }) : t('versionManager.versionsModal.versionsCountPlural', { count: String(versions.length) })}</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={onRefresh}
              disabled={loading}
              className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-gray-400 hover:text-white transition-all disabled:opacity-50"
              title={t('versionManager.versionsModal.refreshTooltip')}
            >
              <RefreshCw className={`w-5 h-5 ${loading ? 'animate-spin' : ''}`} />
            </button>
            <button
              onClick={onClose}
              className="p-2 rounded-lg hover:bg-white/5 text-gray-400 hover:text-white transition-all"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Versions List */}
        <div className="p-6 overflow-y-auto max-h-[65vh]">
          <div className="space-y-3">
            {sortedVersions.map((version) => (
              <div
                key={version.id}
                data-version-id={version.id}
                className={`rounded-xl border transition-all overflow-hidden ${
                  version.is_root 
                    ? 'border-yellow-500/30 bg-yellow-500/5' 
                    : 'border-white/10'
                }`}
              >
                {/* Klickbarer Header der Karte */}
                <div
                  className={`flex items-start gap-4 p-4 cursor-pointer transition-colors ${
                    expandedVersionId === version.id
                      ? version.is_root ? 'bg-yellow-500/10' : 'bg-white/[0.07]'
                      : version.is_root ? 'bg-yellow-500/5 hover:bg-yellow-500/10' : 'bg-white/5 hover:bg-white/[0.07]'
                  }`}
                  onClick={() => {
                    if (editingId === version.id) return; // kein Toggle beim Editieren
                    setExpandedVersionId(expandedVersionId === version.id ? null : version.id);
                  }}
                >
                  <div className="flex-1 min-w-0">
                    {/* Name / Edit */}
                    {editingId === version.id ? (
                      <div className="flex items-center gap-2 mb-2" onClick={e => e.stopPropagation()}>
                        <input
                          type="text"
                          value={editName}
                          onChange={(e) => setEditName(e.target.value)}
                          className="flex-1 px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm focus:outline-none focus:ring-2"
                          style={{ '--tw-ring-color': primaryColor } as React.CSSProperties}
                          autoFocus
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') handleSaveEdit(version.id);
                            if (e.key === 'Escape') handleCancelEdit();
                          }}
                        />
                        <button
                          onClick={() => handleSaveEdit(version.id)}
                          disabled={loading}
                          className="p-2 rounded-lg bg-green-500/20 hover:bg-green-500/30 text-green-400 transition-all disabled:opacity-50"
                        >
                          <Check className="w-4 h-4" />
                        </button>
                        <button
                          onClick={handleCancelEdit}
                          disabled={loading}
                          className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-gray-400 transition-all disabled:opacity-50"
                        >
                          <X className="w-4 h-4" />
                        </button>
                      </div>
                    ) : (
                      <div className="flex items-center gap-2 mb-2">
                        <h3 className="font-semibold text-white">{version.version_name}</h3>
                        {version.is_root && (
                          <span className="px-2 py-0.5 bg-yellow-500/20 text-yellow-400 text-xs rounded-full flex items-center gap-1">
                            <Star className="w-3 h-3" />
                            {t('versionManager.versionsModal.originalBadge')}
                          </span>
                        )}
                      </div>
                    )}

                    {/* Stats Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                      <div className="flex items-center gap-2 text-gray-400">
                        <FileBox className="w-4 h-4" />
                        <span>{t('versionManager.versionsModal.filesLabel', { count: String(version.file_count) })}</span>
                      </div>
                      <div className="flex items-center gap-2 text-gray-400">
                        <HardDrive className="w-4 h-4" />
                        <span>{formatBytes(version.size_bytes)}</span>
                      </div>
                      <div className="flex items-center gap-2 text-gray-400">
                        <Calendar className="w-4 h-4" />
                        <span className="text-xs">{formatDate(version.created_at, language)}</span>
                      </div>
                      {!version.is_root && (
                        <div className="flex items-center gap-2 text-gray-400">
                          <GitBranch className="w-4 h-4" />
                          <span className="text-xs">{t('versionManager.versionsModal.versionLabel').replace('{n}', String(version.version_number))}</span>
                        </div>
                      )}
                    </div>

                    {/* Training Metrics */}
                    {version.training_metrics && (
                      <div className="mt-3 pt-3 border-t border-white/10">
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
                          <div>
                            <div className="text-gray-500 mb-1">{t('versionManager.versionsModal.metricsTrainLoss')}</div>
                            <div className="text-white font-medium flex items-center gap-1">
                              <TrendingUp className="w-3 h-3 text-blue-400" />
                              {version.training_metrics.final_train_loss.toFixed(4)}
                            </div>
                          </div>
                          {version.training_metrics.final_val_loss !== null && (
                            <div>
                              <div className="text-gray-500 mb-1">{t('versionManager.versionsModal.metricsValLoss')}</div>
                              <div className="text-white font-medium">
                                {version.training_metrics.final_val_loss.toFixed(4)}
                              </div>
                            </div>
                          )}
                          <div>
                            <div className="text-gray-500 mb-1">{t('versionManager.versionsModal.metricsEpochs')}</div>
                            <div className="text-white font-medium">
                              {version.training_metrics.total_epochs}
                            </div>
                          </div>
                          <div>
                            <div className="text-gray-500 mb-1">{t('versionManager.versionsModal.metricsDuration')}</div>
                            <div className="text-white font-medium flex items-center gap-1">
                              <Clock className="w-3 h-3 text-purple-400" />
                              {formatDuration(version.training_metrics.training_duration_seconds)}
                            </div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* Path */}
                    <div className="mt-2 text-xs text-gray-600 truncate" title={version.path}>
                      {version.path}
                    </div>
                  </div>

                  {/* Right side: expand chevron + actions */}
                  <div className="flex items-center gap-1 shrink-0">
                    {editingId !== version.id && (
                      <>
                        <button
                          onClick={(e) => { e.stopPropagation(); handleExportClick(version); }}
                          disabled={loading}
                          className="p-2 rounded-lg text-gray-500 hover:text-green-400 hover:bg-green-500/10 transition-all disabled:opacity-50"
                          title={t('versionManager.versionsModal.exportTooltip')}
                        >
                          <FolderDown className="w-4 h-4" />
                        </button>
                        <button
                          onClick={(e) => { e.stopPropagation(); handleStartEdit(version); }}
                          disabled={loading}
                          className="p-2 rounded-lg text-gray-500 hover:text-blue-400 hover:bg-blue-500/10 transition-all disabled:opacity-50"
                          title={t('versionManager.versionsModal.renameTooltip')}
                        >
                          <Edit2 className="w-4 h-4" />
                        </button>
                        {!version.is_root && (
                          <button
                            onClick={(e) => { e.stopPropagation(); handleDelete(version.id, version.version_name); }}
                            disabled={loading}
                            className="p-2 rounded-lg text-gray-500 hover:text-red-400 hover:bg-red-500/10 transition-all disabled:opacity-50"
                            title={t('versionManager.versionsModal.deleteTooltip')}
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        )}
                        <div className="w-px h-5 bg-white/10 mx-1" />
                      </>
                    )}
                    <ChevronDown
                      className={`w-4 h-4 text-gray-500 transition-transform ${
                        expandedVersionId === version.id ? 'rotate-180' : ''
                      }`}
                    />
                  </div>
                </div>

                {/* Ausgeklappter Dateibereich */}
                {expandedVersionId === version.id && (
                  <div className="border-t border-white/10">
                    <div className="px-4 py-2 flex items-center gap-2 bg-white/[0.02]">
                      <FolderOpen className="w-3.5 h-3.5 text-gray-500" />
                      <span className="text-xs font-medium text-gray-400">{t('versionManager.versionsModal.filesSection')}</span>
                    </div>
                    <VersionFilesPanel versionPath={version.path} />
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Footer */}
        <div className="p-6 border-t border-white/10">
          <button
            onClick={onClose}
            className={`w-full py-3 bg-gradient-to-r ${gradient} rounded-lg text-white font-medium hover:opacity-90 transition-all`}
          >
            {t('versionManager.versionsModal.closeButton')}
          </button>
        </div>
      </div>

      {/* Export Modal */}
      {showExportModal && exportingVersion && (
        <ModalPortal><div className="fixed inset-0 bg-black/70 backdrop-blur-sm z-[60] flex items-center justify-center p-4">
          <div className="bg-slate-900 rounded-2xl border border-white/10 w-full max-w-md">
            {/* Export Modal Header */}
            <div className="flex items-center justify-between p-6 border-b border-white/10">
              <div className="flex items-center gap-3">
                <FolderDown className="w-6 h-6 text-green-400" />
                <div>
                  <h3 className="text-lg font-bold text-white">{t('versionManager.exportModal.title')}</h3>
                  <p className="text-sm text-gray-400">{exportingVersion.version_name}</p>
                </div>
              </div>
              <button
                onClick={() => {
                  setShowExportModal(false);
                  setShowHfForm(false);
                  setExportingVersion(null);
                }}
                disabled={loading || hfUploading}
                className="p-2 rounded-lg hover:bg-white/5 text-gray-400 hover:text-white transition-all disabled:opacity-50"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Export Options */}
            <div className="p-6 space-y-4">
              <p className="text-gray-400 text-sm">
                {t('versionManager.exportModal.description')}
              </p>

              {/* Local Download */}
              <button
                onClick={handleExportLocal}
                disabled={loading}
                className="w-full flex items-center gap-4 p-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl transition-all disabled:opacity-50 group"
              >
                <div className="p-3 bg-gradient-to-r from-emerald-500 to-emerald-500 rounded-lg group-hover:scale-110 transition-transform">
                  <Download className="w-6 h-6 text-white" />
                </div>
                <div className="flex-1 text-left">
                  <div className="font-semibold text-white">{t('versionManager.exportModal.localTitle')}</div>
                  <div className="text-sm text-gray-400">{t('versionManager.exportModal.localDesc')}</div>
                </div>
                {loading && <Loader2 className="w-5 h-5 text-gray-400 animate-spin" />}
              </button>

              {/* HuggingFace Upload */}
              <div className="rounded-xl border border-blue-500/40 overflow-hidden">
                <button
                  onClick={() => setShowHfForm(v => !v)}
                  disabled={loading || hfUploading}
                  className="w-full flex items-center gap-4 p-4 bg-blue-500/5 hover:bg-blue-500/10 transition-all disabled:opacity-50 group"
                >
                  <div className="p-3 bg-gradient-to-r from-amber-500 to-amber-500 rounded-lg group-hover:scale-110 transition-transform">
                    <Upload className="w-6 h-6 text-white" />
                  </div>
                  <div className="flex-1 text-left">
                    <div className="font-semibold text-white">{t('versionManager.exportModal.hfTitle')}</div>
                    <div className="text-sm text-gray-400">{t('versionManager.exportModal.hfDesc')}</div>
                  </div>
                  <ChevronDown className={`w-5 h-5 text-gray-400 transition-transform ${showHfForm ? 'rotate-180' : ''}`} />
                </button>

                {showHfForm && (
                  <div className="p-4 pt-1 space-y-3 bg-blue-500/[0.03] border-t border-blue-500/20">
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">{t('versionManager.exportModal.hfRepoLabel')}</label>
                      <input
                        type="text"
                        value={hfRepo}
                        onChange={(e) => setHfRepo(e.target.value)}
                        disabled={hfUploading}
                        placeholder={t('versionManager.exportModal.hfRepoPlaceholder')}
                        spellCheck={false}
                        autoCapitalize="none"
                        className="w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-gray-400 mb-1">{t('versionManager.exportModal.hfTokenLabel')}</label>
                      <input
                        type="password"
                        value={hfToken}
                        onChange={(e) => setHfToken(e.target.value)}
                        disabled={hfUploading}
                        placeholder="hf_..."
                        spellCheck={false}
                        autoCapitalize="none"
                        className="w-full px-3 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm font-mono focus:outline-none focus:ring-2 focus:ring-blue-500/50 disabled:opacity-50"
                      />
                    </div>
                    <label className="flex items-center gap-2 text-sm text-gray-300 cursor-pointer select-none">
                      <input
                        type="checkbox"
                        checked={hfPrivate}
                        onChange={(e) => setHfPrivate(e.target.checked)}
                        disabled={hfUploading}
                        className="w-4 h-4 rounded border-white/20 bg-white/5 accent-blue-500"
                      />
                      {t('versionManager.exportModal.hfPrivate')}
                    </label>
                    <button
                      onClick={handleUploadHf}
                      disabled={hfUploading || !hfRepo.trim() || !hfToken.trim()}
                      className="w-full flex items-center justify-center gap-2 py-2.5 bg-gradient-to-r from-amber-500 to-amber-500 rounded-lg text-white font-medium hover:opacity-90 transition-all disabled:opacity-40 disabled:cursor-not-allowed"
                    >
                      {hfUploading ? (
                        <><Loader2 className="w-4 h-4 animate-spin" />{t('versionManager.exportModal.hfUploading')}</>
                      ) : (
                        <><Upload className="w-4 h-4" />{t('versionManager.exportModal.hfUploadButton')}</>
                      )}
                    </button>

                    {hfUploading && (
                      <div className="space-y-1.5">
                        <div className="h-2 w-full bg-white/10 rounded-full overflow-hidden">
                          {hfProgress && hfProgress.percent >= 0 ? (
                            <div
                              className="h-full bg-gradient-to-r from-amber-500 to-amber-500 rounded-full transition-all duration-200"
                              style={{ width: `${Math.min(100, Math.max(0, hfProgress.percent))}%` }}
                            />
                          ) : (
                            <div className="h-full w-full bg-gradient-to-r from-amber-500 to-amber-500 rounded-full animate-pulse" />
                          )}
                        </div>
                        <div className="flex items-center justify-between text-[11px] text-gray-400">
                          <span className="truncate">{hfStatusText(hfProgress, t)}</span>
                          <span className="tabular-nums shrink-0 ml-2 text-gray-300">
                            {hfProgress && hfProgress.percent >= 0
                              ? `${Math.round(hfProgress.percent)}%`
                              : formatElapsed(hfElapsed)}
                          </span>
                        </div>
                      </div>
                    )}

                    <div className="text-[11px] text-gray-500 leading-relaxed">
                      {hfUploading ? t('versionManager.exportModal.hfUploadingHint') : t('versionManager.exportModal.hfHint')}
                      {' · '}
                      <button onClick={openHfTokenPage} className="text-blue-400 hover:underline">
                        {t('versionManager.exportModal.hfCreateToken')}
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* SphereNet Upload - Disabled */}
              <button
                disabled
                className="w-full flex items-center gap-4 p-4 bg-white/5 border border-white/10 rounded-xl opacity-50 cursor-not-allowed"
              >
                <div className="p-3 bg-gradient-to-r from-[var(--ft-accent)] to-[var(--ft-accent)] rounded-lg">
                  <Upload className="w-6 h-6 text-white" />
                </div>
                <div className="flex-1 text-left">
                  <div className="font-semibold text-white flex items-center gap-2">
                    {t('versionManager.exportModal.sphereNetTitle')}
                    <span className="px-2 py-0.5 bg-amber-500/20 text-amber-400 text-xs rounded-full">
                      {t('versionManager.exportModal.sphereNetSoon')}
                    </span>
                  </div>
                  <div className="text-sm text-gray-400">{t('versionManager.exportModal.sphereNetDesc')}</div>
                </div>
              </button>
            </div>

            {/* Cancel Button */}
            <div className="p-6 border-t border-white/10">
              <button
                onClick={() => {
                  setShowExportModal(false);
                  setShowHfForm(false);
                  setExportingVersion(null);
                }}
                disabled={loading || hfUploading}
                className="w-full py-2.5 bg-white/5 hover:bg-white/10 rounded-lg text-white transition-all disabled:opacity-50"
              >
                {t('common.cancel')}
              </button>
            </div>
          </div>
        </div></ModalPortal>
      )}
    </div></ModalPortal>
  );
}

// ============ Main Component ============

export default function VersionManager() {
  const { currentTheme } = useTheme();
  const { success, error, warning } = useNotification();
  const { setCurrentPageContent } = usePageContext();
  const { t, language } = useLanguage();
  const [models, setModels] = useState<ModelWithVersions[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedModel, setSelectedModel] = useState<ModelWithVersions | null>(null);
  const [modelVersions, setModelVersions] = useState<ModelVersion[]>([]);
  const [showVersionsModal, setShowVersionsModal] = useState(false);

  useEffect(() => {
    loadModels();
  }, []);

  // Page context for AI coach
  useEffect(() => {
    const lines = [
      '=== FrameTrain Versionen-Manager (VersionManager) ===',
      '',
      '--- Seitenzweck ---',
      'Hier werden alle trainierten Modell-Versionen verwaltet.',
      'Jede Trainingsrunde erstellt eine neue Version. Original-Modelle sind als "Original" markiert.',
      '',
      '--- Verf\u00fcgbare Aktionen ---',
      '\u2022 Versionen anzeigen: Klick auf ein Modell \u2192 \u00d6ffnet Versions-\u00dcbersicht mit allen Trainingsst\u00e4nden',
      '  - Jede Version zeigt: Trainings-Metriken (Loss, Epochen), Dateigr\u00f6\u00dfe, Erstellungsdatum',
      '  - Version umbenennen: Stift-Icon \u2192 Name \u00e4ndern + Enter',
      '  - Version exportieren: Download-Icon \u2192 Kopiert Modell in ausgew\u00e4hlten Ordner',
      '  - Version l\u00f6schen: Trash-Icon \u2192 Entfernt Version dauerhaft (Original kann nicht gel\u00f6scht werden)',
      '\u2022 Refresh-Button: Versionen nach Training neu laden',
      '',
      '--- Versionsstruktur ---',
      '  Original (v0): Das urspr\u00fcnglich importierte Modell, kann nicht gel\u00f6scht werden',
      '  v1, v2, v3...: Jede abgeschlossene Trainingsrunde erstellt eine neue Version',
      '  Versionen bauen aufeinander auf (Tree-Struktur)',
      '',
      '--- M\u00f6gliche Fehler ---',
      '\u2022 "Keine Versionen": Modell wurde noch nicht trainiert (nur Original vorhanden)',
      '\u2022 "Export fehlgeschlagen": Zielordner-Berechtigungen pr\u00fcfen',
      '\u2022 "L\u00f6schen fehlgeschlagen": Version wird m\u00f6glicherweise noch verwendet',
      '',
      `--- Vorhandene Modelle (${models.length}) ---`,
      ...(models.length === 0
        ? ['Keine Modelle vorhanden. F\u00fcge zuerst ein Modell auf der Modelle-Seite hinzu.']
        : models.map(m => [
            `\u2022 "${m.name}" | ${m.version_count} Version(en) | ${formatBytes(m.total_size)}`,
            m.model_type ? `  Typ: ${m.model_type}` : '',
          ].filter(Boolean).join('\n'))
      ),
      selectedModel ? `\n--- Aktuell ge\u00f6ffnetes Modell: "${selectedModel.name}" ---` : '',
      selectedModel && modelVersions.length > 0 ? [
        `Versionen (${modelVersions.length}):`,
        ...modelVersions.map(v => [
          `  \u2022 ${v.is_root ? 'Original: ' : ''}"${v.version_name}" (v${v.version_number})`,
          v.training_metrics ? `    Loss: ${v.training_metrics.final_train_loss.toFixed(6)} | Epochen: ${v.training_metrics.total_epochs} | Steps: ${v.training_metrics.total_steps}` : '    (keine Trainings-Metriken)',
        ].join('\n'))
      ].join('\n') : '',
    ].filter(Boolean);
    setCurrentPageContent(lines.join('\n'), 'versions');
  }, [models, selectedModel, modelVersions, setCurrentPageContent]);

  // Auto-refresh when training completes
  useEffect(() => {
    // Listen for training complete events
    const unlistenComplete = listen('training-complete', () => {
      console.log('[VersionManager] Training complete detected, refreshing...');
      loadModels();
    });

    const unlistenFinished = listen('training-finished', () => {
      console.log('[VersionManager] Training finished detected, refreshing...');
      loadModels();
    });
    
    return () => {
      unlistenComplete.then(f => f());
      unlistenFinished.then(f => f());
    };
  }, []);


  const loadModels = async () => {
    try {
      setLoading(true);
      const modelList = await invoke<ModelWithVersions[]>('list_models_with_versions');
      setModels(modelList);
    } catch (err: any) {
      console.error('Error loading models:', err);
      error(t('versionManager.notifications.loadError'), String(err));
    } finally {
      setLoading(false);
    }
  };

  const loadVersions = async (modelId: string) => {
    try {
      const versions = await invoke<ModelVersion[]>('list_model_versions', { modelId });
      setModelVersions(versions);
    } catch (err: any) {
      console.error('Error loading versions:', err);
      error(t('versionManager.notifications.loadVersionsError'), ... [String(err)]);
      throw err;
    }
  };

  // Rechtsklick auf der Seite (nicht im Versionsfenster)
  useContextMenuActions(({ target }) => {
    if (showVersionsModal) return [];
    const aktionen: ContextMenuAction[] = [];
    const id = target?.closest('[data-model-id]')?.getAttribute('data-model-id');
    const m = id ? models.find(x => x.id === id) : undefined;
    if (m) {
      aktionen.push(
        { id: 'vm-show', group: m.name, label: t('versionManager.modelCard.showVersionsButton'), icon: GitBranch,
          onSelect: () => { void handleShowVersions(m); } },
        { id: 'vm-model-finder', group: m.name, label: t('versionManager.menu.revealInFinder'), icon: FolderOpen,
          disabled: !m.root_path,
          onSelect: () => { void invoke('open_path_in_finder', { path: m.root_path }).catch(() => {}); } },
      );
    }
    aktionen.push({ id: 'vm-refresh', group: t('sidebar.nav.versions'), label: t('common.refresh'), icon: RefreshCw,
      onSelect: () => { void loadModels(); } });
    return aktionen;
  });

  const handleShowVersions = async (model: ModelWithVersions) => {
    setSelectedModel(model);
    try {
      await loadVersions(model.id);
      setShowVersionsModal(true);
    } catch (err) {
      // Error already handled
    }
  };

  const handleCloseVersions = () => {
    setShowVersionsModal(false);
    setSelectedModel(null);
    setModelVersions([]);
  };

  const handleDeleteVersion = async (versionId: string) => {
    try {
      await invoke('delete_model_version', { versionId });
      success(t('versionManager.notifications.deleteSuccess'), t('versionManager.notifications.deleteSuccessDetail'));
      if (selectedModel) {
        await loadVersions(selectedModel.id);
        await loadModels(); // Refresh model list to update counts
      }
    } catch (err: any) {
      error(t('versionManager.notifications.deleteFailed'), ... [String(err)]);
      throw err;
    }
  };

  const handleRenameVersion = async (versionId: string, newName: string) => {
    try {
      await invoke('rename_model_version', { versionId, newName });
      success(t('versionManager.notifications.renameSuccess'), t('versionManager.notifications.renameSuccessDetail'));
      if (selectedModel) {
        await loadVersions(selectedModel.id);
      }
    } catch (err: any) {
      error(t('versionManager.notifications.renameFailed'), ... [String(err)]);
      throw err;
    }
  };

  const handleExportVersion = async (versionId: string, versionName: string) => {
    try {
      const exportPath = await invoke<string>('export_model_version', { versionId });
      success(t('versionManager.notifications.exportSuccess'), t('versionManager.notifications.exportSuccessDetail').replace('{name}', versionName).replace('{path}', exportPath))
    } catch (err: any) {
      error(t('versionManager.notifications.exportFailed'), ... [String(err)]);
      throw err;
    }
  };

  const handleUploadHuggingFace = async (
    versionId: string,
    repoId: string,
    token: string,
    isPrivate: boolean
  ): Promise<string> => {
    try {
      const url = await invoke<string>('upload_model_version_huggingface', {
        versionId,
        repoId,
        token,
        private: isPrivate,
      });
      success(
        t('versionManager.notifications.hfSuccess'),
        t('versionManager.notifications.hfSuccessDetail').replace('{url}', url)
      );
      return url;
    } catch (err: any) {
      error(t('versionManager.notifications.hfFailed'), ... [String(err)]);
      throw err;
    }
  };

  const handleRefreshVersions = async () => {
    if (selectedModel) {
      try {
        await loadVersions(selectedModel.id);
        await loadModels();
      } catch (err) {
        // Error already handled
      }
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="ft-h1">{t('versionManager.title')}</h1>
          <p className="text-gray-400 mt-1">{t('versionManager.subtitle')}</p>
        </div>
        <button
          onClick={loadModels}
          className="p-2 rounded-lg bg-white/5 hover:bg-white/10 text-gray-400 hover:text-white transition-all"
          title={t('versionManager.versionsModal.refreshTooltip')}
        >
          <RefreshCw className="w-5 h-5" />
        </button>
      </div>

      {/* Models List */}
      {loading ? (
        <div className="flex items-center justify-center py-20">
          <Loader2 className="w-8 h-8 text-gray-400 animate-spin" />
        </div>
      ) : models.length === 0 ? (
        <div className="bg-white/5 rounded-2xl border border-white/10 p-12 text-center">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-white/5 mb-4">
            <GitBranch className="w-8 h-8 text-gray-400" />
          </div>
          <h3 className="text-xl font-semibold text-white mb-2">{t('versionManager.emptyState.title')}</h3>
          <p className="text-gray-400">{t('versionManager.emptyState.description')}</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {models.map((model) => (
            <div
              key={model.id}
              data-model-id={model.id}
              className="bg-white/5 rounded-xl border border-white/10 p-5 hover:bg-white/[0.07] transition-all"
            >
              {/* Model Header */}
              <div className="flex items-start justify-between mb-4">
                <div className="flex items-center gap-3 flex-1 min-w-0">
                  <div className={`p-2 rounded-lg bg-gradient-to-r ${currentTheme.colors.gradient} flex-shrink-0`}>
                    <FolderOpen className="w-5 h-5 text-white" />
                  </div>
                  <div className="min-w-0">
                    <h3 className="font-semibold text-white truncate" title={model.name}>
                      {model.name}
                    </h3>
                    <p className="text-xs text-gray-500 truncate" title={model.root_path}>
                      {model.root_path}
                    </p>
                  </div>
                </div>
              </div>

              {/* Model Stats */}
              <div className="grid grid-cols-2 gap-3 mb-4 text-sm">
                <div className="flex items-center gap-2 text-gray-400">
                  <GitBranch className="w-4 h-4" />
                  <span>{model.version_count === 1 ? t('versionManager.modelCard.versionsLabel', { count: '1' }) : t('versionManager.modelCard.versionsLabelPlural', { count: String(model.version_count) })}</span>
                </div>
                <div className="flex items-center gap-2 text-gray-400">
                  <HardDrive className="w-4 h-4" />
                  <span>{formatBytes(model.total_size)}</span>
                </div>
                {model.model_type && (
                  <div className="flex items-center gap-2 text-gray-400">
                    <Cpu className="w-4 h-4" />
                    <span className="capitalize">{model.model_type}</span>
                  </div>
                )}
                <div className="flex items-center gap-2 text-gray-500 text-xs">
                  <Calendar className="w-3 h-3" />
                  <span>{formatDate(model.last_updated, language)}</span>
                </div>
              </div>

              {/* Versionen Button */}
              <button
                onClick={() => handleShowVersions(model)}
                className={`w-full flex items-center justify-center gap-2 px-4 py-2.5 bg-gradient-to-r ${currentTheme.colors.gradient} rounded-lg text-white font-medium hover:opacity-90 transition-all`}
              >
                <GitBranch className="w-4 h-4" />
                {t('versionManager.modelCard.showVersionsButton')}
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Versions Modal */}
      {showVersionsModal && selectedModel && (
        <VersionsModal
          model={selectedModel}
          versions={modelVersions}
          onClose={handleCloseVersions}
          onDelete={handleDeleteVersion}
          onRename={handleRenameVersion}
          onExport={handleExportVersion}
          onUploadHf={handleUploadHuggingFace}
          onRefresh={handleRefreshVersions}
          gradient={currentTheme.colors.gradient}
          primaryColor={currentTheme.colors.primary}
        />
      )}
    </div>
  );
}
