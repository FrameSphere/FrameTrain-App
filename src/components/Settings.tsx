import { useState, useEffect, useRef, useCallback } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { User, Key, Shield, Bell, Palette, Info, ExternalLink, LogOut, AlertCircle, CheckCircle, Check, Download, BookOpen, Loader2, Zap, MessageCircle, Send, ChevronDown, Plus, RefreshCw, Star, AlertTriangle, Inbox, Edit, Wrench, FileText, Lightbulb, MailX, Brain, Monitor, Cable, Pencil, Globe, Sparkles, X, Flame, Leaf, Scale, Save, RotateCcw, ShieldCheck, XCircle, Upload, Trash2, Infinity as InfinityIcon } from 'lucide-react';
import { useTheme, ThemeId } from '../contexts/ThemeContext';
import { useLanguage, translate, LANGUAGE_META, type Language } from '../contexts/LanguageContext';
import ThemePicker from './ui/ThemePicker';
import BrandMark from './ui/BrandMark';
import { useEscapeKey } from '../hooks/useEscapeKey';
import { useAISettings, type AIProvider, type TokenBudget, TOKEN_BUDGET_CONFIG } from '../contexts/AISettingsContext';
import { usePageContext } from '../contexts/PageContext';
import { buildPageContext, kv } from '../ai/coachContext';
import { HF_ENCODER_SUPPORTED_MODEL_TYPES } from '../plugins/hf-encoder/detect';
import { PLUGINS } from '../plugins/registry';
import { getVersion } from '@tauri-apps/api/app';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import { PROVIDER_META } from '../ai/providerMeta';
import { testAIConnection } from '../ai/aiClient';
import { getStoredAuthorName, saveAuthorName, fetchCommunityName } from './OpenLibraryModal';
import { dateLocale } from '../utils/dateLocale';
import QuickAccessSettings, { Toggle } from './hosting/QuickAccessSettings';
import AIConnectionsSettings from './settings/AIConnectionsSettings';
import { isAutoErrorReportingEnabled } from '../utils/errorReport';
import { changeDiagnosticsConsent } from '../utils/diagnosticsConsent';
import ThirdPartyNotices from './ThirdPartyNotices';
import { takeRequestedSettingsTab } from '../ui/navigationEvents';

interface UserData {
  apiKey: string;
  /** Browser-Login: Geraeteschluessel, wird nicht angezeigt */
  deviceKey?: boolean;
  userId: string;
  email: string;
}

// Support-related types
interface SupportMessage {
  id: number;
  sender: 'user' | 'admin';
  message: string;
  created_at: string;
}



interface SupportTicket {
  id: number;
  subject: string;
  status: 'open' | 'in_progress' | 'resolved' | 'closed';
  created_at: string;
  updated_at: string;
}

interface InstallProgress {
  plugin_id: string;
  status: string;
  message: string;
  progress?: number;
}

interface SettingsProps {
  userData: UserData;
  onLogout: () => void;
}

type SettingsTab = 'account' | 'appearance' | 'language' | 'notifications' | 'updates' | 'docs' | 'support' | 'ai-assistant' | 'about' | 'system' | 'quick' | 'ai-connections';

// Schluesselbund-Konto fuer den HuggingFace-Token — identisch im Versionen-Export.
// Logischer Name; das Backend legt den Token im Konto des angemeldeten Nutzers ab.
const HF_TOKEN_ACCOUNT = 'hf_token';

const STATUS_COLOR: Record<string, string> = {
  open: 'text-blue-400 bg-blue-500/10 border-blue-500/20',
  in_progress: 'text-yellow-400 bg-yellow-500/10 border-yellow-500/20',
  resolved: 'text-green-400 bg-green-500/10 border-green-500/20',
  closed: 'text-gray-400 bg-gray-500/10 border-gray-500/20',
};

// PROVIDER_META ist zentral definiert in src/ai/providerMeta.ts

import {
  MANAGER_API, readStoredTickets, submitSupportTicket, syncSupportTickets, type StoredTicket,
} from '../utils/supportTicket';
import ModalPortal from './ui/ModalPortal';
import { pluginName } from '../plugins/pluginText';
import BrokenPackageNotice from './BrokenPackageNotice';
import type { BrokenPackage } from './usePackageInstall';

// Support hook – persists ticket list in localStorage
function useStoredTickets(userId: string) {
  // Das Ablegen uebernimmt submitSupportTicket selbst; hier wird nur gelesen.
  const getAll = useCallback((): StoredTicket[] => readStoredTickets(userId), [userId]);
  return { getAll };
}

// ── Duplicate Community Name Error Modal ──────────────────────────────────

function CommunityNameErrorModal({ name, onClose }: { name: string; onClose: () => void }) {
  const { t } = useLanguage();
  useEscapeKey(onClose);
  return (
    <ModalPortal><div className="fixed inset-0 bg-black/50 flex items-center justify-center z-50 p-4">
      <div className="bg-white/10 backdrop-blur-sm rounded-2xl border border-red-500/20 max-w-sm w-full p-6 space-y-4">
        <div className="flex items-center gap-3">
          <div className="w-12 h-12 rounded-full bg-red-500/20 border border-red-500/30 flex items-center justify-center">
            <AlertTriangle className="w-6 h-6 text-red-400" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-white">{t('settings.account.duplicateName.title')}</h3>
            <p className="text-sm text-gray-400 mt-1">{t('settings.account.duplicateName.subtitle')}</p>
          </div>
        </div>
        
        <div className="bg-red-500/8 border border-red-500/20 rounded-lg p-3">
          <p className="text-sm text-red-200">
            {t('settings.account.duplicateName.message').replace('{name}', name)}
          </p>
        </div>

        <div className="bg-violet-500/8 border border-violet-500/20 rounded-lg p-3">
          <p className="text-xs text-violet-200">
            <span className="inline-flex items-center gap-2">
              <Lightbulb className="w-3.5 h-3.5" />
              <span>{t('settings.account.duplicateName.tip')}</span>
            </span>
          </p>
        </div>

        <button
          onClick={onClose}
          className="w-full py-2.5 rounded-lg bg-violet-500/20 hover:bg-violet-500/30 border border-violet-500/30 text-violet-300 font-medium transition-all"
        >
          {t('settings.account.duplicateName.retry')}
        </button>
      </div>
    </div></ModalPortal>
  );
}

// Zuletzt offener Reiter: nach einem Abstecher (z. B. Theme auf der Startseite
// ansehen) oeffneten die Einstellungen sonst wieder bei "Konto".
let lastSettingsTab: SettingsTab = 'account';

type NotifyKey = 'trainingComplete' | 'errors' | 'updates';
const NOTIFY_PREFS_KEY = 'ft_notify_prefs';
function loadNotifyPrefs(): Record<NotifyKey, boolean> {
  const defaults = { trainingComplete: true, errors: true, updates: true };
  try { return { ...defaults, ...JSON.parse(localStorage.getItem(NOTIFY_PREFS_KEY) || '{}') }; } catch { return defaults; }
}

export default function Settings({ userData, onLogout }: SettingsProps) {
  const [activeTab, setActiveTabState] = useState<SettingsTab>(() => (takeRequestedSettingsTab() as SettingsTab | null) ?? lastSettingsTab);
  const setActiveTab = (tab: SettingsTab) => { lastSettingsTab = tab; setActiveTabState(tab); };
  const [showApiKey, setShowApiKey] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  // Neuer Reiter beginnt oben — sonst oeffnete "Darstellung" nach einem langen
  // "Konto" ganz unten bei den Day-Themes.
  useEffect(() => {
    rootRef.current?.closest('main')?.scrollTo({ top: 0 });
  }, [activeTab]);
  const [notifyPrefs, setNotifyPrefs] = useState<Record<NotifyKey, boolean>>(loadNotifyPrefs);
  const setNotifyPref = (key: NotifyKey, on: boolean) => {
    setNotifyPrefs(prev => {
      const next = { ...prev, [key]: on };
      try { localStorage.setItem(NOTIFY_PREFS_KEY, JSON.stringify(next)); } catch { /* nur Komfort */ }
      return next;
    });
  };
  const [showLicenses, setShowLicenses] = useState(false);
  const [autoReporting, setAutoReporting] = useState(isAutoErrorReportingEnabled);
  const toggleAutoReporting = (on: boolean) => {
    setAutoReporting(on);
    void changeDiagnosticsConsent(userData.apiKey, on).then(synced => {
      if (!synced) setNotification({ type: 'error', message: t('settings.privacy.syncFailed') });
    });
  };
  const [notification, setNotification] = useState<{type: 'success' | 'error', message: string} | null>(null);
  const { currentTheme, setTheme, themes: allThemes } = useTheme();
  const { language, setLanguage, t } = useLanguage();
  // Status helpers for Support tickets
  const STATUS_LABEL: Record<string, string> = {
    open: t('settings.support.statusOpen'),
    in_progress: t('settings.support.statusInProgress'),
    resolved: t('settings.support.statusResolved'),
    closed: t('settings.support.statusClosed'),
  };
  const {
    draft: aiSettings,
    updateDraft: updateAISettings,
    isDirty: aiDirty,
    saveSettings: saveAISettings,
    discardDraft: discardAIDraft,
    keyLoading: aiKeyLoading,
    keychainAvailable: aiKeychainAvailable,
    providersWithKey,
    ensureProviderKeysLoaded,
  } = useAISettings();

  // Erst hier nachsehen, fuer welche Anbieter ein Key hinterlegt ist — beim
  // App-Start koennte ein Schluesselbund-Dialog vor einer noch leeren App
  // stehen, ohne dass der Nutzer weiss, warum.
  useEffect(() => {
    if (activeTab === 'ai-assistant') ensureProviderKeysLoaded();
  }, [activeTab, ensureProviderKeysLoaded]);

  // Nur nachsehen, OB ein HuggingFace-Token hinterlegt ist. Das Auslesen
  // loeste beim Oeffnen der Einstellungen (Konto ist der erste Tab) den
  // macOS-Passwortdialog aus, weil sich die Signatur mit jedem Release aendert.
  // Gelesen wird der Token erst beim Hochladen einer Version.
  useEffect(() => {
    if (activeTab !== 'account') return;
    let cancelled = false;
    (async () => {
      try {
        const exists = await invoke<boolean>('secret_exists', { key: HF_TOKEN_ACCOUNT });
        if (cancelled) return;
        setHfTokenStored(exists);
      } catch {
        if (!cancelled) setHfTokenStored(false);
      }
    })();
    return () => { cancelled = true; };
  }, [activeTab]);

  const handleSaveHfToken = async () => {
    const token = hfTokenInput.trim();
    // Das Feld zeigt den gespeicherten Token nicht mehr; leer heisst hier
    // "nichts geaendert", entfernt wird ueber den eigenen Knopf.
    if (!token) return;
    setSavingHfToken(true);
    setHfTokenSaved(false);
    try {
      await invoke('secret_set', { key: HF_TOKEN_ACCOUNT, value: token });
      setHfTokenStored(true);
      setHfTokenInput('');
      setHfTokenSaved(true);
      setNotification({ type: 'success', message: t('settings.account.huggingface.saved') });
    } catch (e) {
      setNotification({ type: 'error', message: String(e) });
    } finally {
      setSavingHfToken(false);
    }
  };

  const handleDeleteHfToken = async () => {
    setSavingHfToken(true);
    try {
      await invoke('secret_delete', { key: HF_TOKEN_ACCOUNT });
      setHfTokenInput('');
      setHfTokenStored(false);
      setHfTokenSaved(false);
      setNotification({ type: 'success', message: t('settings.account.huggingface.removed') });
    } catch (e) {
      setNotification({ type: 'error', message: String(e) });
    } finally {
      setSavingHfToken(false);
    }
  };

  const [aiSaving, setAiSaving] = useState(false);
  const [aiTesting, setAiTesting] = useState(false);
  const [aiTestMsg, setAiTestMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const handleAISave = async () => {
    setAiSaving(true);
    try {
      await saveAISettings();
      setNotification({ type: 'success', message: t('settings.ai.saved') });
      setTimeout(() => setNotification(null), 2500);
    } finally {
      setAiSaving(false);
    }
  };

  const handleAITest = async () => {
    setAiTesting(true);
    setAiTestMsg(null);
    try {
      await testAIConnection(aiSettings);
      setAiTestMsg({ ok: true, text: t('settings.ai.testOk') });
    } catch (e) {
      setAiTestMsg({ ok: false, text: t('settings.ai.testFailed', { error: e instanceof Error ? e.message : String(e) }) });
    } finally {
      setAiTesting(false);
    }
  };
  const { setCurrentPageContent } = usePageContext();
  const [appVersion, setAppVersion] = useState<string>('Loading...');
  const [latestVersion, setLatestVersion] = useState<string | null>(null);
  const [updateStatus, setUpdateStatus] = useState<'checking' | 'up-to-date' | 'update-available' | 'error'>('checking');
  const [checkingUpdates, setCheckingUpdates] = useState(false);
  // Community-Name
  const [communityName, setCommunityName]         = useState(() => getStoredAuthorName(userData.userId) || '');
  const [communityNameInput, setCommunityNameInput] = useState(() => getStoredAuthorName(userData.userId) || '');
  // Der Name kann auf einem anderen Geraet oder beim Library-Upload gesetzt
  // worden sein; dann stand er hier leer, obwohl der Upload ihn zeigte.
  useEffect(() => {
    let cancelled = false;
    void fetchCommunityName(userData.userId).then(name => {
      if (cancelled || !name) return;
      setCommunityName(prev => prev || name);
      setCommunityNameInput(prev => prev || name);
    });
    return () => { cancelled = true; };
  }, [userData.userId]);
  const [editingCommunity, setEditingCommunity]   = useState(false);
  const [communitySaved, setCommunitySaved]       = useState(false);
  const [savingCommunity, setSavingCommunity]     = useState(false);
  const [duplicateNameError, setDuplicateNameError] = useState<string | null>(null);

  // HuggingFace-Token — liegt im OS-Schluesselbund (secret_*), nicht im localStorage
  const [hfTokenInput, setHfTokenInput]   = useState('');
  const [hfTokenStored, setHfTokenStored] = useState(false);
  const [showHfToken, setShowHfToken]     = useState(false);
  const [savingHfToken, setSavingHfToken] = useState(false);
  const [hfTokenSaved, setHfTokenSaved]   = useState(false);

  // Support state
  const [supportOpen, setSupportOpen] = useState(false);
  const [supportView, setSupportView] = useState<'list' | 'new' | 'thread'>('list');
  const [storedTickets, setStoredTickets] = useState<StoredTicket[]>([]);
  const [activeTicket, setActiveTicket] = useState<StoredTicket | null>(null);
  const [ticketInfo, setTicketInfo] = useState<SupportTicket | null>(null);
  const [messages, setMessages] = useState<SupportMessage[]>([]);
  const [threadLoading, setThreadLoading] = useState(false);
  const [newSubject, setNewSubject] = useState('');
  const [newMessage, setNewMessage] = useState('');
  const [replyText, setReplyText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [sendingReply, setSendingReply] = useState(false);
  const [supportBadge, setSupportBadge] = useState(0);
  const [showApiKeyField, setShowApiKeyField] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // System check state
  const [systemDeps, setSystemDeps] = useState<{package: string; installed: boolean; version?: string}[] | null>(null);
  const [systemReqs, setSystemReqs] = useState<{python_installed: boolean; python_version: string; torch_installed: boolean; torch_version: string; transformers_installed: boolean; transformers_version: string; cuda_available: boolean; mps_available: boolean; peft_installed: boolean; peft_version: string; ready: boolean} | null>(null);
  const [systemLoading, setSystemLoading] = useState(false);
  const [preventSleepActive, setPreventSleepActive] = useState(false);
  const [systemInstalling, setSystemInstalling] = useState(false);
  const [systemInstallProgress, setSystemInstallProgress] = useState<Map<string, InstallProgress>>(new Map());
  const [systemInstallError, setSystemInstallError] = useState<string>('');
  // Paketgruppen (HF-Stack, YOLO, LLM, Generativ) und das Python der App
  const [pluginGroups, setPluginGroups] = useState<{ id: string; name: string; description: string; is_installed: boolean; required_packages: string[] }[] | null>(null);
  const [brokenPkg, setBrokenPkg] = useState<BrokenPackage | null>(null);
  const [pythonInfo, setPythonInfo] = useState<{ path?: string | null; version?: string | null; supported: boolean; install_hint: string } | null>(null);

  const { getAll } = useStoredTickets(userData.userId);

  // silent: Hintergrund-Aktualisierung. Sie darf die Knoepfe nicht sperren —
  // eine Pruefung dauert einige Sekunden, bei 10-Sekunden-Takt waren
  // "Fehlende installieren" und die Gruppen-Knoepfe sonst fast immer grau.
  const systemRefreshRef = useRef(false);
  const loadSystemInfo = useCallback(async (silent = false) => {
    if (systemRefreshRef.current) return;
    systemRefreshRef.current = true;
    if (!silent) setSystemLoading(true);
    try {
      const [deps, reqs, sleep] = await Promise.all([
        invoke<{ package: string; installed: boolean; version?: string }[]>('check_dependency_status'),
        invoke<{ python_installed: boolean; python_version: string; torch_installed: boolean; torch_version: string; transformers_installed: boolean; transformers_version: string; cuda_available: boolean; mps_available: boolean; peft_installed: boolean; peft_version: string; ready: boolean }>('check_training_requirements'),
        invoke<boolean>('get_prevent_sleep_status'),
      ]);
      setSystemDeps(deps);
      setSystemReqs(reqs);
      invoke<BrokenPackage | null>('get_broken_python_package').then(setBrokenPkg).catch(() => setBrokenPkg(null));
      setPreventSleepActive(sleep);
      // Gruppen und Python-Pfad getrennt: ein Fehler hier soll die Paketliste nicht verdecken.
      invoke<typeof pluginGroups>('get_available_plugins').then(setPluginGroups).catch(() => setPluginGroups(null));
      invoke<NonNullable<typeof pythonInfo>>('get_python_info').then(setPythonInfo).catch(() => setPythonInfo(null));
    } catch {
      // ignore
    } finally {
      systemRefreshRef.current = false;
      if (!silent) setSystemLoading(false);
    }
  }, []);

  const installMissingDeps = useCallback(async (groups: string[] = []) => {
    setSystemInstallError('');
    setSystemInstallProgress(new Map());
    setSystemInstalling(true);
    try {
      await invoke('install_plugins', { pluginIds: groups });
    } catch (e) {
      setSystemInstallError(String(e));
      setSystemInstalling(false);
    }
  }, []);

  useEffect(() => {
    loadAppVersion();
  }, []);

  // Page context for AI coach
  useEffect(() => {
    const providerInfo = PROVIDER_META[aiSettings.provider];
    const tabs: Record<string, string> = {
      account:      'Account (E-Mail, API-Key, Passwort, Abmelden)',
      appearance:   'Erscheinungsbild (Farbthemen für die App)',
      notifications: 'Benachrichtigungen',
      updates:      'Updates (Versionsinformationen, Update-Prüfung)',
      docs:         'Dokumentation (Anleitungen, Tipps)',
      support:      'Support (Tickets erstellen, mit Team kommunizieren)',
      'ai-assistant': 'KI-Assistent (Provider, API-Key, Modell konfigurieren)',
      about:        'Informationen (Über FrameTrain)',
      system:       'System (Training-Pakete, Hardware, Anti-Sleep)',
      'ai-connections': 'KI-Verbindungen (FrameTrain per MCP aus Claude, Cursor, ChatGPT steuern)',
    };
    setCurrentPageContent(buildPageContext({
      pageId: 'settings',
      // Der Titel landet im Kontext-Chip des Coaches. Fest verdrahtet stand
      // dort doppelt „Einstellungen (Settings)“ — jetzt in der UI-Sprache.
      title: t('settings.title'),
      purpose: 'Konfiguration der App: KI-Provider (dieser Coach), Erscheinungsbild, Account, Support, Updates, System.',
      state: [
        kv('Aktiver Tab', tabs[activeTab] || activeTab),
        kv('KI-Assistent', aiSettings.enabled ? 'aktiviert' : 'deaktiviert'),
        kv('Anbieter', `${providerInfo.label} (${aiSettings.provider})`),
        providerInfo.needsKey
          ? kv('API-Key', aiSettings.apiKey ? 'eingetragen' : `FEHLT! (${providerInfo.keyHint})`)
          : kv('API-Key', `nicht ben\u00f6tigt (${providerInfo.keyHint})`),
        kv('Modell', aiSettings.selectedModel || providerInfo.models[0]),
        aiSettings.provider === 'ollama' ? kv('Ollama-Modell', aiSettings.ollamaModel || 'llama3.2') : '',
        kv('App-Version', appVersion),
        updateStatus === 'update-available' ? kv('Update', `verf\u00fcgbar: ${latestVersion}`)
          : updateStatus === 'up-to-date' ? kv('Update', 'App ist aktuell') : '',
        kv('E-Mail', userData.email || 'nicht gesetzt'),
      ],
      actions: [
        'KI-Assistent aktivieren/deaktivieren (Toggle im KI-Assistent-Tab)',
        'Anbieter wechseln: KI-Assistent-Tab > Anbieter ausw\u00e4hlen',
        'API-Key eintragen: KI-Assistent-Tab > API-Key Feld',
        'Farbthema \u00e4ndern: Erscheinungsbild-Tab',
        'Support-Ticket erstellen: Support-Tab',
        'Abmelden: Account-Tab > Abmelden-Button',
      ],
      sections: [
        { heading: 'VERF\u00dcGBARE TABS', lines: Object.values(tabs) },
        {
          heading: 'ANBIETER-VERGLEICH',
          lines: [
            'Anthropic (Claude): bezahlt, bestes Modell, sk-ant-\u2026 Key',
            'OpenAI (GPT-4o): bezahlt, sehr gut, sk-\u2026 Key',
            'Groq: KOSTENLOS, schnell, gsk_\u2026 Key von console.groq.com',
            'Ollama: KOSTENLOS, lokal, kein Key \u2014 ollama.com installieren',
          ],
        },
      ],
    }), 'settings');
  }, [activeTab, aiSettings, appVersion, updateStatus, latestVersion, userData, setCurrentPageContent]);

  // Check for unread admin replies
  useEffect(() => {
    async function checkBadge() {
      // Tickets von Website-Chat und Dashboard ueber das Konto holen
      await syncSupportTickets(userData.userId, userData.apiKey);
      const tickets = getAll();
      if (!tickets.length) return;
      let unread = 0;
      for (const t of tickets) {
        const lastSeenKey = `ft_ticket_seen_${t.ticket_id}`;
        const lastSeen = parseInt(localStorage.getItem(lastSeenKey) || '0', 10);
        try {
          const res = await fetch(`${MANAGER_API}/api/support/${t.ticket_id}/thread?token=${t.user_token}`);
          if (!res.ok) continue;
          const data = await res.json();
          const msgs: SupportMessage[] = data.messages || [];
          const adminMsgs = msgs.filter((m: SupportMessage) => m.sender === 'admin');
          if (adminMsgs.length > 0) {
            const lastAdmin = new Date(adminMsgs[adminMsgs.length - 1].created_at).getTime();
            if (lastAdmin > lastSeen) unread++;
          }
        } catch {
          /* ignore */
        }
      }
      setSupportBadge(unread);
    }
    checkBadge();
  }, [supportOpen, getAll, userData.userId, userData.apiKey]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Load stored tickets when support tab opens
  useEffect(() => {
    if (activeTab === 'support' && supportOpen) {
      setStoredTickets(getAll());
      // Danach mit dem Konto abgleichen und die Liste auffrischen
      let cancelled = false;
      void syncSupportTickets(userData.userId, userData.apiKey).then(() => {
        if (!cancelled) setStoredTickets(getAll());
      });
      return () => { cancelled = true; };
    }
  }, [activeTab, supportOpen, getAll, userData.userId, userData.apiKey]);

  useEffect(() => {
    if (activeTab === 'system') {
      loadSystemInfo();
    }
  }, [activeTab, loadSystemInfo]);

  // Anti-Sleep Status aktuell halten (z.B. wenn Training startet während System-Tab offen ist)
  useEffect(() => {
    if (activeTab !== 'system') return;
    const id = setInterval(() => {
      invoke<boolean>('get_prevent_sleep_status')
        .then(setPreventSleepActive)
        .catch(() => {});
    }, 1500);
    return () => clearInterval(id);
  }, [activeTab]);

  // Dependencies/Requirements im System-Tab automatisch aktualisieren (ohne manuelles "Neu prüfen")
  useEffect(() => {
    if (activeTab !== 'system') return;
    const id = setInterval(() => {
      if (systemLoading || systemInstalling) return;
      void loadSystemInfo(true);
    }, 15000);
    return () => clearInterval(id);
  }, [activeTab, loadSystemInfo, systemInstalling, systemLoading]);

  // Support-Tab: Immer ausgeklappt halten wenn auf Support-Sektion
  useEffect(() => {
    if (activeTab === 'support') {
      setSupportOpen(true);
    }
  }, [activeTab]);

  useEffect(() => {
    if (!systemInstalling) return;

    let unlistenProgress: (() => void) | undefined;
    let unlistenComplete: (() => void) | undefined;

    (async () => {
      unlistenProgress = await listen<InstallProgress>('plugin-install-progress', (event) => {
        const progress = event.payload;
        setSystemInstallProgress(prev => new Map(prev).set(progress.plugin_id, progress));
        if (progress.status === 'failed') {
          setSystemInstallError(progress.message || t('settings.system.installFailed'));
          setSystemInstalling(false);
        }
      });

      unlistenComplete = await listen('plugin-install-complete', async () => {
        setSystemInstalling(false);
        setNotification({ type: 'success', message: t('settings.system.depsInstalled') });
        setTimeout(() => setNotification(null), 3000);
        await loadSystemInfo();
      });
    })();

    return () => {
      unlistenProgress?.();
      unlistenComplete?.();
    };
  }, [systemInstalling, loadSystemInfo]);

  const loadAppVersion = async () => {
    try {
      const version = await getVersion();
      setAppVersion(version);
      checkForUpdates(version);
    } catch (error) {
      console.error('Failed to load app version:', error);
      setAppVersion('Unknown');
    }
  };

  const checkForUpdates = async (currentVersion: string) => {
    setCheckingUpdates(true);
    setUpdateStatus('checking');
    
    try {
      let version: string = '';

      // Methode 1: GitHub API
      try {
        const response = await fetch(
          'https://api.github.com/repos/FrameSphere/FrameTrain-Releases/releases/latest',
          { headers: { 'Accept': 'application/json' }, cache: 'no-store' }
        );

        if (response.ok) {
          const data = await response.json();
          version = (data.tag_name as string)?.replace(/^v/, '') ?? '';
        }
      } catch (err) {
        console.warn('GitHub API failed:', err);
      }

      // Methode 2: Fallback zu latest.json
      if (!version) {
        try {
          const response = await fetch(
            'https://github.com/FrameSphere/FrameTrain-Releases/releases/latest/download/latest.json',
            { headers: { 'Accept': 'application/json' }, cache: 'no-store' }
          );

          if (response.ok) {
            const data = await response.json();
            version = (data.version as string)?.replace(/^v/, '') ?? '';
          }
        } catch (err) {
          console.warn('latest.json failed:', err);
        }
      }

      if (!version) {
        setUpdateStatus('error');
        setLatestVersion(null);
      } else {
        setLatestVersion(version);
        if (compareVersions(version, currentVersion) > 0) {
          setUpdateStatus('update-available');
        } else {
          setUpdateStatus('up-to-date');
        }
      }
    } catch (error) {
      console.error('Error checking updates:', error);
      setUpdateStatus('error');
    } finally {
      setCheckingUpdates(false);
    }
  };

  const compareVersions = (v1: string, v2: string): number => {
    const parts1 = v1.split('.').map(Number);
    const parts2 = v2.split('.').map(Number);
    for (let i = 0; i < Math.max(parts1.length, parts2.length); i++) {
      const p1 = parts1[i] || 0;
      const p2 = parts2[i] || 0;
      if (p1 > p2) return 1;
      if (p1 < p2) return -1;
    }
    return 0;
  };

  const handleCheckUpdates = () => {
    checkForUpdates(appVersion);
  };

  const handleOpenGitHub = () => {
    openUrl('https://github.com/FrameSphere/FrameTrain-Releases/releases/latest').catch(() => {
      window.open('https://github.com/FrameSphere/FrameTrain-Releases/releases/latest', '_blank');
    });
  };

  // Support API functions
  const submitTicket = async () => {
    if (!newSubject.trim() || !newMessage.trim()) {
      setNotification({ type: 'error', message: t('settings.support.fillRequired') });
      return;
    }
    setSubmitting(true);
    try {
      const stored = await submitSupportTicket({
        userId: userData.userId,
        email: userData.email,
        subject: newSubject.trim(),
        message: newMessage.trim(),
      });
      void syncSupportTickets(userData.userId, userData.apiKey);
      setStoredTickets(getAll());
      setNewSubject('');
      setNewMessage('');
      openThread(stored);
      setNotification({ type: 'success', message: t('settings.support.submitSuccess') });
      setTimeout(() => setNotification(null), 3000);
    } catch {
      setNotification({ type: 'error', message: t('settings.support.submitError') });
    } finally {
      setSubmitting(false);
    }
  };

  const openThread = async (stored: StoredTicket) => {
    setActiveTicket(stored);
    setSupportView('thread');
    setThreadLoading(true);
    try {
      const res = await fetch(`${MANAGER_API}/api/support/${stored.ticket_id}/thread?token=${stored.user_token}`);
      if (!res.ok) throw new Error();
      const data = await res.json();
      setTicketInfo(data.ticket);
      setMessages(data.messages);
    } catch {
      setTicketInfo(null);
      setMessages([]);
    } finally {
      setThreadLoading(false);
    }
  };

  const sendReply = async () => {
    if (!replyText.trim() || !activeTicket) return;
    setSendingReply(true);
    const text = replyText.trim();
    setReplyText('');
    try {
      const res = await fetch(`${MANAGER_API}/api/support/${activeTicket.ticket_id}/reply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ token: activeTicket.user_token, message: text }),
      });
      if (!res.ok) throw new Error();
      setMessages(prev => [...prev, { id: Date.now(), sender: 'user', message: text, created_at: new Date().toISOString() }]);
      if (ticketInfo) setTicketInfo({ ...ticketInfo, status: 'in_progress' });
    } catch {
      setNotification({ type: 'error', message: t('settings.support.sendFailed') });
      setReplyText(text);
    } finally {
      setSendingReply(false);
    }
  };

  const tabs = [
    { id: 'account'      as SettingsTab, label: t('settings.tabs.account'),              icon: User },
    { id: 'appearance'   as SettingsTab, label: t('settings.tabs.appearance'),         icon: Palette },
    { id: 'language'     as SettingsTab, label: t('settings.tabs.language'),             icon: Globe },
    { id: 'notifications'as SettingsTab, label: t('settings.tabs.notifications'),  icon: Bell },
    { id: 'ai-assistant' as SettingsTab, label: t('settings.tabs.aiAssistant'),        icon: Brain },
    { id: 'quick'        as SettingsTab, label: t('settings.tabs.quick'),              icon: Zap },
    { id: 'ai-connections' as SettingsTab, label: t('settings.tabs.aiConnections'),    icon: Cable },
    { id: 'system'       as SettingsTab, label: t('settings.tabs.system'),              icon: Monitor },
    { id: 'updates'      as SettingsTab, label: t('settings.tabs.updates'),             icon: Download },
    { id: 'docs'         as SettingsTab, label: t('settings.tabs.docs'),       icon: BookOpen },
    { id: 'support'      as SettingsTab, label: t('settings.tabs.support'),             icon: MessageCircle },
    { id: 'about'        as SettingsTab, label: t('settings.tabs.about'),               icon: Info },
  ];

  const copyToClipboard = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setNotification({ type: 'success', message: t('settings.account.copied') });
      setTimeout(() => setNotification(null), 3000);
    } catch (error) {
      setNotification({ type: 'error', message: t('settings.account.copyFailed') });
      setTimeout(() => setNotification(null), 3000);
    }
  };

  const renderAccountTab = () => (
    <div className="space-y-6">
      {/* User Info Card */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.account.title')}</h3>
        
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-400 mb-1">{t('settings.account.email')}</label>
            <div className="px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white">
              {userData.email}
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-400 mb-1">{t('settings.account.userId')}</label>
            <div className="flex items-center space-x-2">
              <div className="flex-1 px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white font-mono text-sm truncate">
                {userData.userId}
              </div>
              <button
                onClick={() => copyToClipboard(userData.userId)}
                className="px-4 py-2 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
              >
                {t('settings.account.copy')}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* API-Key; ein Geraeteschluessel bleibt unsichtbar */}
      {userData.deviceKey ? (
        <div className="bg-white/5 rounded-xl p-6 border border-white/10">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-lg font-semibold text-white">{t('settings.account.device.title')}</h3>
            <Monitor className="w-5 h-5 text-purple-400" />
          </div>
          <p className="text-sm text-gray-400 mb-4">{t('settings.account.device.text')}</p>
          <a
            href="https://frame-train.com/dashboard"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-4 py-2 bg-white/5 hover:bg-white/10 text-white text-sm rounded-lg transition-colors border border-white/10"
          >
            {t('settings.account.device.manage')}
            <ExternalLink className="w-4 h-4 text-gray-400" />
          </a>
        </div>
      ) : (
        <div className="bg-white/5 rounded-xl p-6 border border-white/10">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-lg font-semibold text-white">{t('settings.account.apiKeySection.title')}</h3>
            <Key className="w-5 h-5 text-purple-400" />
          </div>
        
          <div className="space-y-4">
            <div>
              <label className="block text-sm font-medium text-gray-400 mb-1">{t('settings.account.apiKeySection.label')}</label>
              <div className="flex items-center space-x-2">
                <div className="flex-1 px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white font-mono text-sm">
                  {showApiKey ? userData.apiKey : '••••••••••••••••••••'}
                </div>
                <button
                  onClick={() => setShowApiKey(!showApiKey)}
                  className="px-4 py-2 bg-white/5 hover:bg-white/10 text-white rounded-lg transition-colors border border-white/10"
                >
                  {showApiKey ? t('settings.account.apiKeySection.hide') : t('settings.account.apiKeySection.show')}
                </button>
                <button
                  onClick={() => copyToClipboard(userData.apiKey)}
                  className="px-4 py-2 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
                >
                  {t('settings.account.copy')}
                </button>
              </div>
            </div>

            <div className="flex items-start space-x-2 p-3 bg-yellow-500/10 border border-yellow-500/20 rounded-lg">
              <Shield className="w-5 h-5 text-yellow-400 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-yellow-300">
                {t('settings.account.apiKeySection.warning')}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* HuggingFace Token Card */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <Upload className="w-5 h-5 text-yellow-400" />
            <h3 className="text-lg font-semibold text-white">{t('settings.account.huggingface.title')}</h3>
          </div>
          {hfTokenStored && (
            <span className="flex items-center gap-1 px-2 py-0.5 bg-emerald-500/15 text-emerald-300 text-xs rounded-full">
              <CheckCircle className="w-3 h-3" /> {t('settings.account.huggingface.connected')}
            </span>
          )}
        </div>
        <p className="text-sm text-gray-400 mb-4">{t('settings.account.huggingface.subtitle')}</p>

        {hfTokenSaved && (
          <div className="flex items-center gap-2 p-3 mb-3 bg-emerald-500/10 border border-emerald-500/20 rounded-lg">
            <CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0" />
            <p className="text-sm text-emerald-300">{t('settings.account.huggingface.saved')}</p>
          </div>
        )}

        <label className="block text-sm font-medium text-gray-400 mb-1">{t('settings.account.huggingface.label')}</label>
        <div className="flex items-center gap-2">
          <input
            type={showHfToken ? 'text' : 'password'}
            value={hfTokenInput}
            onChange={e => { setHfTokenInput(e.target.value); setHfTokenSaved(false); }}
            placeholder={hfTokenStored ? t('settings.account.huggingface.replacePlaceholder') : 'hf_...'}
            spellCheck={false}
            autoCapitalize="none"
            className="flex-1 px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white font-mono text-sm focus:outline-none focus:ring-2 focus:ring-yellow-500/40"
          />
          <button
            onClick={() => setShowHfToken(v => !v)}
            className="px-4 py-2 bg-white/5 hover:bg-white/10 text-white rounded-lg transition-colors border border-white/10"
          >
            {showHfToken ? t('settings.account.apiKeySection.hide') : t('settings.account.apiKeySection.show')}
          </button>
        </div>

        <div className="flex items-center gap-2 mt-3">
          <button
            onClick={handleSaveHfToken}
            disabled={savingHfToken || !hfTokenInput.trim()}
            className="flex items-center gap-2 px-4 py-2 bg-yellow-600 hover:bg-yellow-700 text-white rounded-lg transition-colors disabled:opacity-50"
          >
            {savingHfToken ? <Loader2 className="w-4 h-4 animate-spin" /> : <Save className="w-4 h-4" />}
            {t('settings.account.huggingface.save')}
          </button>
          {hfTokenStored && (
            <button
              onClick={handleDeleteHfToken}
              disabled={savingHfToken}
              className="flex items-center gap-2 px-4 py-2 bg-white/5 hover:bg-red-500/15 text-gray-300 hover:text-red-300 rounded-lg transition-colors border border-white/10 disabled:opacity-50"
            >
              <Trash2 className="w-4 h-4" />
              {t('settings.account.huggingface.remove')}
            </button>
          )}
          <a
            href="https://huggingface.co/settings/tokens"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1 px-3 py-2 text-yellow-400 hover:text-yellow-300 text-sm ml-auto"
          >
            {t('settings.account.huggingface.createToken')} <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        <div className="flex items-start space-x-2 p-3 mt-4 bg-white/5 border border-white/10 rounded-lg">
          <Shield className="w-5 h-5 text-gray-400 flex-shrink-0 mt-0.5" />
          <p className="text-sm text-gray-400">{t('settings.account.huggingface.hint')}</p>
        </div>
      </div>

      {/* Community Name Card */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <div className="flex items-center justify-between mb-1">
          <div className="flex items-center gap-2">
            <Globe className="w-5 h-5 text-violet-400" />
            <h3 className="text-lg font-semibold text-white">{t('settings.account.communityName.title')}</h3>
          </div>
          {communityName && !editingCommunity && (
            <button onClick={() => { setEditingCommunity(true); setCommunitySaved(false); }} className="p-2 rounded-lg hover:bg-white/5 text-gray-500 hover:text-violet-400 transition-colors">
              <Pencil className="w-4 h-4" />
            </button>
          )}
        </div>
        <p className="text-sm text-gray-400 mb-4">{t('settings.account.communityName.subtitle')}</p>

        {communitySaved && (
          <div className="flex items-center gap-2 p-3 mb-3 bg-emerald-500/10 border border-emerald-500/20 rounded-lg">
            <CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0" />
            <p className="text-sm text-emerald-300">{t('settings.account.communityName.savedMsg').replace('{name}', communityName)}</p>
          </div>
        )}

        {!communityName || editingCommunity ? (
          <div className="space-y-3">
            <div className="flex items-start gap-2 p-3 bg-violet-500/8 border border-violet-500/20 rounded-lg">
              <Globe className="w-4 h-4 text-violet-400 flex-shrink-0 mt-0.5" />
              <p className="text-sm text-violet-300">{!communityName ? t('settings.account.communityName.firstTime') : t('settings.account.communityName.change')}</p>
            </div>
            <div className="flex gap-2">
              <input
                value={communityNameInput}
                onChange={e => setCommunityNameInput(e.target.value.replace(/[^a-z0-9_\-. ]/gi, ''))}
                placeholder={t('settings.account.communityName.placeholder')}
                maxLength={40}
                className="flex-1 px-4 py-2.5 bg-white/5 border border-violet-500/30 rounded-lg text-white placeholder:text-gray-600 focus:outline-none focus:border-violet-500/60"
              />
              <button
                onClick={async () => {
                  if (!communityNameInput.trim() || savingCommunity) return;
                  
                  setSavingCommunity(true);
                  console.log('[Settings] Saving community name:', communityNameInput.trim());
                  
                  try {
                    // Prüfe auf Duplikate
                    try {
                      const res = await fetch(`https://frame-train.com/api/library/authors/${encodeURIComponent(communityNameInput.trim())}/exists`);
                      const data = await res.json();
                      if (data.exists && communityNameInput.trim() !== communityName) {
                        console.warn('[Settings] Community name already exists');
                        setDuplicateNameError(communityNameInput.trim());
                        setSavingCommunity(false);
                        return;
                      }
                    } catch (err) {
                      console.error('[Settings] Duplicate check failed:', err);
                    }
                    
                    // Update User.communityName in DB
                    const response = await fetch(`https://frame-train.com/api/user/community-name`, {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ 
                        userId: userData.userId, 
                        communityName: communityNameInput.trim() 
                      }),
                    });
                    
                    if (!response.ok) {
                      const error = await response.json();
                      console.error('[Settings] PATCH failed:', error);
                      alert(t('settings.account.communityName.saveError').replace('{error}', error.error));
                      setSavingCommunity(false);
                      return;
                    }
                    
                    const result = await response.json();
                    console.log('[Settings] PATCH succeeded:', result);
                    
                    // Speichere auch lokal
                    saveAuthorName(userData.userId, communityNameInput);
                    setCommunityName(communityNameInput.trim());
                    setEditingCommunity(false);
                    setCommunitySaved(true);
                    
                    // Show success message für 3 Sekunden
                    setTimeout(() => setCommunitySaved(false), 3000);
                  } catch (err) {
                    console.error('[Settings] Error saving community name:', err);
                    alert(t('settings.account.communityName.saveError').replace('{error}', String(err)));
                  } finally {
                    setSavingCommunity(false);
                  }
                }}
                disabled={!communityNameInput.trim() || savingCommunity}
                className="px-4 py-2.5 bg-violet-600 hover:bg-violet-700 disabled:opacity-40 text-white rounded-lg transition-colors flex items-center gap-1.5 text-sm"
              >
                {savingCommunity ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" /> {t('settings.account.communityName.saving')}
                  </>
                ) : (
                  <>
                    <Check className="w-4 h-4" /> {t('settings.account.communityName.save')}
                  </>
                )}
              </button>
              {editingCommunity && (
                <button
                  onClick={() => { setEditingCommunity(false); setCommunityNameInput(communityName); }}
                  className="px-3 py-2.5 bg-white/5 hover:bg-white/10 border border-white/10 text-gray-400 rounded-lg transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>
            <p className="text-[11px] text-gray-600">{t('settings.account.communityName.hint')}</p>
          </div>
        ) : (
          <div className="flex items-center gap-3 px-4 py-3 bg-white/5 border border-white/10 rounded-lg">
            <div className="w-8 h-8 rounded-full bg-violet-500/20 border border-violet-500/30 flex items-center justify-center">
              <User className="w-4 h-4 text-violet-300" />
            </div>
            <div>
              <p className="text-white font-medium">@{communityName}</p>
              <p className="text-gray-500 text-xs">{t('settings.account.communityName.publicLabel')}</p>
            </div>
          </div>
        )}
      </div>

      {/* Account Management */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.account.management.title')}</h3>
        
        <div className="space-y-3">
          <a
            href="https://frame-train.com/dashboard"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.account.management.openDashboard')}</span>
            <ExternalLink className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </a>

          <a
            href="https://frame-train.com/dashboard"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.account.management.changePassword')}</span>
            <ExternalLink className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </a>

          <button
            onClick={onLogout}
            className="w-full flex items-center justify-between px-4 py-3 bg-red-500/10 hover:bg-red-500/20 border border-red-500/20 rounded-lg text-red-300 hover:text-red-200 transition-colors"
          >
            <span>{t('settings.account.management.logout')}</span>
            <LogOut className="w-5 h-5" />
          </button>
        </div>
      </div>
    </div>
  );

  const renderAIAssistantTab = () => {
    const providerIcon = (provider: AIProvider) => {
      const common = 'w-7 h-7';
      switch (provider) {
        case 'anthropic':
          return <Brain className={`${common} text-purple-300`} />;
        case 'openai':
          return <Sparkles className={`${common} text-emerald-300`} />;
        case 'groq':
          return <Zap className={`${common} text-amber-300`} />;
        case 'ollama':
          return <Monitor className={`${common} text-blue-300`} />;
        default:
          return <Sparkles className={`${common} text-gray-300`} />;
      }
    };

    const meta = PROVIDER_META[aiSettings.provider];
    return (
      <div className="space-y-6">
        {/* Enable/Disable Toggle */}
        <div className="bg-white/5 rounded-xl p-6 border border-white/10">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h3 className="text-lg font-semibold text-white">{t('settings.ai.title')}</h3>
              <p className="text-sm text-gray-400 mt-1">{t('settings.ai.subtitle')}</p>
            </div>
            <Toggle on={aiSettings.enabled} onChange={enabled => updateAISettings({ enabled })} label={t('settings.ai.title')} />
          </div>
          {aiSettings.enabled && (
            <div className="p-3 bg-green-500/10 border border-green-500/20 rounded-lg text-sm text-green-300 flex items-center gap-2">
              <CheckCircle className="w-4 h-4 flex-shrink-0" />
              {t('settings.ai.active')}
            </div>
          )}
          {!aiSettings.enabled && (
            <div className="p-3 bg-gray-500/10 border border-gray-500/20 rounded-lg text-sm text-gray-300 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 flex-shrink-0" />
              {t('settings.ai.inactive')}
            </div>
          )}
        </div>

        {aiSettings.enabled && (
          <>
            {/* Provider Selection */}
            <div className="bg-white/5 rounded-xl p-6 border border-white/10">
              <h3 className="text-lg font-semibold text-white mb-4">{t('settings.ai.providerTitle')}</h3>
              <div className="grid grid-cols-2 gap-3">
                {(Object.entries(PROVIDER_META) as [AIProvider, typeof PROVIDER_META[AIProvider]][]).map(([key, m]) => (
                  <button
                    key={key}
                    onClick={() => updateAISettings({ provider: key, selectedModel: m.models[0] })}
                    className={`flex items-center gap-3 p-4 rounded-xl border text-left transition-all ${
                      aiSettings.provider === key
                        ? 'bg-purple-500/20 border-purple-500/50 text-white'
                        : 'bg-white/5 border-white/10 text-gray-400 hover:bg-white/10 hover:text-white'
                    }`}
                  >
                    <span className="flex-shrink-0">{providerIcon(key)}</span>
                    <div className="min-w-0">
                      <div className="text-sm font-semibold">{m.labelKey ? t(m.labelKey, m.label) : m.label}</div>
                      <div className="text-xs opacity-60 mt-0.5 flex items-center gap-1.5">
                        {m.needsKey ? (
                          // Jeder Anbieter hat sein eigenes Schluesselbund-Konto:
                          // ein Wechsel verliert den Key des anderen nicht mehr.
                          providersWithKey.includes(key as Exclude<AIProvider, 'ollama'>) ? (
                            <>
                              <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                              {t('settings.ai.keyStored')}
                            </>
                          ) : (
                            <>{t('settings.ai.keyNeeded')}</>
                          )
                        ) : (
                          <>
                            <CheckCircle className="w-3.5 h-3.5 text-emerald-400" />
                            {t('settings.ai.noKeyNeeded')}
                          </>
                        )}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Provider-specific Configuration */}
            {meta.needsKey ? (
              <div className="bg-white/5 rounded-xl p-6 border border-white/10 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-lg font-semibold text-white">{t('settings.ai.apiKeyTitle')}</h3>
                  <a
                    href={meta.keyLink}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-sm text-purple-400 hover:text-purple-300 transition-colors flex items-center gap-1"
                  >
                    {t('settings.ai.getKey')}
                  </a>
                </div>
                
                <div>
                  <label className="block text-sm text-gray-400 mb-2">{t(`settings.ai.keyHints.${aiSettings.provider}`, meta.keyHint)}</label>
                  <div className="flex items-center gap-2">
                    <input
                      type={showApiKeyField ? 'text' : 'password'}
                      value={aiKeyLoading ? '' : aiSettings.apiKey}
                      disabled={aiKeyLoading}
                      onChange={(e) => updateAISettings({ apiKey: e.target.value })}
                      placeholder={aiKeyLoading ? t('settings.ai.keyLoading') : meta.keyPlaceholder}
                      className="flex-1 px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm font-mono focus:outline-none focus:ring-2 focus:ring-purple-500/50 disabled:opacity-50"
                    />
                    <button
                      onClick={() => setShowApiKeyField(!showApiKeyField)}
                      className="px-3 py-2 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-gray-400 hover:text-white transition-all text-sm"
                    >
                      {showApiKeyField ? t('settings.ai.hide') : t('settings.ai.show')}
                    </button>
                  </div>
                </div>

                <div className="flex items-start gap-2 p-3 bg-emerald-500/8 border border-emerald-500/20 rounded-lg">
                  <ShieldCheck className="w-4 h-4 text-emerald-400 flex-shrink-0 mt-0.5" />
                  <p className="text-xs text-emerald-200">{t('settings.ai.keySecure')}</p>
                </div>
                {!aiKeychainAvailable && (
                  <div className="flex items-start gap-2 p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg">
                    <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                    <p className="text-xs text-amber-300">{t('settings.ai.keychainUnavailable')}</p>
                  </div>
                )}

                {/* Model Selection */}
                <div>
                  <label className="block text-sm font-semibold text-white mb-2">{t('settings.ai.model')}</label>
                  <div className="flex flex-wrap gap-2">
                    {meta.models.map(m => (
                      <button
                        key={m}
                        onClick={() => updateAISettings({ selectedModel: m })}
                        className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-all border ${
                          aiSettings.selectedModel === m
                            ? 'bg-purple-500/20 border-purple-500/50 text-purple-300'
                            : 'bg-white/5 border-white/10 text-gray-400 hover:bg-white/10'
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                  {/* Freitextfeld: Anbieter mustern Modelle aus. Ohne dieses Feld
                      wäre jede KI-Funktion blockiert, sobald alle Vorschläge
                      veraltet sind. */}
                  <div className="mt-3">
                    <label className="block text-xs text-gray-400 mb-1.5">{t('settings.ai.customModelLabel')}</label>
                    <input
                      type="text"
                      value={aiSettings.selectedModel ?? ''}
                      onChange={(e) => updateAISettings({ selectedModel: e.target.value })}
                      placeholder={meta.defaultModel}
                      spellCheck={false}
                      className="w-full px-3 py-2 bg-black/30 border border-white/10 rounded-lg text-white text-xs font-mono placeholder:text-gray-600 focus:outline-none focus:border-purple-500/50 transition-all"
                    />
                    <p className="text-xs text-gray-500 mt-1.5">{t('settings.ai.customModelHint')}</p>
                  </div>
                </div>
              </div>
            ) : (
              /* Ollama Configuration */
              <div className="bg-white/5 rounded-xl p-6 border border-white/10 space-y-4">
                <div className="flex items-center justify-between">
                  <h3 className="text-lg font-semibold text-white">{t('settings.ai.ollamaTitle')}</h3>
                </div>

                <div>
                  <label className="block text-sm text-gray-400 mb-2">{t('settings.ai.ollamaModelLabel')}</label>
                  <input
                    type="text"
                    value={aiSettings.ollamaModel}
                    onChange={(e) => updateAISettings({ ollamaModel: e.target.value, selectedModel: e.target.value })}
                    placeholder="llama3.2"
                    className="w-full px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white text-sm font-mono focus:outline-none focus:ring-2 focus:ring-purple-500/50"
                  />
                </div>

                <div>
                  <label className="block text-sm font-semibold text-white mb-2">{t('settings.ai.ollamaPopular')}</label>
                  <div className="flex flex-wrap gap-2">
                    {PROVIDER_META.ollama.models.map(m => (
                      <button
                        key={m}
                        onClick={() => updateAISettings({ ollamaModel: m, selectedModel: m })}
                        className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition-all ${
                          aiSettings.ollamaModel === m
                            ? 'bg-green-500/20 border-green-500/50 text-green-300'
                            : 'bg-white/5 border-white/10 text-gray-400 hover:bg-white/10'
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="p-4 bg-white/[0.03] rounded-lg border border-white/10 text-xs text-gray-400 space-y-2">
                  <div className="font-semibold text-gray-300 flex items-center gap-2">
                    <Download className="w-4 h-4 text-blue-300" />
                    {t('settings.ai.ollamaInstallTitle')}
                  </div>
                  <div>{t('settings.ai.ollamaInstallStep1')} <a href="https://ollama.com" target="_blank" rel="noopener noreferrer" className="text-purple-400 hover:underline">ollama.com</a>{t('settings.ai.ollamaInstallStep1Suffix')}</div>
                  <div>{t('settings.ai.ollamaInstallStep2')} <code className="bg-black/30 px-1 py-0.5 rounded font-mono text-xs">{t('settings.ai.ollamaInstallCommand')}</code></div>
                  <div>{t('settings.ai.ollamaInstallStep3')}</div>
                </div>
              </div>
            )}

            {/* Token Budget */}
            <div className="bg-white/5 rounded-xl p-6 border border-white/10 space-y-4">
              <div>
                <h3 className="text-lg font-semibold text-white mb-1">{t('settings.ai.tokenBudget.title')}</h3>
                <p className="text-sm text-gray-400">{t('settings.ai.tokenBudget.subtitle')}</p>
              </div>

              {/* Budget Stufen */}
              <div className="grid grid-cols-2 gap-3">
                {(Object.entries(TOKEN_BUDGET_CONFIG) as [TokenBudget, typeof TOKEN_BUDGET_CONFIG[TokenBudget]][]).map(([key, cfg]) => {
                  const active = (aiSettings.tokenBudget ?? 'balanced') === key;
                  const colors: Record<TokenBudget, string> = {
                    minimal:  'border-emerald-500/50 bg-emerald-500/10 text-emerald-300',
                    balanced: 'border-blue-500/50 bg-blue-500/10 text-blue-300',
                    quality:  'border-purple-500/50 bg-purple-500/10 text-purple-300',
                    max:      'border-amber-500/50 bg-amber-500/10 text-amber-300',
                    unlimited:'border-fuchsia-500/50 bg-fuchsia-500/10 text-fuchsia-300',
                  };
                  const iconComponents: Record<TokenBudget, React.ReactNode> = {
                    minimal:  <Leaf        className="w-4 h-4 text-emerald-400" />,
                    balanced: <Scale       className="w-4 h-4 text-blue-400" />,
                    quality:  <Star        className="w-4 h-4 text-purple-400" />,
                    max:      <Flame       className="w-4 h-4 text-amber-400" />,
                    unlimited:<InfinityIcon className="w-4 h-4 text-fuchsia-400" />,
                  };
                  return (
                    <button
                      key={key}
                      onClick={() => updateAISettings({ tokenBudget: key })}
                      className={`flex flex-col gap-2 p-4 rounded-xl border-2 text-left transition-all ${
                        active ? colors[key] : 'border-white/10 bg-white/[0.03] text-gray-400 hover:bg-white/5 hover:border-white/20'
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span>{iconComponents[key]}</span>
                        {active && <span className="text-[10px] font-bold px-1.5 py-0.5 rounded-full bg-white/20">{t('settings.ai.tokenBudget.active')}</span>}
                      </div>
                      <div>
                        <div className="font-semibold text-sm">{cfg.label}</div>
                        <div className="text-xs opacity-70 mt-0.5 leading-relaxed">{t(`settings.ai.tokenBudget.${key}Desc`)}</div>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Live-Vorschau */}
              {(() => {
                const budget = TOKEN_BUDGET_CONFIG[aiSettings.tokenBudget ?? 'balanced'];
                const provMeta = PROVIDER_META[aiSettings.provider];

                // Kosten-Schätzung pro Nachricht (Input + Output)
                // Grobe Durchschnittswerte ($ per 1M tokens)
                const pricing: Record<string, { input: number; output: number }> = {
                  'claude-opus-5':           { input: 5,    output: 25 },
                  'claude-sonnet-5':         { input: 2,    output: 10 },
                  'claude-haiku-4-5':        { input: 1,    output: 5  },
                  'gpt-4o':                  { input: 2.5,  output: 10 },
                  'gpt-4o-mini':             { input: 0.15, output: 0.6 },
                  'gpt-3.5-turbo':           { input: 0.5,  output: 1.5 },
                  'llama-3.3-70b-versatile': { input: 0,    output: 0  }, // Groq Free
                  'llama-3.1-8b-instant':    { input: 0,    output: 0  }, // Groq Free
                  'openai/gpt-oss-120b':     { input: 0,    output: 0  }, // Groq Free
                  'openai/gpt-oss-20b':      { input: 0,    output: 0  }, // Groq Free
                  'groq/compound-mini':      { input: 0,    output: 0  }, // Groq Free
                  'ollama':                  { input: 0,    output: 0  },
                };
                const model = aiSettings.provider === 'ollama'
                  ? 'ollama'
                  : (aiSettings.selectedModel || provMeta.models[0]);
                const p = pricing[model] ?? { input: 1, output: 5 };

                // Geschätzte Input-Tokens pro Nachricht: System (~300) + History-Budget + User-Message (~80)
                const estimatedInput  = 300 + budget.historyTokenBudget + 80;
                const estimatedOutput = budget.maxTokens * 0.7; // ~70% Ausnutzung
                const costPerMsg = ((estimatedInput * p.input) + (estimatedOutput * p.output)) / 1_000_000;

                // Groq Rate-Limit-Indikator (6000 TPM Free Tier)
                const isGroq = aiSettings.provider === 'groq';
                const groqTpm = estimatedInput + estimatedOutput;
                const groqMsgsPerMinute = Math.floor(6000 / groqTpm);

                const budgetBarWidth: Record<TokenBudget, string> = {
                  minimal: 'w-1/4', balanced: 'w-2/4', quality: 'w-3/4', max: 'w-full', unlimited: 'w-full'
                };
                const budgetBarColor: Record<TokenBudget, string> = {
                  minimal: 'bg-emerald-400', balanced: 'bg-blue-400',
                  quality: 'bg-purple-400',  max: 'bg-amber-400', unlimited: 'bg-fuchsia-400',
                };

                return (
                  <div className="rounded-xl border border-white/10 bg-black/20 p-4 space-y-3">
                    <p className="text-xs font-semibold text-gray-300 uppercase tracking-wider">{t('settings.ai.tokenBudget.previewTitle')}</p>

                    {/* Token-Balken */}
                    <div className="space-y-2">
                      {([
                        [t('settings.ai.tokenBudget.previewCoach'),   budget.maxTokens,        1500],
                        [t('settings.ai.tokenBudget.previewSynapse'), budget.synapseMaxTokens, 8000],
                        [t('settings.ai.tokenBudget.previewHistory'), budget.historyTokenBudget, 4000],
                      ] as [string, number, number][]).map(([label, val, max]) => (
                        <div key={label}>
                          <div className="flex justify-between text-xs text-gray-400 mb-1">
                            <span>{label}</span>
                            <span className="font-mono text-gray-300">{val.toLocaleString()} tokens</span>
                          </div>
                          <div className="h-1.5 bg-white/10 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full transition-all duration-300 ${budgetBarColor[aiSettings.tokenBudget ?? 'balanced']}`}
                              style={{ width: `${Math.min((val / max) * 100, 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Kosten + Rate-Limit */}
                    <div className="grid grid-cols-2 gap-2 pt-1">
                      <div className="bg-white/5 rounded-lg p-3">
                        <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">{t('settings.ai.tokenBudget.previewCostLabel')}</p>
                        <p className="text-sm font-semibold text-white">
                          {costPerMsg < 0.0001
                            ? t('settings.ai.tokenBudget.previewCostFree')
                            : `~${costPerMsg.toFixed(4)}`}
                        </p>
                        <p className="text-[10px] text-gray-500 mt-0.5">{t('settings.ai.tokenBudget.previewCostPerMsg')}</p>
                      </div>
                      {isGroq ? (
                        <div className={`rounded-lg p-3 ${
                          groqMsgsPerMinute >= 3 ? 'bg-emerald-500/10' : groqMsgsPerMinute >= 1 ? 'bg-amber-500/10' : 'bg-red-500/10'
                        }`}>
                          <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">{t('settings.ai.tokenBudget.previewGroqLimit')}</p>
                          <p className={`text-sm font-semibold ${
                            groqMsgsPerMinute >= 3 ? 'text-emerald-300' : groqMsgsPerMinute >= 1 ? 'text-amber-300' : 'text-red-300'
                          }`}>
                            ~{groqMsgsPerMinute} {t('settings.ai.tokenBudget.previewGroqMsgs')}
                          </p>
                          <p className="text-[10px] text-gray-500 mt-0.5">{t('settings.ai.tokenBudget.previewGroqPerMin')}</p>
                        </div>
                      ) : (
                        <div className="bg-white/5 rounded-lg p-3">
                          <p className="text-[10px] text-gray-500 uppercase tracking-wider mb-1">{t('settings.ai.tokenBudget.previewQuality')}</p>
                          <p className="text-sm font-semibold text-white">
                            {(aiSettings.tokenBudget ?? 'balanced') === 'minimal'  ? t('settings.ai.tokenBudget.qualityConcise') :
                             (aiSettings.tokenBudget ?? 'balanced') === 'balanced' ? t('settings.ai.tokenBudget.qualityBalanced') :
                             (aiSettings.tokenBudget ?? 'balanced') === 'quality'  ? t('settings.ai.tokenBudget.qualityDetailed') :
                                                                                     t('settings.ai.tokenBudget.qualityMax')}
                          </p>
                        </div>
                      )}
                    </div>

                    {/* Groq-Warning */}
                    {isGroq && (aiSettings.tokenBudget === 'quality' || aiSettings.tokenBudget === 'max' || aiSettings.tokenBudget === 'unlimited') && (
                      <div className="flex items-start gap-2 p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg">
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                        <p className="text-xs text-amber-300">{t('settings.ai.tokenBudget.groqWarning')}</p>
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>

            {/* Info Box */}
            <div className="bg-blue-500/10 border border-blue-500/20 rounded-xl p-4 text-sm text-blue-300 flex items-start gap-3">
              <Info className="w-5 h-5 flex-shrink-0 mt-0.5" />
              <div>
                <div className="font-semibold mb-1">{t('settings.ai.globalNote')}</div>
                <p className="text-xs text-blue-200">{t('settings.ai.globalNoteDesc')}</p>
              </div>
            </div>
          </>
        )}

        {/* Speichern-Leiste: Änderungen werden erst nach dem Speichern wirksam.
            Klebt nur mit ungespeicherten Änderungen am unteren Rand (sonst lag sie
            über Hinweisen und dem Modell-Bereich); rechts Platz für den KI-Knopf. */}
        <div className={`${aiDirty || aiTestMsg ? 'sticky bottom-0' : ''} pt-2 pr-16`}>
          {aiTestMsg && (
            <div className={`mb-2 flex items-start gap-2 p-3 rounded-lg border text-xs ${aiTestMsg.ok ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-300' : 'bg-red-500/10 border-red-500/20 text-red-300'}`}>
              {aiTestMsg.ok ? <CheckCircle className="w-4 h-4 flex-shrink-0 mt-0.5" /> : <XCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />}
              <span>{aiTestMsg.text}</span>
            </div>
          )}
          <div className="flex items-center justify-between gap-3 p-3 rounded-xl border border-white/10 bg-black/40 backdrop-blur">
            <div className="flex items-center gap-2 text-sm min-w-0">
              {aiDirty ? (
                <><AlertCircle className="w-4 h-4 text-amber-400 flex-shrink-0" /><span className="text-amber-300 truncate">{t('settings.ai.unsaved')}</span></>
              ) : (
                <><CheckCircle className="w-4 h-4 text-emerald-400 flex-shrink-0" /><span className="text-gray-400 truncate">{t('settings.ai.saved')}</span></>
              )}
            </div>
            <div className="flex items-center gap-2 flex-shrink-0">
              {aiSettings.enabled && (
                <button
                  onClick={handleAITest}
                  disabled={aiTesting || aiSaving || aiKeyLoading}
                  className="px-3 py-2 rounded-lg text-sm border border-white/10 bg-white/5 hover:bg-white/10 text-gray-200 disabled:opacity-40 flex items-center gap-1.5"
                >
                  {aiTesting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Zap className="w-4 h-4" />}
                  {aiTesting ? t('settings.ai.testing') : t('settings.ai.testConnection')}
                </button>
              )}
              {aiDirty && (
                <button
                  onClick={discardAIDraft}
                  disabled={aiSaving}
                  className="px-3 py-2 rounded-lg text-sm border border-white/10 bg-white/5 hover:bg-white/10 text-gray-300 disabled:opacity-40 flex items-center gap-1.5"
                >
                  <RotateCcw className="w-4 h-4" /> {t('settings.ai.discard')}
                </button>
              )}
              <button
                onClick={handleAISave}
                disabled={!aiDirty || aiSaving}
                className="px-4 py-2 rounded-lg text-sm font-semibold text-white bg-purple-600 hover:bg-purple-700 disabled:opacity-40 flex items-center gap-1.5"
              >
                {aiSaving ? <Loader2 className="w-4 h-4 animate-spin" /> : <Save className="w-4 h-4" />}
                {aiSaving ? t('settings.ai.saving') : t('settings.ai.save')}
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  };

  const handleThemeChange = async (themeId: ThemeId) => {
    setTheme(themeId);
    setNotification({ type: 'success', message: t('settings.appearance.themeChanged') });
    setTimeout(() => setNotification(null), 3000);
  };

  const renderAppearanceTab = () => (
    <div className="space-y-6">
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-1">{t('settings.appearance.title')}</h3>
        <p className="text-gray-400 text-sm mb-6">{t('settings.appearance.subtitle')}</p>
        <ThemePicker onSelect={(id) => void handleThemeChange(id)} />
      </div>
    </div>
  );

  const renderLanguageTab = () => (
    <div className="space-y-6">
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <div className="flex items-center gap-3 mb-2">
          <Globe className="w-5 h-5 text-purple-400" />
          <h3 className="text-lg font-semibold text-white">{t('settings.language.title')}</h3>
        </div>
        <p className="text-sm text-gray-400 mb-6">
          {t('settings.language.subtitle')}
        </p>

        <div className="space-y-3 max-w-sm">
          {(Object.entries(LANGUAGE_META) as [Language, typeof LANGUAGE_META[Language]][]).map(
            ([lang, meta]) => {
              const active = language === lang;
              return (
                <button
                  key={lang}
                  onClick={() => {
                    setLanguage(lang);
                    // In der neuen Sprache: `t` haengt bis zum naechsten Render noch an der alten.
                    setNotification({ type: 'success', message: translate(lang, 'settings.language.changed', { lang: meta.nativeLabel }) });
                    setTimeout(() => setNotification(null), 2500);
                  }}
                  className={`w-full flex items-center gap-4 px-5 py-4 rounded-2xl border-2 transition-all duration-200 ${
                    active
                      ? 'bg-purple-500/15 border-purple-500/70'
                      : 'bg-white/5 border-white/10 hover:bg-white/10 hover:border-white/20'
                  }`}
                >
                  <span className="w-10 h-10 flex items-center justify-center rounded-lg bg-white/10 border border-white/15 text-sm font-semibold tracking-wide text-white">
                    {meta.code}
                  </span>
                  <div className="flex-1 text-left">
                    <div className="text-white font-semibold">{meta.nativeLabel}</div>
                    <div className={`text-xs mt-0.5 ${active ? 'text-white/70' : 'text-gray-500'}`}>
                      {lang === 'de' ? 'Deutsch' : 'English'}
                    </div>
                  </div>
                  {active && (
                    <div className="w-6 h-6 rounded-full bg-white/25 flex items-center justify-center flex-shrink-0">
                      <Check className="w-4 h-4 text-white" strokeWidth={3} />
                    </div>
                  )}
                </button>
              );
            },
          )}
        </div>
      </div>

      <div className="bg-blue-500/10 border border-blue-500/20 rounded-xl p-5 flex items-start gap-3">
        <Info className="w-5 h-5 text-blue-400 flex-shrink-0 mt-0.5" />
        <div>
          <p className="text-sm font-semibold text-blue-300 mb-1">{t('settings.language.moreComingSoon')}</p>
          <p className="text-xs text-blue-200/70">
            {t('settings.language.moreComingSoonDesc')}
          </p>
        </div>
      </div>
    </div>
  );

  const renderNotificationsTab = () => (
    <div className="space-y-6">
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.notifications.title')}</h3>
        
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-6">
            <div>
              <div className="text-white font-medium">{t('settings.notifications.trainingComplete')}</div>
              <div className="text-sm text-gray-400">{t('settings.notifications.trainingCompleteDesc')}</div>
            </div>
            <Toggle on={notifyPrefs.trainingComplete} onChange={v => setNotifyPref('trainingComplete', v)} label={t('settings.notifications.trainingComplete')} />
          </div>

          <div className="flex items-center justify-between gap-6">
            <div>
              <div className="text-white font-medium">{t('settings.notifications.errors')}</div>
              <div className="text-sm text-gray-400">{t('settings.notifications.errorsDesc')}</div>
            </div>
            <Toggle on={notifyPrefs.errors} onChange={v => setNotifyPref('errors', v)} label={t('settings.notifications.errors')} />
          </div>

          <div className="flex items-center justify-between gap-6">
            <div>
              <div className="text-white font-medium">{t('settings.notifications.updates')}</div>
              <div className="text-sm text-gray-400">{t('settings.notifications.updatesDesc')}</div>
            </div>
            <Toggle on={notifyPrefs.updates} onChange={v => setNotifyPref('updates', v)} label={t('settings.notifications.updates')} />
          </div>
        </div>
      </div>
    </div>
  );

  const renderUpdatesTab = () => (
    <div className="space-y-6">
      {/* Update Status Card */}
      <div className={`rounded-xl p-6 border ${
        updateStatus === 'update-available'
          ? 'bg-red-500/10 border-red-500/30'
          : updateStatus === 'up-to-date'
          ? 'bg-green-500/10 border-green-500/30'
          : 'bg-white/5 border-white/10'
      }`}>
        <div className="flex items-start justify-between mb-4">
          <div className="flex items-center gap-3">
            {updateStatus === 'checking' && (
              <Loader2 className="w-6 h-6 text-gray-400 animate-spin" />
            )}
            {updateStatus === 'update-available' && (
              <AlertCircle className="w-6 h-6 text-red-400" />
            )}
            {updateStatus === 'up-to-date' && (
              <CheckCircle className="w-6 h-6 text-green-400" />
            )}
            {updateStatus === 'error' && (
              <AlertCircle className="w-6 h-6 text-gray-400" />
            )}
            <h3 className={`text-lg font-semibold ${
              updateStatus === 'update-available'
                ? 'text-red-300'
                : updateStatus === 'up-to-date'
                ? 'text-green-300'
                : 'text-white'
            }`}>
              {updateStatus === 'checking' && t('settings.updates.checking')}
              {updateStatus === 'up-to-date' && t('settings.updates.upToDate')}
              {updateStatus === 'update-available' && t('settings.updates.updateAvailable')}
              {updateStatus === 'error' && t('settings.updates.error')}
            </h3>
          </div>
          <button
            onClick={handleCheckUpdates}
            disabled={checkingUpdates}
            className="px-4 py-2 bg-purple-600 hover:bg-purple-700 disabled:bg-gray-600 text-white rounded-lg text-sm font-semibold transition-all"
          >
            {checkingUpdates ? t('settings.updates.rechecking') : t('settings.updates.recheck')}
          </button>
        </div>

        {/* Version Comparison */}
        <div className="grid grid-cols-3 gap-4 mb-4">
          <div className="bg-black/20 rounded-lg p-4">
            <p className="text-gray-400 text-xs mb-1">{t('settings.updates.installed')}</p>
            <p className="text-white font-mono font-semibold text-lg">v{appVersion}</p>
          </div>
          <div className="flex items-center justify-center">
            <Zap className="w-5 h-5 text-gray-400" />
          </div>
          <div className={`${
            updateStatus === 'update-available'
              ? 'bg-red-500/20 border-red-500/30'
              : 'bg-black/20'
          } rounded-lg p-4 border`}>
            <p className="text-gray-400 text-xs mb-1">{t('settings.updates.available')}</p>
            <p className={`font-mono font-semibold text-lg ${
              latestVersion ? 'text-white' : 'text-gray-500'
            }`}>
              v{latestVersion || '—'}
            </p>
          </div>
        </div>

        {/* Status Message */}
        {updateStatus === 'update-available' && (
          <div className="bg-red-500/20 border border-red-500/30 rounded-lg p-4 mb-4">
            <p className="text-red-300 text-sm">
              {t('settings.updates.updateMsg')}
            </p>
          </div>
        )}

        {updateStatus === 'error' && (
          <div className="bg-gray-500/20 border border-gray-500/30 rounded-lg p-4 mb-4">
            <p className="text-gray-300 text-sm">
              {t('settings.updates.errorMsg')}
            </p>
          </div>
        )}
      </div>

      {/* Download-Link und Handanleitung nur, wenn es etwas zu holen gibt oder
          die Pruefung scheiterte — bei "aktuell" verunsicherten sie nur. */}
      {(updateStatus === 'update-available' || updateStatus === 'error') && (<>
      {/* GitHub Releases Link */}
      <div className="bg-gradient-to-br from-white/[0.03] to-white/[0.03] border border-purple-500/20 rounded-xl p-6">
        <div className="flex items-start gap-4">
          <div className="w-12 h-12 bg-gradient-to-br from-[var(--ft-accent)] to-[var(--ft-accent)] rounded-xl flex items-center justify-center flex-shrink-0">
            <Download className="w-6 h-6 text-white" />
          </div>
          <div className="flex-1">
            <h3 className="text-xl font-bold text-white mb-2">{t('settings.updates.downloadTitle')}</h3>
            <p className="text-gray-300 mb-4">
              {t('settings.updates.downloadDesc')}
            </p>
            
            <button
              onClick={handleOpenGitHub}
              className="inline-flex items-center gap-2 px-6 py-3 bg-gradient-to-r from-[var(--ft-accent)] to-[var(--ft-accent)] hover:from-purple-700 hover:to-pink-700 text-white rounded-lg font-semibold transition-all"
            >
              <Download className="w-5 h-5" />
              <span>{t('settings.updates.githubReleases')}</span>
              <ExternalLink className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Installation Instructions */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <div className="flex items-center gap-2 mb-4">
          <FileText className="w-5 h-5 text-gray-400" />
          <h3 className="text-lg font-semibold text-white">{t('settings.updates.installTitle')}</h3>
        </div>
        <div className="space-y-3 text-gray-400 text-sm">
          <p>
            <span className="font-semibold text-white">1.</span> {t('settings.updates.step1')}
          </p>
          <p>
            <span className="font-semibold text-white">2.</span> {t('settings.updates.step2')}
          </p>
          <ul className="ml-6 space-y-1 list-disc">
            <li>{t('settings.updates.uninstallMac').replace('{app}', 'FrameTrain')}</li>
            <li>{t('settings.updates.uninstallWindows')}</li>
            <li>{t('settings.updates.uninstallLinux')}</li>
          </ul>
          <p>
            <span className="font-semibold text-white">3.</span> {t('settings.updates.step3')}
          </p>
          <p>
            <span className="font-semibold text-white">4.</span> {t('settings.updates.step4')}
          </p>
        </div>
      </div>

      </>)}

      {/* Auto-Update Info */}
      <div className="bg-blue-500/10 rounded-xl p-6 border border-blue-500/20">
        <div className="flex items-start gap-3">
          <Lightbulb className="w-5 h-5 text-blue-400 flex-shrink-0 mt-0.5" />
          <div>
            <h3 className="text-white font-semibold mb-1">{t('settings.updates.autoUpdateTitle')}</h3>
            <p className="text-blue-300 text-sm">
              {t('settings.updates.autoUpdateDesc')}
            </p>
          </div>
        </div>
      </div>
    </div>
  );

  const renderDocsTab = () => (
    <div className="space-y-6">
      {/* Docs Header Card */}
      <div className="bg-gradient-to-br from-white/[0.03] to-white/[0.03] border border-blue-500/20 rounded-xl p-6">
        <div className="flex items-center gap-3 mb-3">
          <BookOpen className="w-6 h-6 text-blue-400" />
          <h3 className="text-lg font-semibold text-white">{t('settings.docs.title')}</h3>
        </div>
        <p className="text-sm text-gray-300">
          {t('settings.docs.subtitle')}
        </p>
      </div>

      {/* Main Docs Link */}
      <a
        href="https://frame-train.com/docs"
        target="_blank"
        rel="noopener noreferrer"
        className="block bg-white/5 hover:bg-white/10 border border-white/10 hover:border-blue-500/30 rounded-xl p-6 transition-all hover:shadow-lg"
      >
        <div className="flex items-start justify-between">
          <div>
            <h4 className="text-base font-semibold text-white mb-2">{t('settings.docs.fullDocsTitle')}</h4>
            <p className="text-sm text-gray-400">
              {t('settings.docs.fullDocsDesc')}
            </p>
          </div>
          <ExternalLink className="w-5 h-5 text-blue-400 flex-shrink-0 mt-1" />
        </div>
      </a>

      {/* AI Training Guide */}
      <a
        href="https://frame-train.com/docs/ai-training-guide"
        target="_blank"
        rel="noopener noreferrer"
        className="block bg-white/5 hover:bg-white/10 border border-white/10 hover:border-cyan-500/30 rounded-xl p-6 transition-all hover:shadow-lg"
      >
        <div className="flex items-start justify-between">
          <div>
            <h4 className="text-base font-semibold text-white mb-2">{t('settings.docs.guideTitle')}</h4>
            <p className="text-sm text-gray-400">
              {t('settings.docs.guideDesc')}
            </p>
          </div>
          <ExternalLink className="w-5 h-5 text-cyan-400 flex-shrink-0 mt-1" />
        </div>
      </a>

      {/* Quick Tips Card */}
      <div className="bg-white/5 rounded-xl border border-white/10 p-6">
        <h4 className="text-base font-semibold text-white mb-4">{t('settings.docs.tipsTitle')}</h4>
        <ul className="space-y-3">
          <li className="flex items-start gap-3">
            <div className="w-1.5 h-1.5 rounded-full bg-blue-400 mt-2 flex-shrink-0" />
            <span className="text-sm text-gray-300">{t('settings.docs.tip1')}</span>
          </li>
          <li className="flex items-start gap-3">
            <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 mt-2 flex-shrink-0" />
            <span className="text-sm text-gray-300">{t('settings.docs.tip2')}</span>
          </li>
          <li className="flex items-start gap-3">
            <div className="w-1.5 h-1.5 rounded-full bg-purple-400 mt-2 flex-shrink-0" />
            <span className="text-sm text-gray-300">{t('settings.docs.tip3')}</span>
          </li>
        </ul>
      </div>

      {/* Support Info */}
      <div className="bg-blue-500/5 border border-blue-500/20 rounded-xl p-6">
        <div className="flex items-center justify-center gap-2 mb-2">
          <BookOpen className="w-4 h-4 text-blue-400" />
          <p className="text-sm text-gray-400 text-center">
            {t('settings.docs.footerNote')}
          </p>
        </div>
        <p className="text-sm text-gray-400 text-center">
          {t('settings.docs.footerQuestion')}
        </p>
      </div>
    </div>
  );

  const renderSupportTab = () => (
    <div className="space-y-6">
      {/* Fehlerberichte — Opt-in, standardmaessig aus */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.privacy.title')}</h3>
        <div className="flex items-start justify-between gap-6">
          <div>
            <div className="text-white font-medium">{t('settings.privacy.autoTitle')}</div>
            <div className="text-sm text-gray-400 mt-1">{t('settings.privacy.autoDesc')}</div>
          </div>
          <Toggle on={autoReporting} onChange={toggleAutoReporting} label={t('settings.privacy.autoTitle')} />
        </div>
        <p className="text-xs text-gray-500 mt-4">
          {t('settings.privacy.manualNote')}{' '}
          <button
            onClick={() => openUrl(`https://frame-train.com/${language === 'de' ? 'de' : 'en'}/privacy`).catch(() => {})}
            className="text-gray-300 underline underline-offset-2 hover:text-white"
          >
            {t('settings.privacy.policyLink')}
          </button>
        </p>
      </div>

      {/* Support Header */}
      <div className="glass-strong rounded-2xl shadow-lg border border-white/10 overflow-hidden">
        {/* Header */}
        <button
          onClick={() => {
            // Wenn im Support-Tab: nicht zuklappbar, nur öffnen wenn tickets geladen
            if (activeTab === 'support') {
              getAll().forEach((t) => {
                localStorage.setItem(`ft_ticket_seen_${t.ticket_id}`, Date.now().toString());
              });
              setSupportBadge(0);
              return;
            }
            // Sonst: normales Toggle
            const opening = !supportOpen;
            setSupportOpen(opening);
            if (opening) {
              // Mark all tickets seen
              getAll().forEach((t) => {
                localStorage.setItem(`ft_ticket_seen_${t.ticket_id}`, Date.now().toString());
              });
              setSupportBadge(0);
            }
          }}
          className="w-full flex items-center justify-between px-8 py-6 hover:bg-white/5 transition-colors relative"
        >
          {/* Unread admin reply badge */}
          {supportBadge > 0 && !supportOpen && (
            <span className="absolute top-3 right-16 flex items-center justify-center w-5 h-5 rounded-full bg-red-500 text-white text-[11px] font-black shadow-lg shadow-red-500/40 animate-pulse">
              {supportBadge}
            </span>
          )}
          <div className="flex items-center gap-3">
            <MessageCircle className="w-6 h-6 text-purple-400" />
            <h2 className="text-2xl font-bold text-white">{t('settings.support.title')}</h2>
            {storedTickets.length > 0 && (
              <span className="text-xs font-bold px-2 py-0.5 rounded-full bg-purple-500/20 text-purple-300 border border-purple-500/30">
                {storedTickets.length === 1
                  ? t('settings.support.ticketCount', { count: String(storedTickets.length) })
                  : t('settings.support.ticketCountPlural', { count: String(storedTickets.length) })
                }
              </span>
            )}
          </div>
          <ChevronDown className={`w-5 h-5 text-gray-400 transition-transform duration-200 ${supportOpen ? 'rotate-180' : ''}`} />
        </button>

        {supportOpen && (
          <div className="border-t border-white/10">
            {/* Sub-nav */}
            <div className="flex border-b border-white/10">
              {[
                { id: 'list' as const, label: t('settings.support.myTickets'), icon: Inbox },
                { id: 'new' as const, label: t('settings.support.newTicket'), icon: Edit },
              ].map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => {
                    setSupportView(tab.id);
                    setActiveTicket(null);
                  }}
                  className={`px-6 py-3 text-sm font-semibold transition-colors flex items-center gap-2 ${
                    supportView === tab.id || (supportView === 'thread' && tab.id === 'list')
                      ? 'text-purple-400 border-b-2 border-purple-400'
                      : 'text-gray-400 hover:text-white'
                  }`}
                >
                  <tab.icon className="w-4 h-4" />
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="p-8">
              {/* New ticket form */}
              {supportView === 'new' && (
                <div className="max-w-2xl">
                  <h3 className="text-lg font-bold text-white mb-6">{t('settings.support.newTicketTitle')}</h3>
                  <div className="space-y-4">
                    <div>
                      <label className="block text-sm font-medium text-gray-300 mb-2">{t('settings.support.subject')}</label>
                      <input
                        value={newSubject}
                        onChange={(e) => setNewSubject(e.target.value)}
                        placeholder={t('settings.support.subjectPlaceholder')}
                        className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:border-purple-500/50 transition-colors"
                      />
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-gray-300 mb-2">{t('settings.support.message')}</label>
                      <textarea
                        value={newMessage}
                        onChange={(e) => setNewMessage(e.target.value)}
                        placeholder={t('settings.support.messagePlaceholder')}
                        rows={5}
                        className="w-full bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:border-purple-500/50 transition-colors resize-none"
                      />
                    </div>
                    <div className="flex items-center gap-3 pt-2">
                      <p className="text-xs text-gray-500 flex-1">
                        {t('settings.support.userIdNoteBefore')} <code className="text-purple-400 bg-white/5 px-1 rounded">{userData.userId}</code> {t('settings.support.userIdNoteAfter')}
                      </p>
                      <button
                        onClick={submitTicket}
                        disabled={submitting || !newSubject.trim() || !newMessage.trim()}
                        className="flex items-center gap-2 px-6 py-3 bg-gradient-to-r from-[var(--ft-accent)] to-[var(--ft-accent)] hover:from-purple-700 hover:to-pink-700 text-white font-semibold rounded-xl transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {submitting ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
                        {submitting ? t('settings.support.submitting') : t('settings.support.submit')}
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Ticket list */}
              {supportView === 'list' && !activeTicket && (
                <div>
                  {storedTickets.length === 0 ? (
                    <div className="text-center py-12">
                      <div className="w-16 h-16 bg-white/5 rounded-full flex items-center justify-center mx-auto mb-4">
                        <MailX className="w-8 h-8 text-gray-500" />
                      </div>
                      <p className="text-gray-400 mb-2">{t('settings.support.noTickets')}</p>
                      <p className="text-gray-500 text-sm mb-6">{t('settings.support.noTicketsHint')}</p>
                      <button
                        onClick={() => setSupportView('new')}
                        className="flex items-center gap-2 px-5 py-2.5 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors mx-auto text-sm font-semibold"
                      >
                        <Plus className="w-4 h-4" /> {t('settings.support.createFirst')}
                      </button>
                    </div>
                  ) : (
                    <div className="space-y-3">
                      <div className="flex items-center justify-between mb-4">
                        <h3 className="text-lg font-bold text-white">{t('settings.support.yourTickets')}</h3>
                        <button
                          onClick={() => setSupportView('new')}
                          className="flex items-center gap-1.5 px-3 py-1.5 bg-purple-600/20 hover:bg-purple-600/30 text-purple-300 rounded-lg text-sm transition-colors border border-purple-500/20"
                        >
                          <Plus className="w-3.5 h-3.5" /> {t('settings.support.newTicket')}
                        </button>
                      </div>
                      {storedTickets.map((t) => (
                        <button
                          key={t.ticket_id}
                          onClick={() => openThread(t)}
                          className="w-full flex items-center justify-between glass rounded-xl px-5 py-4 border border-white/10 hover:border-purple-500/30 hover:bg-white/5 transition-all text-left"
                        >
                          <div>
                            <p className="text-white font-semibold text-sm">{t.subject}</p>
                            <p className="text-gray-500 text-xs mt-0.5">Ticket #{t.ticket_id}</p>
                          </div>
                          <MessageCircle className="w-4 h-4 text-gray-500" />
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Thread view */}
              {supportView === 'thread' && activeTicket && (
                <div className="max-w-2xl">
                  {/* Back */}
                  <button
                    onClick={() => {
                      setSupportView('list');
                      setActiveTicket(null);
                    }}
                    className="flex items-center gap-1.5 text-gray-400 hover:text-white text-sm mb-5 transition-colors"
                  >
                    {t('settings.support.back')}
                  </button>

                  {threadLoading ? (
                    <div className="flex items-center justify-center py-12">
                      <RefreshCw className="w-6 h-6 text-purple-400 animate-spin" />
                    </div>
                  ) : (
                    <>
                      {/* Ticket meta */}
                      <div className="glass rounded-xl px-5 py-4 border border-white/10 mb-5">
                        <div className="flex items-start justify-between gap-4">
                          <div>
                            <h3 className="text-white font-bold">{activeTicket.subject}</h3>
                            <p className="text-gray-500 text-xs mt-0.5">Ticket #{activeTicket.ticket_id}</p>
                          </div>
                          {ticketInfo && (
                            <span className={`text-xs font-bold px-3 py-1 rounded-full border flex-shrink-0 ${STATUS_COLOR[ticketInfo.status] || STATUS_COLOR.open}`}>
                              {STATUS_LABEL[ticketInfo.status] || ticketInfo.status}
                            </span>
                          )}
                        </div>
                      </div>

                      {/* Messages */}
                      <div className="space-y-4 mb-5 max-h-96 overflow-y-auto pr-1">
                        {messages.length === 0 && <p className="text-center text-gray-500 text-sm py-8">{t('settings.support.noMessages')}</p>}
                        {messages.map((m) => (
                          <div key={m.id} className={`flex ${m.sender === 'user' ? 'justify-end' : 'justify-start'}`}>
                            <div
                              className={`max-w-[78%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                                m.sender === 'user'
                                  ? 'bg-gradient-to-br from-[var(--ft-accent)] to-[var(--ft-accent)] text-white rounded-br-sm'
                                  : 'glass border border-white/10 text-gray-200 rounded-bl-sm'
                              }`}
                            >
                              <p style={{ whiteSpace: 'pre-wrap' }}>{m.message}</p>
                              <p className={`text-xs mt-1.5 flex items-center gap-1 ${m.sender === 'user' ? 'text-purple-200' : 'text-gray-500'}`}>
                                {m.sender === 'user' ? t('settings.support.sender') : <>
                                  <Wrench className="w-3 h-3" />
                                  {t('settings.support.senderSupport')}
                                </>} · {new Date(m.created_at).toLocaleString(dateLocale(language), { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })}
                              </p>
                            </div>
                          </div>
                        ))}
                        <div ref={messagesEndRef} />
                      </div>

                      {/* Reply box – nur wenn nicht geschlossen */}
                      {ticketInfo?.status !== 'closed' && ticketInfo?.status !== 'resolved' ? (
                        <div className="flex gap-3">
                          <textarea
                            value={replyText}
                            onChange={(e) => setReplyText(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) sendReply();
                            }}
                            placeholder={t('settings.support.sendPlaceholder')}
                            rows={3}
                            className="flex-1 bg-white/5 border border-white/10 rounded-xl px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:border-purple-500/50 transition-colors resize-none text-sm"
                          />
                          <button
                            onClick={sendReply}
                            disabled={sendingReply || !replyText.trim()}
                            className="self-end flex items-center gap-1.5 px-5 py-3 bg-purple-600 hover:bg-purple-700 text-white rounded-xl transition-colors disabled:opacity-50 font-semibold text-sm"
                          >
                            {sendingReply ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
                          </button>
                        </div>
                      ) : (
                        <div className="glass rounded-xl px-4 py-3 border border-white/10 text-center text-gray-500 text-sm">
                            {t('settings.support.ticketClosed').replace(
                              '{status}',
                              ({
                                open: t('settings.support.statusOpen'),
                                in_progress: t('settings.support.statusInProgress'),
                                resolved: t('settings.support.statusResolved'),
                                closed: t('settings.support.statusClosed'),
                              }[ticketInfo.status] ?? '').toLowerCase()
                            )
                          }
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );

  const renderSystemTab = () => (
    <div className="space-y-6">
      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-lg font-semibold text-white">{t('settings.system.packagesTitle')}</h3>
          <div className="flex items-center gap-2">
            <button
              onClick={() => void installMissingDeps()}
              disabled={systemLoading || systemInstalling || !(systemDeps?.some(d => !d.installed))}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/20 rounded-lg text-emerald-300 hover:text-emerald-200 text-sm transition-all disabled:opacity-50 disabled:hover:bg-emerald-500/10"
              title={t('settings.system.installMissingTooltip')}
            >
              {systemInstalling ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
              {t('settings.system.installMissing')}
            </button>
            <button
              onClick={() => void loadSystemInfo()}
              disabled={systemLoading || systemInstalling}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-gray-400 hover:text-white text-sm transition-all disabled:opacity-50"
            >
              <RefreshCw className={`w-4 h-4 ${systemLoading ? 'animate-spin' : ''}`} />
              {t('settings.system.recheck')}
            </button>
          </div>
        </div>

        {brokenPkg && <div className="mb-3"><BrokenPackageNotice broken={brokenPkg} onRepaired={() => void loadSystemInfo()} /></div>}
        {!systemDeps ? (
          <div className="text-gray-500 text-sm flex items-center gap-2">
            {systemLoading && <Loader2 className="w-4 h-4 animate-spin" />}
            {t(systemLoading ? 'settings.system.checking' : 'settings.system.statusNotLoaded')}
          </div>
        ) : (
          <div className="space-y-2">
            {systemDeps.map(dep => (
              <div key={dep.package} className="flex items-center justify-between px-4 py-3 bg-white/[0.03] rounded-xl border border-white/10">
                <div className="flex items-center gap-3">
                  {dep.installed
                    ? <CheckCircle className="w-5 h-5 text-emerald-400 flex-shrink-0" />
                    : <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0" />}
                  <span className="text-white font-mono text-sm">{dep.package}</span>
                </div>
                <span className={`text-xs font-mono ${dep.installed ? 'text-emerald-400' : 'text-red-400'}`}>
                  {dep.installed
                    ? (dep.version ?? t('settings.system.installed'))
                    : dep.version ? `${dep.version} ${t('packageCheck.tooOld')}` : t('settings.system.missing')}
                </span>
              </div>
            ))}
          </div>
        )}

        {systemInstallError && (
          <div className="mt-4 p-3 rounded-xl bg-red-500/10 border border-red-500/20 text-red-300 text-sm flex items-start gap-2">
            <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
            <span>{systemInstallError}</span>
          </div>
        )}

        {systemInstalling && (
          <div className="mt-4 p-4 rounded-xl bg-white/[0.03] border border-white/10 space-y-2">
            <div className="flex items-center justify-between text-xs text-gray-400">
              <span className="flex items-center gap-2">
                <Loader2 className="w-4 h-4 animate-spin text-emerald-400" />
                {t('settings.system.installRunning')}
              </span>
              <span className="font-mono">
                {(systemInstallProgress.get('system')?.progress ?? 0)}%
              </span>
            </div>
            <div className="h-2 rounded-full bg-white/10 overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-emerald-400 to-emerald-400 transition-all"
                style={{ width: `${Math.min(systemInstallProgress.get('system')?.progress ?? 0, 100)}%` }}
              />
            </div>
            <div className="text-[11px] text-gray-500 font-mono break-words">
              {systemInstallProgress.get('system')?.message ?? t('settings.system.pipStarting')}
            </div>
          </div>
        )}
      </div>

      {/* Paketgruppen: LLM und Generativ sind im Erststart optional und
          liessen sich bisher nirgends nachinstallieren. */}
      <div className="bg-white/5 rounded-xl p-6 border border-white/10 space-y-3">
        <h3 className="text-lg font-semibold text-white">{t('settings.system.groupsTitle')}</h3>
        {pythonInfo && (
          <div className={`text-xs rounded-lg px-3 py-2 border ${pythonInfo.supported ? 'border-white/10 bg-white/[0.03] text-gray-400' : 'border-red-500/30 bg-red-500/10 text-red-300'}`}>
            <span className="font-mono break-all">{t('settings.system.pythonUsed').replace('{path}', pythonInfo.path ?? '—').replace('{version}', pythonInfo.version ?? '?')}</span>
            {!pythonInfo.supported && <p className="mt-1">{t('settings.system.pythonUnsupported')} {pythonInfo.install_hint}</p>}
          </div>
        )}
        {!pluginGroups ? (
          <div className="text-gray-500 text-sm flex items-center gap-2">
            {systemLoading && <Loader2 className="w-4 h-4 animate-spin" />}
            {t(systemLoading ? 'settings.system.checking' : 'settings.system.statusNotLoaded')}
          </div>
        ) : pluginGroups.map(g => (
          <div key={g.id} className="flex items-start justify-between gap-3 px-4 py-3 bg-white/[0.03] rounded-xl border border-white/10">
            <div className="flex items-start gap-3 min-w-0">
              {g.is_installed
                ? <CheckCircle className="w-5 h-5 text-emerald-400 flex-shrink-0 mt-0.5" />
                : <AlertCircle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />}
              <div className="min-w-0">
                <p className="text-white text-sm font-medium">{t(g.name)}</p>
                <p className="text-gray-500 text-xs">{t(g.description)}</p>
                <p className="text-gray-600 text-[11px] font-mono break-words">{g.required_packages.join(', ')}</p>
              </div>
            </div>
            <button
              onClick={() => void installMissingDeps([g.id])}
              disabled={systemLoading || systemInstalling}
              className="flex-shrink-0 flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/20 rounded-lg text-emerald-300 text-xs transition-all disabled:opacity-50"
            >
              <Download className="w-3.5 h-3.5" />
              {g.is_installed ? t('settings.system.groupUpdate') : t('settings.system.groupInstall')}
            </button>
          </div>
        ))}
      </div>

      {systemReqs && (
        <div className="bg-white/5 rounded-xl p-6 border border-white/10">
          <h3 className="text-lg font-semibold text-white mb-4">{t('settings.system.hardwareTitle')}</h3>
          <div className="space-y-2">
            {[
              { label: 'Python', value: systemReqs.python_version, ok: systemReqs.python_installed },
              { label: 'PyTorch', value: systemReqs.torch_version, ok: systemReqs.torch_installed },
              { label: 'Transformers', value: systemReqs.transformers_version, ok: systemReqs.transformers_installed },
              { label: 'PEFT (LoRA)', value: systemReqs.peft_version, ok: systemReqs.peft_installed },
              { label: 'CUDA (GPU)', value: systemReqs.cuda_available ? t('settings.system.cudaAvailable') : t('settings.system.cudaUnavailable'), ok: systemReqs.cuda_available },
              { label: 'Apple MPS', value: systemReqs.mps_available ? t('settings.system.cudaAvailable') : t('settings.system.cudaUnavailable'), ok: systemReqs.mps_available },
            ].map(row => (
              <div key={row.label} className="flex items-center justify-between px-4 py-3 bg-white/[0.03] rounded-xl border border-white/10">
                <span className="text-gray-400 text-sm">{row.label}</span>
                <span className={`text-xs font-mono ${row.ok ? 'text-emerald-400' : 'text-gray-500'}`}>
                  {row.value === 'Nicht installiert' ? t('settings.system.notInstalled')
                    : row.value === 'Nicht gefunden' ? t('settings.system.notFound') : row.value}
                </span>
              </div>
            ))}
          </div>
          {(() => {
            // "Bereit" nur, wenn auch die Paketliste vollstaendig ist — vorher
            // stand es gruen da, obwohl PEFT, scikit-learn & Co. fehlten.
            const missing = (systemDeps ?? []).filter(d => !d.installed).map(d => d.package);
            const level = !systemReqs.ready ? 'red' : (missing.length > 0 || brokenPkg) ? 'amber' : 'green';
            const cls = level === 'green' ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-300'
              : level === 'amber' ? 'bg-amber-500/10 border-amber-500/20 text-amber-300'
              : 'bg-red-500/10 border-red-500/20 text-red-300';
            return (
              <div className={`mt-4 p-3 rounded-xl border text-sm flex items-start gap-2 ${cls}`}>
                {level === 'green' ? <CheckCircle className="w-4 h-4 mt-0.5 flex-shrink-0" /> : <AlertCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />}
                <span>
                  {level === 'green' ? t('settings.system.systemReady')
                    : level === 'amber' ? (brokenPkg
                      ? t('settings.system.systemBroken', { package: brokenPkg.package })
                      : t('settings.system.systemPartlyReady', { list: missing.join(', ') }))
                    : t('settings.system.systemNotReady')}
                </span>
              </div>
            );
          })()}
        </div>
      )}

      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.system.antiSleepTitle')}</h3>
        <div className={`flex items-center gap-3 px-4 py-3 rounded-xl border ${preventSleepActive ? 'bg-blue-500/10 border-blue-500/20' : 'bg-white/[0.03] border-white/10'}`}>
          <div className={`w-2.5 h-2.5 rounded-full ${preventSleepActive ? 'bg-blue-400 animate-pulse' : 'bg-gray-600'}`} />
          <span className={`text-sm ${preventSleepActive ? 'text-blue-300' : 'text-gray-500'}`}>
            {preventSleepActive ? t('settings.system.antiSleepActive') : t('settings.system.antiSleepInactive')}
          </span>
        </div>
      </div>
    </div>
  );

  const renderAboutTab = () => (
    <div className="space-y-6">
      <div className="bg-white/5 rounded-xl p-6 border border-white/10 text-center">
      <div className="inline-flex mb-4"><BrandMark size={72} className="ft-mark-shadow" /></div>
        <h3 className="text-2xl font-bold text-white mb-2">{t('settings.about.desktopTitle')}</h3>
        <p className="text-gray-400 mb-4">{t('settings.about.versionLabel').replace('{version}', appVersion)}</p>
        <p className="text-sm text-gray-400 max-w-md mx-auto">
          {t('settings.about.subtitle')}
        </p>
      </div>

      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-2">{t('settings.about.supportedModels')}</h3>
        <p className="text-sm text-gray-400 mb-4">
          {t('settings.about.supportedModelsDesc')}
        </p>
        <div className="flex flex-wrap gap-2 mb-4">
          {PLUGINS.map((p) => (
            <span key={p.id} className="px-2.5 py-1 rounded-full text-xs bg-purple-500/10 border border-purple-500/20 text-purple-200">
              {pluginName(p, t)}
            </span>
          ))}
        </div>
        <p className="text-sm text-gray-400 mb-2">{t('settings.about.textFamiliesDesc')}</p>
        <div className="flex flex-wrap gap-2">
          {HF_ENCODER_SUPPORTED_MODEL_TYPES.map((t) => (
            <span
              key={t}
              className="px-2.5 py-1 rounded-full text-xs font-mono bg-white/5 border border-white/10 text-gray-200"
              title={`HuggingFace model_type: ${t}`}
            >
              {t}
            </span>
          ))}
        </div>
      </div>

      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <h3 className="text-lg font-semibold text-white mb-4">{t('settings.about.links')}</h3>
        
        <div className="space-y-3">
          <a
            href="https://frame-train.com/"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.about.website')}</span>
            <ExternalLink className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </a>

          <a
            href="https://frame-train.com/docs"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.about.docs')}</span>
            <ExternalLink className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </a>

          <a
            href="https://github.com/FrameSphere/FrameTrain/releases"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.about.github')}</span>
            <ExternalLink className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </a>

          <button
            type="button"
            onClick={() => setShowLicenses(true)}
            className="w-full flex items-center justify-between px-4 py-3 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white transition-colors group"
          >
            <span>{t('settings.about.licenses')}</span>
            <FileText className="w-5 h-5 text-gray-400 group-hover:text-purple-400" />
          </button>
        </div>
      </div>

      <div className="bg-white/5 rounded-xl p-6 border border-white/10">
        <p className="text-sm text-gray-400 text-center">
          {t('settings.about.copyright')}
        </p>
      </div>
    </div>
  );

  return (
    <div ref={rootRef}>
      {/* Header */}
      <div className="mb-8">
        <h1 className="ft-h1 mb-1.5">{t('settings.title')}</h1>
        <p className="text-gray-400">{t('settings.subtitle')}</p>
      </div>

      {/* Notification */}
      {notification && (
        <div className={`mb-6 flex items-start space-x-2 p-4 rounded-lg border ${
          notification.type === 'success'
            ? 'bg-green-500/10 border-green-500/20'
            : 'bg-red-500/10 border-red-500/20'
        }`}>
          {notification.type === 'success' ? (
            <CheckCircle className="w-5 h-5 text-green-400 flex-shrink-0 mt-0.5" />
          ) : (
            <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
          )}
          <p className={`text-sm ${
            notification.type === 'success' ? 'text-green-300' : 'text-red-300'
          }`}>
            {notification.message}
          </p>
        </div>
      )}

      <div className="grid grid-cols-4 gap-6">
        {/* Sidebar Tabs — bleiben beim Scrollen langer Reiter stehen */}
        <div className="flex flex-col gap-px self-start sticky top-4">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`ft-nav ${isActive ? 'is-active' : ''}`}
              >
                <Icon className="ft-nav-icon" strokeWidth={1.8} />
                <span className="truncate">{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Content Area */}
        <div className="col-span-3">
          {activeTab === 'account'       && renderAccountTab()}
          {activeTab === 'appearance'     && renderAppearanceTab()}
          {activeTab === 'language'       && renderLanguageTab()}
          {activeTab === 'notifications'  && renderNotificationsTab()}
          {activeTab === 'ai-assistant'   && renderAIAssistantTab()}
          {activeTab === 'system'         && renderSystemTab()}
          {activeTab === 'quick'          && <QuickAccessSettings />}
          {activeTab === 'ai-connections' && <AIConnectionsSettings accountEmail={userData.email} />}
          {activeTab === 'updates'        && renderUpdatesTab()}
          {activeTab === 'docs'           && renderDocsTab()}
          {activeTab === 'support'        && renderSupportTab()}
          {activeTab === 'about'          && renderAboutTab()}
          {showLicenses && <ThirdPartyNotices onClose={() => setShowLicenses(false)} />}
        </div>
      </div>

      {/* Community Name Error Modal */}
      {duplicateNameError && (
        <CommunityNameErrorModal 
          name={duplicateNameError} 
          onClose={() => setDuplicateNameError(null)} 
        />
      )}
    </div>
  );
}
