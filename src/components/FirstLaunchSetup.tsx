import React, { useState, useEffect } from 'react';
import { invoke } from "@tauri-apps/api/core";
import { listen } from '@tauri-apps/api/event';
import { Check, Download, Package, Clock, HardDrive, Loader2, AlertCircle, XCircle, Globe, ShieldCheck, Cpu, Database, Palette, Brain, ScanEye, MessageSquare, Sparkles, Zap } from 'lucide-react';
import { useTheme, type Theme, type ThemeId } from '../contexts/ThemeContext';
import { useLanguage, LANGUAGE_META, type Language } from '../contexts/LanguageContext';
import ThemePicker from './ui/ThemePicker';
import AIAssistantSettingsPanel from './AIAssistantSettingsPanel';
import { QuickAccessCard } from './hosting/QuickAccessSettings';
import SetupGame from './SetupGame';
import { useHostingSettings } from './hosting/useHosting';
import SetupHelp from './setup/SetupHelp';
import { causeOfCheck, causeOfError } from './setup/setupCause';
import { skippedPackages, type SkippedPackage } from './usePackageInstall';

interface PluginInfo {
  id: string;
  name: string;
  description: string;
  category: string;
  icon: string;
  built_in: boolean;
  required_packages: string[];
  estimated_size_mb: number;
  install_time_minutes: number;
  is_selected?: boolean;
  is_installed?: boolean;
}

/** Symbol je Plugin — lucide statt Emoji (das Backend liefert nur eine Kategorie). */
function pluginIcon(plugin: PluginInfo, className: string) {
  if (plugin.category === 'Vision') return <ScanEye className={className} />;
  if (plugin.category === 'LLM') return <MessageSquare className={className} />;
  if (plugin.category === 'Generative') return <Sparkles className={className} />;
  return <Brain className={className} />;
}

/** Ohne diesen Stack kann die App nichts trainieren — er bleibt gesetzt. */
const REQUIRED_PLUGIN_ID = 'seq_classification';

interface InstallProgress {
  plugin_id: string;
  status: string;
  message: string;
  progress?: number;
}

/**
 * Fuehrt ein neues Fortschritts-Event mit dem letzten Stand zusammen.
 * Das Backend streamt pip-Ausgaben mit `progress: null` (nur Text). Ohne
 * dieses Merge wuerde jede Live-Zeile den zuletzt bekannten Prozentwert
 * loeschen und der Balken auf 0 zurueckspringen. Der Prozentwert bleibt also
 * erhalten, bis das Backend einen neuen echten Wert liefert.
 */
function mergeProgress(
  prev: Map<string, InstallProgress>,
  incoming: InstallProgress,
): Map<string, InstallProgress> {
  const next = new Map(prev);
  const old = next.get(incoming.plugin_id);
  next.set(incoming.plugin_id, {
    ...incoming,
    progress: incoming.progress ?? old?.progress,
  });
  return next;
}

interface DependencyStatus {
  package: string;
  installed: boolean;
  version?: string;
}

interface GpuInfo {
  has_nvidia_gpu: boolean;
  cuda_available: boolean;
  mps_available?: boolean;
  cuda_version?: string;
  gpu_name?: string;
  recommended_torch_index: string;
}

interface PreFlightCheck {
  ok: boolean;
  python_found: boolean;
  python_version?: string;
  python_version_ok: boolean;
  pip_found: boolean;
  free_gb: number;
  free_gb_ok: boolean;
  gpu_info: GpuInfo;
  platform: string;
  errors: string[];
  warnings: string[];
}

interface FirstLaunchSetupProps {
  onComplete: () => void;
  /** Einrichtung spaeter fertigstellen: Sprache, Design und Co. stehen schon fest */
  resume?: boolean;
}

const FirstLaunchSetup: React.FC<FirstLaunchSetupProps> = ({ onComplete, resume = false }) => {
  const { currentTheme, setTheme, themes: allThemes } = useTheme();
  const { language, setLanguage, t } = useLanguage();

  // Screen 0: Sprachauswahl — kommt vor Python-Check
  const [languageSelected, setLanguageSelected] = useState(resume);

  const handleLanguageConfirm = (lang: Language) => {
    setLanguage(lang);
    setLanguageSelected(true);
  };

  // Screen 0.5: Design-Auswahl — direkt nach der Sprachauswahl
  const [themeSelected, setThemeSelected] = useState(resume);

  // Screen 0.75: KI-Einstellungen — direkt nach der Design-Auswahl (überspringbar)
  const [aiSetupDone, setAiSetupDone] = useState(resume);
  const [quickDone, setQuickDone] = useState(resume);

  // Screen 1: Pre-Flight-Check
  const [preFlightDone, setPreFlightDone] = useState(false);
  const [preFlightResult, setPreFlightResult] = useState<PreFlightCheck | null>(null);
  const [preFlightLoading, setPreFlightLoading] = useState(false);

  const runPreFlight = async () => {
    setPreFlightLoading(true);
    try {
      const result = await invoke<PreFlightCheck>('run_preflight_check');
      setPreFlightResult(result);
    } catch (e) {
      setPreFlightResult({
        ok: false, python_found: false, python_version_ok: false,
        pip_found: false, free_gb: 0, free_gb_ok: false,
        platform: '', errors: [String(e)], warnings: [],
        gpu_info: { has_nvidia_gpu: false, cuda_available: false, recommended_torch_index: 'cpu' }
      });
    } finally {
      setPreFlightLoading(false);
    }
  };

  // Pre-Flight starten sobald Sprache, Design und KI-Setup abgeschlossen sind
  useEffect(() => {
    if (aiSetupDone && !preFlightResult) {
      runPreFlight();
    }
  }, [aiSetupDone]);
  const [plugins, setPlugins] = useState<PluginInfo[]>([]);
  const [pluginsLoadError, setPluginsLoadError] = useState<string | null>(null);
  const [pluginsLoading, setPluginsLoading] = useState(false);
  const [selectedPlugins, setSelectedPlugins] = useState<Set<string>>(new Set([REQUIRED_PLUGIN_ID]));
  const [installing, setInstalling] = useState(false);
  const [installError, setInstallError] = useState<string | null>(null);
  const [installProgress, setInstallProgress] = useState<Map<string, InstallProgress>>(new Map());
  
  // Python setup state
  const [pythonSetupPhase, setPythonSetupPhase] = useState<'checking' | 'installing' | 'complete' | 'error'>('checking');
  const [dependencyStatus, setDependencyStatus] = useState<DependencyStatus[]>([]);
  const [pythonError, setPythonError] = useState<string>('');
  // Nebenpakete, die sich nicht laden liessen. Kein Hindernis, aber sagen.
  const [skipped, setSkipped] = useState<SkippedPackage[]>([]);
  
  // Computed values — alle selected Plugins zählen (auch built_in haben Größe)
  const totalSize = Array.from(selectedPlugins)
    .map(id => plugins.find(p => p.id === id))
    .filter((p): p is PluginInfo => !!p)
    .reduce((sum, p) => sum + (p.estimated_size_mb || 0), 0);
  
  const totalTime = Array.from(selectedPlugins)
    .map(id => plugins.find(p => p.id === id))
    .filter((p): p is PluginInfo => !!p)
    .reduce((sum, p) => sum + (p.install_time_minutes || 0), 0);
  
  useEffect(() => {
    if (preFlightDone) {
      checkPythonDependencies();
    }
  }, [preFlightDone]);
  
  const checkPythonDependencies = async () => {
    console.log('[Setup] Checking Python dependencies...');
    try {
      const status = await invoke<DependencyStatus[]>('check_dependency_status');
      setDependencyStatus(status);
      
      const allInstalled = status.every(s => s.installed);
      if (allInstalled) {
        console.log('[Setup] ✅ All Python dependencies installed');
        setPythonSetupPhase('complete');
        await loadPlugins();
      } else {
        const missing = status.filter(s => !s.installed).map(s => s.package);
        console.log('[Setup] ⚠️ Missing Python packages:', missing);
        setPythonSetupPhase('installing');
        await installPythonDependencies();
      }
    } catch (error) {
      const errorMsg = String(error);
      console.error('[Setup] Error checking dependencies:', errorMsg);
      
      // Bessere Fehlermeldungen basierend auf dem Fehlertyp
      let userFriendlyError = errorMsg;
      if (errorMsg.includes('not installed') || errorMsg.includes('nicht installiert')) {
        userFriendlyError = t('firstLaunch.python.pythonNotInstalled');
      }
      
      setPythonSetupPhase('error');
      setPythonError(userFriendlyError);
    }
  };
  
  const installPythonDependencies = async () => {
    try {
      console.log('[Setup] Installing Python dependencies...');
      await invoke('install_plugins', { pluginIds: [] });
    } catch (error) {
      console.error('[Setup] Error installing Python dependencies:', error);
      setPythonSetupPhase('error');
      setPythonError(String(error));
    }
  };
  
  useEffect(() => {
    if (pythonSetupPhase !== 'installing') return;
    
    const setupListenersForPython = async () => {
      const unlistenProgress = await listen<InstallProgress>('plugin-install-progress', (event) => {
        setInstallProgress(prev => mergeProgress(prev, event.payload));
        // Ein "failed"-Event vom Backend kommt NICHT als abgelehntes invoke an
        // (install_plugins liefert sofort Ok und installiert asynchron). Ohne
        // diese Weiche haenge der Nutzer fuer immer auf dem Installations-Screen.
        if (event.payload.plugin_id === 'system' && event.payload.status === 'failed') {
          setPythonError(event.payload.message || 'Installation fehlgeschlagen.');
          setPythonSetupPhase('error');
        }
      });

      const unlistenComplete = await listen('plugin-install-complete', async () => {
        console.log('[Setup] Python dependencies installed successfully');
        setPythonSetupPhase('complete');
        await loadPlugins();
      });
      
      return () => {
        unlistenProgress();
        unlistenComplete();
      };
    };
    
    // Abmelden, sobald die Phase wechselt: sonst meldet jeder weitere Versuch
    // sein Ende mehrfach.
    const cleanup = setupListenersForPython();
    return () => { cleanup.then(fn => fn()); };
  }, [pythonSetupPhase]);
  
  const retryPythonSetup = () => {
    setPythonError('');
    setInstallProgress(new Map());
    setPythonSetupPhase('checking');
    checkPythonDependencies();
  };

  const loadPlugins = async () => {
    setPluginsLoading(true);
    setPluginsLoadError(null);
    try {
      const pluginList = await invoke<PluginInfo[]>('get_available_plugins');
      setPlugins(pluginList);
      
      // Vorauswahl kommt aus dem Backend (is_selected). Frueher war zusaetzlich
      // ein Phantom-Eintrag "text" gesetzt und jedes built_in-Plugin vorgewaehlt —
      // dadurch stand im Zaehler "3 Plugins" bei zwei sichtbaren, und YOLO liess
      // sich nicht abwaehlen.
      const preSelected = new Set<string>([REQUIRED_PLUGIN_ID]);
      pluginList.forEach(p => {
        if (p.is_selected) preSelected.add(p.id);
      });
      setSelectedPlugins(preSelected);
    } catch (error) {
      console.error('Failed to load plugins:', error);
      setPluginsLoadError(String(error));
    } finally {
      setPluginsLoading(false);
    }
  };
  
  const setupListeners = async (): Promise<() => void> => {
    const unlistenProgress = await listen<InstallProgress>('plugin-install-progress', (event) => {
      setInstallProgress(prev => mergeProgress(prev, event.payload));
      // Wie oben: das Scheitern kommt als Ereignis, nicht als Fehler von invoke.
      if (event.payload.plugin_id === 'system' && event.payload.status === 'failed') {
        setInstallError(event.payload.message || t('firstLaunch.plugins.progressFailed'));
      }
    });

    const unlistenComplete = await listen('plugin-install-complete', event => {
      const left = skippedPackages(event?.payload);
      if (left.length > 0) { setSkipped(left); return; }
      setInstalling(false);
      onComplete();
    });

    return () => {
      unlistenProgress();
      unlistenComplete();
    };
  };
  
  // Listener werden NICHT mehr ans Laden der Plugins gekoppelt -- sie wuerden sonst
  // erst NACH dem install_plugins()-Aufruf registriert, und ein sehr schneller
  // Installationsdurchlauf (z.B. alle Pakete schon vorhanden) kann das
  // plugin-install-complete Event verpassen, bevor der Listener aktiv ist.
  // Stattdessen registrieren wir die Listener einmalig sobald die Plugin-Liste
  // geladen wurde, unabhaengig vom Installationsstart.
  useEffect(() => {
    if (pythonSetupPhase !== 'complete' || plugins.length === 0) return;
    let cleanup: (() => void) | undefined;
    setupListeners().then(fn => { cleanup = fn; });
    return () => { cleanup?.(); };
  }, [pythonSetupPhase, plugins.length]);
  
  const togglePlugin = (pluginId: string) => {
    if (pluginId === REQUIRED_PLUGIN_ID) return;
    
    setSelectedPlugins(prev => {
      const next = new Set(prev);
      if (next.has(pluginId)) {
        next.delete(pluginId);
      } else {
        next.add(pluginId);
      }
      return next;
    });
  };
  
  const startInstallation = async () => {
    setInstalling(true);
    setInstallError(null);
    setInstallProgress(new Map());
    
    try {
      await invoke('install_plugins', {
        pluginIds: Array.from(selectedPlugins)
      });
    } catch (error) {
      console.error('Installation failed:', error);
      setInstallError(String(error));
    }
  };
  
  // Hier wird nichts mehr installiert: Die Grundpakete sind an dieser Stelle da.
  // Frueher startete das Ueberspringen eine Installation und scheiterte still,
  // wenn danach weniger als 6 GB frei waren.
  const leaveSetup = async (incomplete: boolean) => {
    try {
      await invoke('finish_first_launch', { incomplete });
    } catch (error) {
      // Nicht gemerkt: dann kommt die Einrichtung beim naechsten Start wieder
      console.error('Setup state not saved:', error);
    }
    onComplete();
  };
  const startAnyway = () => { void leaveSetup(true); };
  const skipSetup = () => { void leaveSetup(false); };

  const getStatusColor = (status: string): string => {
    switch (status) {
      case 'complete': return 'text-green-400';
      case 'failed': return 'text-red-400';
      default: return 'text-blue-400';
    }
  };

  const getCategoryColor = (category: string): string => {
    const colors: Record<string, string> = {
      text: 'from-[var(--ft-accent)] to-[var(--ft-accent)]',
      vision: 'from-blue-500 to-cyan-500',
      audio: 'from-emerald-500 to-emerald-500',
      tabular: 'from-red-500 to-red-500',
      graph: 'from-[var(--ft-accent)] to-[var(--ft-accent)]',
      multimodal: 'from-[var(--ft-accent)] to-[var(--ft-accent)]',
      rl: 'from-amber-500 to-amber-500'
    };
    return colors[category] || 'from-gray-500 to-gray-600';
  };
  
  return (
    <div className={`h-screen flex items-center justify-center bg-gradient-to-br ${currentTheme.colors.background} p-6`}>
      <div className="ft-sheet w-full max-w-5xl h-[90vh] rounded-[20px] flex flex-col overflow-hidden">

        {/* Screen 0: Sprachauswahl */}
        {!languageSelected && (
          <LanguageSelectScreen
            currentLanguage={language}
            currentTheme={currentTheme}
            onConfirm={handleLanguageConfirm}
          />
        )}

        {/* Screen 0.5: Design-Auswahl */}
        {languageSelected && !themeSelected && (
          <ThemeSelectScreen
            currentTheme={currentTheme}
            allThemes={allThemes}
            onSelectTheme={setTheme}
            onContinue={() => setThemeSelected(true)}
          />
        )}

        {/* Screen 0.75: KI-Einstellungen (überspringbar) */}
        {languageSelected && themeSelected && !aiSetupDone && (
          <AISetupScreen
            currentTheme={currentTheme}
            onContinue={() => setAiSetupDone(true)}
            onSkip={() => setAiSetupDone(true)}
          />
        )}

        {/* Screen 0.9: Schnell-Zugriff fuer das Hosting */}
        {languageSelected && themeSelected && aiSetupDone && !quickDone && (
          <QuickAccessScreen currentTheme={currentTheme} onContinue={() => setQuickDone(true)} />
        )}

        {/* Screen 1: Pre-Flight-Check */}
        {languageSelected && themeSelected && aiSetupDone && quickDone && !preFlightDone && (
          <PreFlightScreen
            loading={preFlightLoading}
            result={preFlightResult}
            currentTheme={currentTheme}
            onContinue={() => setPreFlightDone(true)}
            onRetry={runPreFlight}
            onStartAnyway={startAnyway}
            resume={resume}
          />
        )}

        {/* Screen 2: Python Setup */}
        {languageSelected && themeSelected && aiSetupDone && quickDone && preFlightDone && pythonSetupPhase !== 'complete' && (
          <PythonSetupScreen 
            phase={pythonSetupPhase}
            dependencyStatus={dependencyStatus}
            error={pythonError}
            currentTheme={currentTheme}
            installProgress={installProgress}
            onRetry={retryPythonSetup}
            onStartAnyway={startAnyway}
            resume={resume}
            check={preFlightResult}
          />
        )}
        
        {/* Screen 3: Plugin-Auswahl */}
        {languageSelected && themeSelected && aiSetupDone && quickDone && preFlightDone && pythonSetupPhase === 'complete' && (
          <PluginSelectionScreen
            plugins={plugins}
            pluginsLoading={pluginsLoading}
            pluginsLoadError={pluginsLoadError}
            onRetryLoadPlugins={loadPlugins}
            selectedPlugins={selectedPlugins}
            installing={installing}
            installProgress={installProgress}
            totalSize={totalSize}
            totalTime={totalTime}
            currentTheme={currentTheme}
            onTogglePlugin={togglePlugin}
            onStartInstallation={startInstallation}
            installError={installError}
            onBackToSelection={() => { setInstalling(false); setInstallError(null); }}
            onSkipSetup={skipSetup}
            skipped={skipped}
            check={preFlightResult}
            getCategoryColor={getCategoryColor}
            getStatusColor={getStatusColor}
          />
        )}
      </div>
    </div>
  );
};

// ============ Sub-Component: Pre-Flight Screen ============
interface PreFlightScreenProps {
  loading: boolean;
  result: PreFlightCheck | null;
  currentTheme: any;
  onContinue: () => void;
  onRetry: () => void;
  onStartAnyway: () => void;
  resume: boolean;
}

/** Angaben zum Rechner, die bei einer Meldung helfen. */
function systemInfo(check: PreFlightCheck | null): Record<string, unknown> {
  if (!check) return {};
  return {
    platform: check.platform,
    python: check.python_version ?? null,
    free_gb: Math.round(check.free_gb),
    gpu: check.gpu_info.gpu_name ?? (check.gpu_info.mps_available ? 'mps' : 'cpu'),
    cuda: check.gpu_info.cuda_version ?? null,
  };
}

const PreFlightScreen: React.FC<PreFlightScreenProps> = ({
  loading, result, currentTheme, onContinue, onRetry, onStartAnyway, resume
}) => {
  const { t } = useLanguage();
  const hasErrors   = (result?.errors?.length ?? 0) > 0;
  const hasWarnings = (result?.warnings?.length ?? 0) > 0;

  const CheckRow: React.FC<{ label: string; ok: boolean; detail?: string }> = ({ label, ok, detail }) => (
    <div className={`flex items-start gap-3 p-3 rounded-lg border ${
      ok ? 'bg-green-500/10 border-green-500/20' : 'bg-red-500/10 border-red-500/20'
    }`}>
      <div className={`flex-shrink-0 w-6 h-6 rounded-full flex items-center justify-center mt-0.5 ${
        ok ? 'bg-green-500/30' : 'bg-red-500/30'
      }`}>
        {ok
          ? <Check className="w-3.5 h-3.5 text-green-400" strokeWidth={3} />
          : <XCircle className="w-3.5 h-3.5 text-red-400" />}
      </div>
      <div>
        <span className={`font-medium ${ ok ? 'text-green-300' : 'text-red-300'}`}>{label}</span>
        {detail && <p className="text-xs text-gray-400 mt-0.5">{detail}</p>}
      </div>
    </div>
  );

  return (
    <>
      {/* Header */}
      <div className="flex-shrink-0 p-8 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <ShieldCheck className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.preflight.title')}</h1>
            <p className="text-gray-300">{t('firstLaunch.preflight.subtitle')}</p>
          </div>
        </div>
      </div>

      <div className="flex-1 flex flex-col items-center p-8 overflow-y-auto">
        <div className="w-full max-w-xl my-auto">

          {/* Loading */}
          {loading && (
            <div className="text-center">
              <Loader2 className="w-14 h-14 text-blue-400 animate-spin mx-auto mb-4" />
              <p className="text-gray-300">{t('firstLaunch.preflight.scanning')}</p>
            </div>
          )}

          {/* Results */}
          {!loading && result && (
            <div className="space-y-3">
              {/* Erst die Loesung, dann der Befund */}
              {hasErrors && (
                <SetupHelp
                  cause={causeOfCheck(result)}
                  message={result.errors.join('\n')}
                  platform={result.platform}
                  pythonVersion={result.python_version}
                  step="check"
                  system={systemInfo(result)}
                />
              )}
              <CheckRow
                label={result.python_found
                  ? t('firstLaunch.preflight.pythonFound', { version: result.python_version ?? '' })
                  : t('firstLaunch.preflight.pythonMissing')}
                ok={result.python_found && result.python_version_ok}
                detail={!result.python_found
                  ? t('firstLaunch.preflight.pythonInstallHint')
                  : !result.python_version_ok
                  ? t('firstLaunch.preflight.pythonTooOld', { version: result.python_version ?? '' })
                  : undefined}
              />
              {/* Ohne Python fehlt pip immer; das ist kein zweites Problem */}
              {result.python_found && result.python_version_ok && (
                <CheckRow
                  label={result.pip_found ? t('firstLaunch.preflight.pipFound') : t('firstLaunch.preflight.pipMissing')}
                  ok={result.pip_found}
                  detail={!result.pip_found ? t('firstLaunch.preflight.pipHint') : undefined}
                />
              )}
              <CheckRow
                label={result.free_gb > 0
                  ? t('firstLaunch.preflight.diskFree', { gb: result.free_gb.toFixed(1) })
                  : t('firstLaunch.preflight.diskUnknown')}
                ok={result.free_gb_ok || result.free_gb === 0}
                detail={!result.free_gb_ok && result.free_gb > 0
                  ? t('firstLaunch.preflight.diskHint')
                  : undefined}
              />
              <CheckRow
                label={result.gpu_info.has_nvidia_gpu
                  ? t('firstLaunch.preflight.gpuFound', {
                      name:  result.gpu_info.gpu_name ?? 'NVIDIA',
                      cuda:  result.gpu_info.cuda_version ?? '?',
                      index: result.gpu_info.recommended_torch_index,
                    })
                  : result.gpu_info.mps_available
                    ? t('firstLaunch.preflight.gpuMps')
                    : t('firstLaunch.preflight.gpuNone')}
                ok={true}
                detail={result.gpu_info.has_nvidia_gpu
                  ? undefined
                  : result.gpu_info.mps_available
                    ? t('firstLaunch.preflight.gpuMpsHint')
                    : t('firstLaunch.preflight.gpuNoneHint')}
              />

              {/* Warnings */}
              {hasWarnings && (
                <div className="mt-2 p-4 bg-yellow-500/10 border border-yellow-500/20 rounded-xl">
                  {result.warnings.map((w, i) => (
                    <p key={i} className="text-yellow-300 text-sm">{w}</p>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Footer: nie eine Sackgasse. Mit Fehlern fuehrt der Weg ueber "Erneut
          pruefen" oder schon einmal in die App. */}
      <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
        {hasErrors && !loading ? (
          <div className="flex justify-between items-center gap-6">
            <p className="text-sm text-gray-400">{t('firstLaunch.help.startAnywayHint')}</p>
            <div className="flex flex-none gap-3">
              <button type="button" onClick={onStartAnyway} className="ft-btn ft-btn-ghost ft-setup-btn">
                {t(resume ? 'firstLaunch.help.later' : 'firstLaunch.help.startAnyway')}
              </button>
              <button type="button" onClick={onRetry} className="ft-btn ft-btn-primary ft-setup-btn">
                {t('firstLaunch.preflight.recheck')}
              </button>
            </div>
          </div>
        ) : (
          <div className="flex justify-between items-center">
            <button type="button" onClick={onRetry} disabled={loading} className="ft-btn ft-btn-ghost ft-setup-btn">
              {t('firstLaunch.preflight.recheck')}
            </button>
            <button
              onClick={onContinue}
              disabled={loading || hasErrors}
              className={`px-8 py-3 rounded-xl font-semibold text-white transition-all flex items-center gap-2 ${
                loading
                  ? 'bg-gray-600 opacity-40 cursor-not-allowed'
                  : `bg-gradient-to-r ${currentTheme.colors.gradient} hover:opacity-90 shadow-lg`
              }`}
            >
              {t('firstLaunch.preflight.continue')} →
            </button>
          </div>
        )}
      </div>
    </>
  );
};

// ============ Sub-Component: Language Select Screen ============
interface LanguageSelectScreenProps {
  currentLanguage: Language;
  currentTheme: any;
  onConfirm: (lang: Language) => void;
}

const LanguageSelectScreen: React.FC<LanguageSelectScreenProps> = ({
  currentLanguage,
  currentTheme,
  onConfirm,
}) => {
  const [selected, setSelected] = useState<Language>(currentLanguage);
  const { t } = useLanguage();

  const labels = {
    de: {
      headline: 'Willkommen bei FrameTrain',
      sub: 'Wähle deine Sprache, um zu beginnen.',
      btn: 'Weiter',
    },
    en: {
      headline: 'Welcome to FrameTrain',
      sub: 'Choose your language to get started.',
      btn: 'Continue',
    },
  };
  const ui = labels[selected];

  return (
    <>
      {/* Header */}
      <div className="flex-shrink-0 p-8 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Globe className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{ui.headline}</h1>
            <p className="text-gray-300 mt-1">{ui.sub}</p>
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 flex flex-col items-center justify-center p-8">
        <div className="w-full max-w-sm space-y-4">
          {(Object.entries(LANGUAGE_META) as [Language, typeof LANGUAGE_META[Language]][]).map(
            ([lang, meta]) => {
              const active = selected === lang;
              return (
                <button
                  key={lang}
                  onClick={() => setSelected(lang)}
                  className={`w-full flex items-center gap-5 px-6 py-5 rounded-2xl border-2 transition-all duration-200 ${
                    active
                      ? 'bg-purple-500/15 border-purple-500/70'
                      : 'bg-white/5 border-white/15 hover:bg-white/10 hover:border-white/30'
                  }`}
                >
                  <span className="w-12 h-12 flex items-center justify-center rounded-xl bg-white/10 border border-white/15 text-base font-semibold tracking-wide text-white">
                    {meta.code}
                  </span>
                  <div className="text-left">
                    <div className="text-white font-bold text-lg">{meta.nativeLabel}</div>
                    {active && (
                      <div className="text-white/70 text-sm">{t('firstLaunch.language.selectedLabel')}</div>
                    )}
                  </div>
                  {active && (
                    <div className="ml-auto w-6 h-6 rounded-full bg-white/30 flex items-center justify-center">
                      <Check className="w-4 h-4 text-white" strokeWidth={3} />
                    </div>
                  )}
                </button>
              );
            },
          )}
        </div>
      </div>

      {/* Footer */}
      <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
        <div className="flex justify-end">
          <button
            onClick={() => onConfirm(selected)}
            className={`px-8 py-3 rounded-xl font-semibold text-white bg-gradient-to-r ${currentTheme.colors.gradient} hover:opacity-90 transition-all shadow-lg flex items-center gap-2`}
          >
            {ui.btn}
            <span className="text-lg">→</span>
          </button>
        </div>
      </div>
    </>
  );
};

// ============ Sub-Component: Theme/Design Select Screen ============
interface ThemeSelectScreenProps {
  currentTheme: Theme;
  allThemes: Record<ThemeId, Theme>;
  onSelectTheme: (id: ThemeId) => void;
  onContinue: () => void;
}

const ThemeSelectScreen: React.FC<ThemeSelectScreenProps> = ({
  currentTheme,
  allThemes,
  onSelectTheme,
  onContinue,
}) => {
  const { t } = useLanguage();

  return (
    <>
      {/* Header */}
      <div className="flex-shrink-0 p-8 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Palette className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.theme.headline')}</h1>
            <p className="text-gray-300 mt-1">{t('firstLaunch.theme.sub')}</p>
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-8">
        <div className="max-w-4xl mx-auto">
          <ThemePicker onSelect={onSelectTheme} />
        </div>
      </div>

      {/* Footer */}
      <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
        <div className="flex justify-end">
          <button
            onClick={onContinue}
            className={`px-8 py-3 rounded-xl font-semibold text-white bg-gradient-to-r ${currentTheme.colors.gradient} hover:opacity-90 transition-all shadow-lg flex items-center gap-2`}
          >
            {t('firstLaunch.theme.btn')}
            <span className="text-lg">→</span>
          </button>
        </div>
      </div>
    </>
  );
};

// ============ Sub-Component: AI Setup Screen (überspringbar) ============
interface AISetupScreenProps {
  currentTheme: Theme;
  onContinue: () => void;
  onSkip: () => void;
}

const AISetupScreen: React.FC<AISetupScreenProps> = ({ currentTheme, onContinue, onSkip }) => {
  const { t } = useLanguage();

  return (
    <>
      {/* Header */}
      <div className="flex-shrink-0 p-8 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Brain className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.aiSetup.headline')}</h1>
            <p className="text-gray-300 mt-1">{t('firstLaunch.aiSetup.sub')}</p>
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-8">
        <div className="max-w-3xl mx-auto">
          <AIAssistantSettingsPanel />
        </div>
      </div>

      {/* Footer */}
      <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
        <div className="flex justify-between items-center">
          <button
            onClick={onSkip}
            className="px-6 py-3 bg-white/10 hover:bg-white/20 text-white rounded-xl transition-all border border-white/20"
          >
            {t('firstLaunch.aiSetup.skip')}
          </button>
          <button
            onClick={onContinue}
            className={`px-8 py-3 rounded-xl font-semibold text-white bg-gradient-to-r ${currentTheme.colors.gradient} hover:opacity-90 transition-all shadow-lg flex items-center gap-2`}
          >
            {t('firstLaunch.aiSetup.btn')}
            <span className="text-lg">→</span>
          </button>
        </div>
      </div>
    </>
  );
};

// ============ Screen: Schnell-Zugriff (Hosting) ============
// Einmal festlegen, wie der Schnell-Chat aufgeht — danach steht es in den
// Einstellungen, die Hosting-Seite zeigt nur noch den Stand.
const QuickAccessScreen: React.FC<{ currentTheme: Theme; onContinue: () => void }> = ({ currentTheme, onContinue }) => {
  const { t } = useLanguage();
  const { settings, status, save } = useHostingSettings();
  return (
    <>
      <div className="flex-shrink-0 p-8 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Zap className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.quick.headline')}</h1>
            <p className="text-gray-300 mt-1">{t('firstLaunch.quick.sub')}</p>
          </div>
        </div>
      </div>
      <div className="flex-1 overflow-y-auto p-8">
        <div className="max-w-2xl mx-auto space-y-4">
          <p className="text-sm text-gray-300 leading-relaxed">{t('firstLaunch.quick.body')}</p>
          {settings && <QuickAccessCard settings={settings} status={status} save={save} compact />}
          <p className="text-xs text-gray-500">{t('firstLaunch.quick.later')}</p>
        </div>
      </div>
      <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
        <div className="flex justify-end items-center">
          <button
            onClick={onContinue}
            className={`px-8 py-3 rounded-xl font-semibold text-white bg-gradient-to-r ${currentTheme.colors.gradient} hover:opacity-90 transition-all shadow-lg flex items-center gap-2`}
          >
            {t('firstLaunch.aiSetup.btn')}
            <span className="text-lg">→</span>
          </button>
        </div>
      </div>
    </>
  );
};

// ============ Sub-Component: Transparency Note ============
// Erklaert waehrend der Installation in Klartext, WAS geladen wird, WOHER, und
// dass alles lokal bleibt. Ohne diese Info wirkt ein mehrere GB grosser
// Download (frueher zusaetzlich mit aufpoppenden Terminals) schnell unserioes.
const TransparencyNote: React.FC<{ className?: string }> = ({ className = '' }) => {
  const { t } = useLanguage();
  const rows: { icon: React.ReactNode; text: string }[] = [
    { icon: <Download className="w-4 h-4 text-blue-300" />,   text: t('firstLaunch.python.trustWhat') },
    { icon: <Globe className="w-4 h-4 text-blue-300" />,      text: t('firstLaunch.python.trustWhere') },
    { icon: <ShieldCheck className="w-4 h-4 text-green-300" />, text: t('firstLaunch.python.trustLocal') },
    { icon: <Check className="w-4 h-4 text-green-300" />,     text: t('firstLaunch.python.trustNoAdmin') },
  ];
  return (
    <div className={`p-4 bg-blue-500/[0.07] border border-blue-500/20 rounded-xl ${className}`}>
      <p className="text-sm font-semibold text-blue-200 mb-3">{t('firstLaunch.python.trustTitle')}</p>
      <ul className="space-y-2">
        {rows.map((r, i) => (
          <li key={i} className="flex items-start gap-2.5">
            <span className="flex-shrink-0 mt-0.5">{r.icon}</span>
            <span className="text-xs text-gray-300 leading-relaxed">{r.text}</span>
          </li>
        ))}
      </ul>
    </div>
  );
};

/** Kompakt, damit Fortschritt und Spiel zusammen ins Fenster passen. */
const InstallHeading: React.FC<{ title: string; text: string }> = ({ title, text }) => (
  <div className="flex items-center gap-4 mb-5">
    <Loader2 className="w-8 h-8 flex-shrink-0 text-blue-400 animate-spin" aria-hidden="true" />
    <div>
      <h2 className="text-xl font-bold text-white">{title}</h2>
      <p className="text-sm text-gray-300">{text}</p>
    </div>
  </div>
);

// ============ Sub-Component: Python Setup Screen ============
interface PythonSetupScreenProps {
  phase: 'checking' | 'installing' | 'error';
  dependencyStatus: DependencyStatus[];
  error: string;
  currentTheme: any;
  installProgress: Map<string, InstallProgress>;
  onRetry: () => void;
  onStartAnyway: () => void;
  resume: boolean;
  check: PreFlightCheck | null;
}

const PythonSetupScreen: React.FC<PythonSetupScreenProps> = ({
  phase,
  dependencyStatus,
  error,
  currentTheme,
  installProgress,
  onRetry,
  onStartAnyway,
  resume,
  check
}) => {
  // Das Backend meldet den Gesamtfortschritt der Dependency-Installation unter
  // der Plugin-ID "system" (echter, schrittbasierter Prozentwert + Live-Text aus
  // pip). Frueher las dieser Screen "seq_classification" (wird hier nie gesendet)
  // und zeigte stattdessen fixe 100%-Balken — sah eingefroren aus.
  const sys = installProgress.get('system');
  const pct = Math.max(0, Math.min(100, sys?.progress ?? 0));
  const isFailed = sys?.status === 'failed';
  const liveMessage = sys?.message;
  const { t } = useLanguage();

  return (
    <>
      {/* Header */}
      <div className="flex-shrink-0 px-8 py-5 border-b border-white/10">
        <div className="flex items-center gap-4">
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Package className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.python.setupTitle')}</h1>
            <p className="text-gray-300">{t('firstLaunch.python.setupSubtitle')}</p>
          </div>
        </div>
      </div>
      
      {/* Content */}
      <div className="flex-1 flex flex-col items-center px-8 py-6 overflow-y-auto">
        <div className="w-full max-w-2xl my-auto">
          {phase === 'checking' && (
            <>
              <div className="text-center mb-8">
                <Loader2 className="w-16 h-16 text-blue-400 animate-spin mx-auto mb-4" />
                <h2 className="text-2xl font-bold text-white mb-2">{t('firstLaunch.python.checkingTitle')}</h2>
                <p className="text-gray-400">{t('firstLaunch.python.checkingDesc')}</p>
              </div>
            </>
          )}
          
          {phase === 'installing' && (
            <>
              <InstallHeading title={t('firstLaunch.python.installingTitle')} text={t('firstLaunch.python.installingDesc')} />

              {/* Echter Gesamt-Fortschritt (Backend-Event "system"). Der Wert ist
                  schrittbasiert; ein langer Schritt (z.B. PyTorch-Download) bleibt
                  bewusst stehen — die Live-Zeile darunter zeigt, dass es laeuft. */}
              <div className="mb-3">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-medium text-gray-300">
                    {isFailed ? t('firstLaunch.plugins.progressFailed') : t('firstLaunch.plugins.progressInstalling')}
                  </span>
                  <span className={`text-sm font-bold tabular-nums ${isFailed ? 'text-red-400' : 'text-blue-300'}`}>{pct}%</span>
                </div>
                <div className="w-full bg-white/10 rounded-full h-3 overflow-hidden shadow-inner">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ease-out relative overflow-hidden bg-gradient-to-r ${
                      isFailed ? 'from-red-500 to-red-500' : 'from-[var(--ft-accent)] to-[var(--ft-accent)]'
                    }`}
                    style={{ width: `${Math.max(pct, 4)}%` }}
                  >
                    {!isFailed && (
                      <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/30 to-transparent animate-pulse" />
                    )}
                  </div>
                </div>
              </div>

              {/* Live-Ausgabe aus pip — belegt sichtbar, dass etwas passiert. */}
              {/* Eine feste Zeile: Umbrueche wuerden das Spiel darunter springen lassen. */}
              <p
                className={`min-h-[20px] text-sm font-mono ${isFailed ? 'text-red-300 break-words' : 'text-gray-400 truncate'}`}
                title={liveMessage}
              >
                {liveMessage}
              </p>

              {!isFailed && <div className="mt-4"><SetupGame /></div>}

              {/* Transparenz: WAS wird geladen, WOHER, und dass alles lokal bleibt.
                  Nimmt dem GB-grossen Download den "sketchy"-Eindruck. */}
              <TransparencyNote className="mt-6" />

              <p className="text-sm text-gray-500 text-center mt-6">
                {t('firstLaunch.python.installDontClose')}
              </p>
            </>
          )}
          
          {phase === 'error' && (
            <>
              <h2 className="text-2xl font-bold text-white mb-5">{t('firstLaunch.python.errorTitle')}</h2>
              <SetupHelp
                cause={causeOfError(error)}
                message={error}
                platform={check?.platform}
                pythonVersion={check?.python_version}
                step="base"
                system={systemInfo(check)}
              />
              <div className="flex flex-wrap gap-3 mt-7">
                <button type="button" onClick={onRetry} className="ft-btn ft-btn-primary ft-setup-btn">
                  {t('firstLaunch.plugins.retry')}
                </button>
                <button type="button" onClick={onStartAnyway} className="ft-btn ft-btn-ghost ft-setup-btn">
                  {t(resume ? 'firstLaunch.help.later' : 'firstLaunch.help.startAnyway')}
                </button>
              </div>
              <p className="mt-3 text-sm text-gray-400">{t('firstLaunch.help.startAnywayHint')}</p>
            </>
          )}
        </div>
      </div>
    </>
  );
};

// ============ Sub-Component: Plugin Selection Screen ============
interface PluginSelectionScreenProps {
  plugins: PluginInfo[];
  pluginsLoading: boolean;
  pluginsLoadError: string | null;
  onRetryLoadPlugins: () => void;
  selectedPlugins: Set<string>;
  installing: boolean;
  installProgress: Map<string, InstallProgress>;
  totalSize: number;
  totalTime: number;
  currentTheme: any;
  onTogglePlugin: (id: string) => void;
  onStartInstallation: () => void;
  installError: string | null;
  onBackToSelection: () => void;
  onSkipSetup: () => void;
  skipped: SkippedPackage[];
  check: PreFlightCheck | null;
  getCategoryColor: (category: string) => string;
  getStatusColor: (status: string) => string;
}

const PluginSelectionScreen: React.FC<PluginSelectionScreenProps> = ({
  plugins,
  pluginsLoading,
  pluginsLoadError,
  onRetryLoadPlugins,
  selectedPlugins,
  installing,
  installProgress,
  totalSize,
  totalTime,
  currentTheme,
  onTogglePlugin,
  onStartInstallation,
  installError,
  onBackToSelection,
  onSkipSetup,
  skipped,
  check,
  getCategoryColor,
  getStatusColor
}) => {
  const { t } = useLanguage();
  return (
    <>
      {/* Header */}
      <div className={`flex-shrink-0 border-b border-white/10 ${installing ? 'px-8 py-5' : 'p-8'}`}>
        <div className={`flex items-center gap-4 ${installing ? '' : 'mb-4'}`}>
          <div className="p-2.5 rounded-xl bg-white/5 border border-white/10 text-purple-300">
            <Package className="w-6 h-6" />
          </div>
          <div>
            <h1 className="ft-h1">{t('firstLaunch.plugins.title')}</h1>
            <p className="text-gray-300">{t('firstLaunch.plugins.subtitle')}</p>
          </div>
        </div>
      </div>
      
      {installing && skipped.length > 0 ? (
        <div className="flex-1 flex flex-col items-center px-8 py-6 overflow-y-auto">
          <div className="w-full max-w-xl my-auto text-center" role="status">
            <Check className="w-12 h-12 mx-auto mb-4 text-green-400" aria-hidden="true" />
            <h2 className="text-2xl font-bold text-white mb-3">{t('firstLaunch.skipped.title')}</h2>
            <p className="text-gray-300 leading-relaxed mb-7">
              {t('firstLaunch.skipped.text', { list: skipped.map(p => p.package).join(', ') })}
            </p>
            <button type="button" autoFocus onClick={onSkipSetup} className="ft-btn ft-btn-primary ft-setup-btn">
              {t('firstLaunch.skipped.start')}
            </button>
          </div>
        </div>
      ) : !installing ? (
        <>
          {/* Plugin List - Scrollable */}
          <div className="flex-1 overflow-y-auto p-6">
            {pluginsLoading ? (
              <div className="flex flex-col items-center justify-center py-16 gap-3">
                <Loader2 className="w-10 h-10 text-blue-400 animate-spin" />
                <p className="text-gray-400 text-sm">Loading available plugins...</p>
              </div>
            ) : pluginsLoadError ? (
              <div className="flex flex-col items-center justify-center py-16 gap-4 px-8 text-center">
                <AlertCircle className="w-10 h-10 text-red-400" />
                <div>
                  <p className="text-red-300 font-medium mb-1">Could not load plugins</p>
                  <p className="text-gray-500 text-xs max-w-md font-mono break-words">{pluginsLoadError}</p>
                </div>
                <button
                  onClick={onRetryLoadPlugins}
                  className="px-5 py-2.5 bg-white/10 hover:bg-white/20 text-white rounded-xl transition-all border border-white/20 text-sm"
                >
                  Retry
                </button>
              </div>
            ) : plugins.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-16 gap-3 text-center">
                <Package className="w-10 h-10 text-gray-500" />
                <p className="text-gray-400 text-sm">No plugins found.</p>
                <button
                  onClick={onRetryLoadPlugins}
                  className="px-5 py-2.5 bg-white/10 hover:bg-white/20 text-white rounded-xl transition-all border border-white/20 text-sm"
                >
                  Retry
                </button>
              </div>
            ) : (
            <div className="grid gap-3">
              {plugins.map(plugin => {
                const isSelected = selectedPlugins.has(plugin.id);
                const isDisabled = plugin.id === REQUIRED_PLUGIN_ID;
                
                return (
                  <div
                    key={plugin.id}
                    onClick={() => !isDisabled && onTogglePlugin(plugin.id)}
                    className={`
                      group relative p-4 rounded-xl border transition-all cursor-pointer
                      ${isSelected 
                        ? 'bg-white/20 border-white/40 shadow-lg' 
                        : 'bg-white/5 border-white/10 hover:bg-white/10 hover:border-white/20'
                      }
                      ${isDisabled ? 'opacity-60 cursor-default' : ''}
                    `}
                  >
                    <div className="flex items-start gap-4">
                      {/* Checkbox */}
                      <div className="flex-shrink-0 mt-1">
                        <div className={`
                          w-6 h-6 rounded-md border-2 flex items-center justify-center transition-all
                          ${isSelected 
                            ? 'bg-gradient-to-br from-[var(--ft-accent)] to-[var(--ft-accent)] border-transparent' 
                            : 'border-white/30 group-hover:border-white/50'
                          }
                        `}>
                          {isSelected && <Check className="w-4 h-4 text-white" strokeWidth={3} />}
                        </div>
                      </div>
                      
                      {/* Category Badge */}
                      <div className="flex-shrink-0">
                        <div className={`w-12 h-12 rounded-lg bg-gradient-to-br ${getCategoryColor(plugin.category)} flex items-center justify-center`}>
                          {pluginIcon(plugin, 'w-6 h-6 text-white')}
                        </div>
                      </div>
                      
                      {/* Content */}
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-2 mb-1">
                          <h3 className="text-lg font-semibold text-white">{t(plugin.name)}</h3>
                          {plugin.built_in && (
                            <span className="px-2 py-0.5 bg-green-500/20 text-green-300 text-xs rounded-full border border-green-400/30">
                              {t('firstLaunch.plugins.builtInBadge')}
                            </span>
                          )}
                        </div>
                        <p className="text-sm text-gray-300 mb-2">{t(plugin.description)}</p>
                        
                        {(
                          <div className="flex items-center gap-3 text-xs text-gray-400">
                            <span className="flex items-center gap-1">
                              <HardDrive className="w-3 h-3" />
                              {plugin.estimated_size_mb >= 1024 
                                ? `${(plugin.estimated_size_mb / 1024).toFixed(1)} GB`
                                : `${plugin.estimated_size_mb} MB`
                              }
                            </span>
                            <span className="flex items-center gap-1">
                              <Clock className="w-3 h-3" />
                              ~{plugin.install_time_minutes} min
                            </span>
                            <span className="flex items-center gap-1">
                              <Package className="w-3 h-3" />
                              {plugin.required_packages.length} packages
                            </span>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
            )}
          </div>
          
          {/* Footer with Summary and Actions */}
          <div className="flex-shrink-0 p-6 border-t border-white/10 bg-white/5">
            <div className="flex items-center justify-between mb-4">
              <div className="flex gap-8">
                <div>
                  <div className="text-2xl font-bold text-white">{selectedPlugins.size}</div>
                  <div className="text-xs text-gray-400">{t('firstLaunch.plugins.selected')}</div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white">
                    {totalSize >= 1024 
                      ? `${(totalSize / 1024).toFixed(1)} GB`
                      : `${totalSize} MB`
                    }
                  </div>
                  <div className="text-xs text-gray-400">{t('firstLaunch.plugins.downloadSize')}</div>
                </div>
                <div>
                  <div className="text-2xl font-bold text-white">~{totalTime} min</div>
                  <div className="text-xs text-gray-400">{t('firstLaunch.plugins.installTime')}</div>
                </div>
              </div>
              
              <div className="flex gap-3">
                <button
                  onClick={onSkipSetup}
                  className="px-6 py-3 bg-white/10 hover:bg-white/20 text-white rounded-xl transition-all border border-white/20"
                >
                  {t('firstLaunch.plugins.skip')}
                </button>
                <button
                  onClick={onStartInstallation}
                  disabled={selectedPlugins.size === 0}
                  className={`
                    px-6 py-3 rounded-xl font-semibold transition-all flex items-center gap-2
                    ${selectedPlugins.size === 0 
                      ? 'bg-gray-600 text-gray-400 cursor-not-allowed' 
                      : `bg-gradient-to-r ${currentTheme.colors.gradient} text-white hover:shadow-lg hover:shadow-blue-500/50`
                    }
                  `}
                >
                  <Download className="w-5 h-5" />
                  {t('firstLaunch.plugins.install', { count: String(selectedPlugins.size) })}
                </button>
              </div>
            </div>
            
            <p className="text-xs text-gray-400 text-center">
              {t('firstLaunch.plugins.footerNote')}
            </p>
          </div>
        </>
      ) : (
        /* Installation Progress */
        <div className="flex-1 flex flex-col px-8 py-6 overflow-y-auto">
          <div className="w-full max-w-3xl mx-auto">
            {/* Header */}
            {installError ? (
              <div className="mb-8">
                <h2 className="text-2xl font-bold text-white mb-5">{t('firstLaunch.plugins.failedTitle')}</h2>
                <SetupHelp
                  cause={causeOfError(installError)}
                  message={installError}
                  platform={check?.platform}
                  pythonVersion={check?.python_version}
                  step="groups"
                  system={systemInfo(check)}
                />
                <div className="flex flex-wrap gap-3 mt-7">
                  <button type="button" onClick={onStartInstallation} className="ft-btn ft-btn-primary ft-setup-btn">
                    {t('firstLaunch.plugins.retry')}
                  </button>
                  <button type="button" onClick={onBackToSelection} className="ft-btn ft-btn-ghost ft-setup-btn">
                    {t('firstLaunch.plugins.backToSelection')}
                  </button>
                  <button type="button" onClick={onSkipSetup} className="ft-btn ft-btn-ghost ft-setup-btn">
                    {t('firstLaunch.help.startAnyway')}
                  </button>
                </div>
                <p className="mt-3 text-sm text-gray-400">{t('firstLaunch.help.startAnywayGroups')}</p>
              </div>
            ) : (
              <InstallHeading title={t('firstLaunch.plugins.installing')} text={`${t('firstLaunch.plugins.installingDesc')} ${t('firstLaunch.plugins.estimatedTime')}`} />
            )}

            {/* Globale Progress Bar (aus system-Event) */}
            {(() => {
              const sys = installProgress.get('system');
              const pct = sys?.progress ?? 0;
              const isGlobalComplete = sys?.status === 'complete';
              const isGlobalFailed   = sys?.status === 'failed';
              return (
                <div className="mb-5">
                  <div className="flex items-center justify-between gap-4 mb-2">
                    <span className={`min-w-0 text-sm font-medium text-gray-300 ${isGlobalFailed ? '' : 'truncate'}`}>
                      {isGlobalComplete
                        ? t('firstLaunch.plugins.progressComplete')
                        : isGlobalFailed
                        ? t('firstLaunch.plugins.progressFailed')
                        : sys?.message || t('firstLaunch.plugins.progressInstalling')}
                    </span>
                    <span className={`text-sm font-bold ${
                      isGlobalComplete ? 'text-green-400' :
                      isGlobalFailed   ? 'text-red-400'   :
                      'text-blue-300'
                    }`}>{pct}%</span>
                  </div>
                  <div className="w-full bg-white/10 rounded-full h-4 overflow-hidden shadow-inner">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ease-out bg-gradient-to-r ${
                        isGlobalComplete ? 'from-emerald-500 to-emerald-500' :
                        isGlobalFailed   ? 'from-red-500 to-red-500'   :
                        'from-[var(--ft-accent)] to-[var(--ft-accent)]'
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })()}

            {!installError && <div className="mb-8"><SetupGame /></div>}

            {/* Pakete-Liste */}
            <div className="space-y-3 mb-8">
              {Array.from(selectedPlugins).map(pluginId => {
                const plugin = plugins.find(p => p.id === pluginId);
                const progress = installProgress.get(pluginId);
                if (!plugin) return null;
                
                const isComplete = progress?.status === 'complete' || progress?.status === 'package_complete';
                const isFailed = progress?.status === 'failed';
                const isInstalling = progress && !isComplete && !isFailed;
                
                return (
                  <div 
                    key={pluginId} 
                    className={`rounded-xl p-4 border transition-all ${
                      isComplete ? 'bg-green-500/10 border-green-500/30' 
                      : isFailed  ? 'bg-red-500/10 border-red-500/30'
                      : 'bg-white/5 border-white/10'
                    }`}
                  >
                    <div className="flex items-start gap-3">
                      <div className={`w-10 h-10 rounded-lg bg-gradient-to-br ${getCategoryColor(plugin.category)} flex items-center justify-center flex-shrink-0`}>
                        {pluginIcon(plugin, 'w-5 h-5 text-white')}
                      </div>
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-white">{t(plugin.name)}</span>
                          {isComplete  && <span className="text-green-400 flex items-center gap-1 flex-shrink-0"><Check className="w-4 h-4" />{t('firstLaunch.plugins.progressComplete')}</span>}
                          {isFailed    && <span className="text-red-400 flex items-center gap-1 flex-shrink-0"><XCircle className="w-4 h-4" />{t('firstLaunch.plugins.progressFailed')}</span>}
                          {isInstalling && <span className="text-blue-400 flex items-center gap-1 flex-shrink-0"><Loader2 className="w-3 h-3 animate-spin" />{t('firstLaunch.plugins.progressInstalling')}</span>}
                        </div>
                        {progress?.message && (
                          <p className={`text-sm mt-1 break-words ${
                            isFailed ? 'text-red-300' : isComplete ? 'text-green-300' : 'text-gray-300'
                          }`}>{progress.message}</p>
                        )}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
            
            <TransparencyNote className="mb-4" />

            <div className="bg-blue-500/10 border border-blue-500/20 rounded-xl p-4">
              <p className="text-sm text-blue-300 text-center">{t('firstLaunch.plugins.doNotClose')}</p>
              <p className="text-xs text-blue-400 text-center mt-2">{t('firstLaunch.plugins.waitNote')}</p>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default FirstLaunchSetup;
