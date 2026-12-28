import { useEffect, useState } from 'react';
import { getVersion } from '@tauri-apps/api/app';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import { check, type Update } from '@tauri-apps/plugin-updater';
import { relaunch } from '@tauri-apps/plugin-process';
import { useLanguage } from '../contexts/LanguageContext';
import { useEscapeKey } from '../hooks/useEscapeKey';

interface UpdateInfo {
  latestVersion: string;
  currentVersion: string;
}

type Phase = 'idle' | 'loading' | 'installing' | 'failed';

/**
 * Update-Hinweis fuer alle Systeme. Findet der Updater ein signiertes Paket
 * (tauri-plugin-updater, eigener Schluessel, unabhaengig von Apple), laeuft
 * das Update per Klick. Sonst oder nach einem Fehler: Anleitung von Hand.
 */
export function UpdateChecker() {
  const [update, setUpdate] = useState<Update | null>(null);
  const [phase, setPhase] = useState<Phase>('idle');
  const [percent, setPercent] = useState<number | null>(null);
  const [updateInfo, setUpdateInfo] = useState<UpdateInfo | null>(null);
  const [showDialog, setShowDialog] = useState(false);
  const { t } = useLanguage();
  const busy = phase === 'loading' || phase === 'installing';
  useEscapeKey(() => setShowDialog(false), showDialog && !busy);

  useEffect(() => {
    checkForUpdates();
  }, []);

  async function checkForUpdates() {
    // Lokaler Vorschau-Build: kein Hinweis auf Produktions-Updates
    if (import.meta.env.VITE_FT_PREVIEW === '1') return;
    try {
      const currentVersion = await getVersion();

      try {
        const found = await check();
        if (found) {
          setUpdate(found);
          setUpdateInfo({ latestVersion: found.version, currentVersion });
          setShowDialog(true);
          return;
        }
      } catch (err) {
        console.warn('[UpdateChecker] Updater nicht nutzbar, nur Hinweis:', err);
      }

      console.log('[UpdateChecker] Current version:', currentVersion);

      let latestVersion: string = '';

      // Methode 1: Versuche GitHub API für Releases zu nutzen
      try {
        console.log('[UpdateChecker] Trying GitHub API...');
        const response = await fetch(
          'https://api.github.com/repos/FrameSphere/FrameTrain-Releases/releases/latest',
          {
            headers: { 'Accept': 'application/json' },
            cache: 'no-store'
          }
        );

        if (response.ok) {
          const data = await response.json();
          latestVersion = (data.tag_name as string)?.replace(/^v/, '') ?? '';
          console.log('[UpdateChecker] Latest version from GitHub API:', latestVersion);
        }
      } catch (err) {
        console.warn('[UpdateChecker] GitHub API fehlgeschlagen, versuche alternatives Verfahren:', err);
      }

      // Methode 2: Fallback zu latest.json
      if (!latestVersion) {
        try {
          console.log('[UpdateChecker] Trying latest.json...');
          const response = await fetch(
            'https://github.com/FrameSphere/FrameTrain-Releases/releases/latest/download/latest.json',
            {
              headers: { 'Accept': 'application/json' },
              cache: 'no-store'
            }
          );

          if (response.ok) {
            const data = await response.json();
            latestVersion = (data.version as string)?.replace(/^v/, '') ?? '';
            console.log('[UpdateChecker] Latest version from latest.json:', latestVersion);
          }
        } catch (err) {
          console.warn('[UpdateChecker] latest.json nicht erreichbar:', err);
        }
      }

      if (!latestVersion) {
        console.warn('[UpdateChecker] Keine Versionsinformation verfügbar');
        return;
      }

      if (compareVersions(latestVersion, currentVersion) > 0) {
        console.log('[UpdateChecker] Update verfügbar:', latestVersion, '>', currentVersion);
        setUpdateInfo({ latestVersion, currentVersion });
        setShowDialog(true);
      } else {
        console.log('[UpdateChecker] App ist aktuell:', currentVersion);
      }
    } catch (error) {
      console.error('[UpdateChecker] Fehler beim Update-Check:', error);
    }
  }

  async function installUpdate() {
    if (!update || busy) return;
    setPhase('loading');
    setPercent(null);
    let total = 0;
    let loaded = 0;
    try {
      await update.downloadAndInstall((event) => {
        if (event.event === 'Started') total = event.data.contentLength ?? 0;
        else if (event.event === 'Progress') {
          loaded += event.data.chunkLength;
          if (total > 0) setPercent(Math.min(100, Math.round((loaded / total) * 100)));
        } else setPhase('installing');
      });
      await relaunch();
    } catch (err) {
      console.error('[UpdateChecker] Update fehlgeschlagen:', err);
      setPhase('failed');
    }
  }

  function compareVersions(v1: string, v2: string): number {
    const parts1 = v1.split('.').map(Number);
    const parts2 = v2.split('.').map(Number);
    for (let i = 0; i < Math.max(parts1.length, parts2.length); i++) {
      const p1 = parts1[i] || 0;
      const p2 = parts2[i] || 0;
      if (p1 > p2) return 1;
      if (p1 < p2) return -1;
    }
    return 0;
  }

  function openDashboard() {
    openUrl('https://frame-train.com/dashboard').catch((err) => {
      console.error('Failed to open URL:', err);
      // Fallback: Versuche window.open als Backup
      window.open('https://frame-train.com/dashboard', '_blank');
    });
  }

  if (!showDialog || !updateInfo) return null;

  return (
    <div
      className="fixed inset-0 flex items-center justify-center z-[9999]"
      style={{ background: 'rgba(0,0,0,0.75)', backdropFilter: 'blur(8px)' }}
    >
      <div className="bg-slate-900 border border-white/10 rounded-2xl shadow-2xl w-full max-w-md mx-4 overflow-hidden">
        {/* Warnstreifen */}
        <div className="h-1 bg-gradient-to-r from-red-500 to-red-500" />

        <div className="p-6">
          {/* Header */}
          <div className="flex items-start gap-4 mb-5">
            <div className="w-10 h-10 rounded-full bg-orange-500/20 border border-orange-500/40 flex items-center justify-center flex-shrink-0 mt-0.5">
              <svg className="w-5 h-5 text-orange-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
              </svg>
            </div>
            <div>
              <h2 className="text-white font-semibold text-lg leading-tight">
                {t('updateChecker.title')}
              </h2>
              <p className="text-gray-400 text-sm mt-1">
                {t('updateChecker.versionAvailable').replace('{version}', updateInfo.latestVersion)}
              </p>
            </div>
          </div>

          {/* Versions-Info */}
          <div className="bg-white/5 border border-white/10 rounded-xl p-4 mb-4 flex justify-between text-sm">
            <div className="text-center">
              <p className="text-gray-500 text-xs mb-1">{t('updateChecker.installedLabel')}</p>
              <p className="font-mono text-gray-300">v{updateInfo.currentVersion}</p>
            </div>
            <div className="flex items-center text-gray-600">→</div>
            <div className="text-center">
              <p className="text-gray-500 text-xs mb-1">{t('updateChecker.newLabel')}</p>
              <p className="font-mono text-green-400 font-semibold">v{updateInfo.latestVersion}</p>
            </div>
          </div>

          {update && phase !== 'failed' ? (
            <>
              <p className="text-gray-300 text-sm leading-relaxed mb-5" aria-live="polite">
                {phase === 'loading'
                  ? `${t('updateChecker.loading')}${percent === null ? '' : ` ${percent} %`}`
                  : phase === 'installing'
                    ? t('updateChecker.installing')
                    : t('updateChecker.autoText')}
              </p>
              {busy && (
                <div className="h-1.5 rounded-full bg-white/10 overflow-hidden mb-5">
                  <div
                    className="h-full bg-blue-500 transition-[width] duration-200"
                    style={{ width: `${phase === 'installing' ? 100 : percent ?? 5}%` }}
                  />
                </div>
              )}
              <div className="flex gap-3">
                <button
                  onClick={installUpdate}
                  disabled={busy}
                  className="flex-1 py-2.5 px-4 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 rounded-xl text-white text-sm font-semibold transition-all"
                >
                  {t('updateChecker.updateNow')}
                </button>
                <button
                  onClick={() => setShowDialog(false)}
                  disabled={busy}
                  className="flex-1 py-2.5 px-4 bg-white/5 hover:bg-white/10 disabled:opacity-50 border border-white/10 rounded-xl text-gray-300 text-sm font-medium transition-all"
                >
                  {t('updateChecker.later')}
                </button>
              </div>
            </>
          ) : (
            <>
              {phase === 'failed' && (
                <p className="text-orange-300 text-sm leading-relaxed mb-4" role="alert">
                  {t('updateChecker.failed')}
                </p>
              )}
            {/* Nachricht */}
            <div className="bg-red-500/10 border border-red-500/30 rounded-xl p-4 mb-5">
              <p className="text-red-300 text-sm leading-relaxed">
                <strong>{t('updateChecker.warningText1')}</strong> {t('updateChecker.warningText2')}
              </p>
            </div>

            {/* Update-Anleitung */}
            <div className="bg-blue-500/10 border border-blue-500/20 rounded-xl p-4 mb-5">
              <p className="text-blue-300 font-semibold text-sm mb-3">{t('updateChecker.guideTitle')}</p>
              <ol className="text-gray-300 text-xs space-y-1.5 ml-4 list-decimal">
                <li>{t('updateChecker.step1')}</li>
                <li>{t('updateChecker.step2')}
                  <div className="mt-1 p-2 bg-black/30 rounded text-gray-400 font-mono text-[10px]">
                    {t('updateChecker.step2detail')}
                  </div>
                </li>
                <li>{t('updateChecker.step3')}
                  <div className="mt-1 p-2 bg-black/30 rounded text-gray-400 font-mono text-[10px]">
                    {t('updateChecker.step3detail')}
                  </div>
                </li>
                <li>{t('updateChecker.step4')}</li>
              </ol>
            </div>

            {/* Download Link */}
            <div className="bg-white/5 rounded-xl p-4 mb-5 text-center">
              <p className="text-gray-400 text-xs mb-2">{t('updateChecker.downloadLabel')}</p>
              <p
                className="text-blue-400 underline cursor-pointer hover:text-blue-300 transition-colors text-sm font-semibold"
                onClick={openDashboard}
              >
                frame-train.com/dashboard
              </p>
            </div>

            {/* Buttons */}
            <div className="flex gap-3">
              <button
                onClick={openDashboard}
                className="flex-1 py-2.5 px-4 bg-blue-600 hover:bg-blue-500 rounded-xl text-white text-sm font-semibold transition-all"
              >
                {t('updateChecker.dashboardButton')}
              </button>
              <button
                onClick={() => setShowDialog(false)}
                className="flex-1 py-2.5 px-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-xl text-gray-300 text-sm font-medium transition-all"
              >
                {t('updateChecker.closeButton')}
              </button>
            </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
