// Hilfe auf den Fehlerseiten der Einrichtung: was los ist, was hilft, was genau
// gemeldet wurde, und ein Weg, uns das Problem zu schicken.

import { useState } from 'react';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import { AlertCircle, Check, Copy, Download } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { sendAppErrorReport, type AppErrorReport } from '../../utils/errorReport';
import ReportPreview from '../ReportPreview';
import { linuxCommand, osOf, PYTHON_DOWNLOAD, withoutHome, type SetupCause } from './setupCause';

interface Props {
  cause: SetupCause;
  /** Technischer Text aus dem Backend */
  message: string;
  platform?: string;
  pythonVersion?: string | null;
  /** Wo es passiert ist, fuer die Meldung */
  step: 'check' | 'base' | 'groups';
  /** Angaben zum Rechner fuer die Meldung */
  system?: Record<string, unknown>;
}

export default function SetupHelp({ cause, message, platform, pythonVersion, step, system }: Props) {
  const { t } = useLanguage();
  const os = osOf(platform);
  const python = cause === 'python' || cause === 'venv';
  const command = python && os === 'linux' ? linuxCommand(cause, pythonVersion) : null;
  const download = python && os !== 'linux' ? PYTHON_DOWNLOAD[os] : null;
  const text = python ? `firstLaunch.help.${cause}.${os}` : `firstLaunch.help.${cause}.text`;

  const [copied, setCopied] = useState(false);
  const [report, setReport] = useState<'idle' | 'preview' | 'sending' | 'sent' | 'failed'>('idle');

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(command!);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch { /* Befehl steht sichtbar daneben */ }
  };

  const payload: AppErrorReport = {
    error_type: `setup:${cause}`,
    title: `Setup (${step}): ${cause}`,
    message: withoutHome(message) || cause,
    screen: 'first-launch',
    details: Object.entries({ step, ...system }).map(([k, v]) => `${k}: ${v ?? '–'}`).join('\n'),
  };
  const send = async () => {
    setReport('sending');
    setReport(await sendAppErrorReport(payload).then(ok => (ok ? 'sent' : 'failed'), () => 'failed' as const));
  };

  return (
    <div className="space-y-4 text-left">
      <div className="ft-card p-5" role="alert">
        <h2 className="flex items-center gap-2 text-[17px] font-semibold text-white">
          <AlertCircle className="w-5 h-5 flex-none text-amber-400" aria-hidden="true" />
          {t(`firstLaunch.help.${cause}.title`)}
        </h2>
        <p className="mt-2 text-sm text-gray-300 leading-relaxed">{t(text)}</p>

        {download && (
          <button type="button" onClick={() => { void openUrl(download).catch(() => {}); }} className="ft-btn ft-btn-primary ft-setup-btn mt-4">
            <Download className="w-4 h-4" aria-hidden="true" />{t('firstLaunch.help.downloadPython')}
          </button>
        )}
        {command && (
          <div className="mt-4 flex items-center gap-2 rounded-[10px] border pl-3 pr-1.5 py-1.5" style={{ borderColor: 'var(--ft-line)', background: 'var(--ft-panel)' }}>
            <code className="flex-1 min-w-0 text-sm text-gray-300 break-words select-text">{command}</code>
            <button type="button" onClick={() => { void copy(); }} className="ft-btn ft-btn-ghost">
              {copied ? <Check className="w-4 h-4" aria-hidden="true" /> : <Copy className="w-4 h-4" aria-hidden="true" />}
              {t(copied ? 'firstLaunch.help.copied' : 'firstLaunch.help.copy')}
            </button>
          </div>
        )}
        {message && (
          <details className="mt-4 text-sm text-gray-400">
            <summary className="cursor-pointer">{t('firstLaunch.help.details')}</summary>
            <p className="mt-2 font-mono text-xs break-words whitespace-pre-wrap select-text">{message}</p>
          </details>
        )}
      </div>

      {report === 'preview' ? (
        <ReportPreview report={payload} onConfirm={() => { void send(); }} onCancel={() => setReport('idle')} />
      ) : (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-gray-400">
          {report === 'idle' && (
            <button type="button" onClick={() => setReport('preview')} className="underline underline-offset-4 hover:text-white">
              {t('firstLaunch.help.report')}
            </button>
          )}
          <p role="status">
            {report === 'sending' && t('firstLaunch.help.reportSending')}
            {report === 'sent' && t('firstLaunch.help.reportSent')}
            {report === 'failed' && t('firstLaunch.help.reportFailed')}
          </p>
          {report === 'failed' && (
            <button type="button" onClick={() => { void send(); }} className="underline underline-offset-4 hover:text-white">
              {t('firstLaunch.plugins.retry')}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
