// Anmeldung ueber den Browser: Knopf, Wartezustand mit Code, Ergebnis.
// Der Ablauf selbst steht in auth/useBrowserLogin.ts.

import { useEffect, useRef } from 'react';
import { Copy, ExternalLink } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { useBrowserLogin, type BrowserLoginFlow, type Phase } from '../auth/useBrowserLogin';
import { LoginAlert, LoginSpinner, QUIET_BUTTON, SECONDARY_BUTTON, usePrimaryButton } from './LoginFrame';

/** Warten auf den Browser: Code, Link als Ausweg, erneut oeffnen, abbrechen. */
export function BrowserLoginWaiting({ flow, title, text, status }: {
  flow: BrowserLoginFlow;
  /** Ohne: die Ansicht drumherum sagt es schon */
  title?: string;
  text?: string;
  status: string;
}) {
  const { t } = useLanguage();
  const { login, offline, copied, cancel, reopen, copyLink } = flow;
  // Der gedrueckte Knopf ist weg; Tastatur nicht verlieren
  const reopenButton = useRef<HTMLButtonElement>(null);
  useEffect(() => { reopenButton.current?.focus(); }, []);
  if (!login) return null;
  return (
    <div className="ft-sheet rounded-[20px] p-8" onKeyDown={e => { if (e.key === 'Escape') void cancel(); }}>
      {title && <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-1">{title}</h2>}
      {text && <p className="text-sm text-gray-400 mb-5">{text}</p>}

      <div
        role="group"
        aria-label={t('login.browser.codeLabel', { code: login.userCode.split('').join(' ') })}
        className="mb-5 py-5 rounded-xl bg-white/5 border border-white/10 text-center font-mono font-medium text-[32px] leading-none tracking-[0.08em] text-white select-text"
      >
        {login.userCode}
      </div>

      <div role="status" className="mb-5 flex items-center justify-center gap-2 text-sm text-gray-300">
        {!offline && <LoginSpinner />}
        {offline ? t('login.browser.waitOffline') : status}
      </div>

      {!login.opened && (
        <div role="alert" className="mb-4 p-3 rounded-lg border border-white/10 bg-white/5 text-sm text-gray-300">
          <p>{t('login.browser.notOpened')}</p>
          <p className="mt-2 font-mono text-xs text-white break-all select-text">{login.verificationUrl}</p>
          <button type="button" onClick={() => { void copyLink(); }} className="mt-2 inline-flex items-center gap-1.5 text-xs text-gray-300 hover:text-white underline underline-offset-2">
            <Copy className="w-3.5 h-3.5" aria-hidden="true" />
            {copied ? t('login.browser.linkCopied') : t('login.browser.copyLink')}
          </button>
        </div>
      )}

      <button ref={reopenButton} type="button" onClick={() => { void reopen(); }} className={SECONDARY_BUTTON}>
        <ExternalLink className="w-4 h-4" aria-hidden="true" />
        {t('login.browser.reopen')}
      </button>
      <button type="button" onClick={() => { void cancel(); }} className={`${QUIET_BUTTON} mt-2`}>
        {t('login.browser.cancel')}
      </button>
    </div>
  );
}

interface Props {
  /** Bestaetigt und gespeichert: App prueft den Schluessel und meldet an. */
  onApproved: (apiKey: string) => Promise<void>;
  /** Zum alten Weg (Zugangsschluessel, Business-Platz) */
  onUseKey: () => void;
  /** Link frametrain://login: starten wie ein Klick auf den Knopf */
  autoStart?: boolean;
  onAutoStart?: () => void;
}

export default function BrowserLogin({ onApproved, onUseKey, autoStart = false, onAutoStart }: Props) {
  const { t } = useLanguage();
  const primary = usePrimaryButton();
  const flow = useBrowserLogin(onApproved);
  const { phase, error, start } = flow;
  const mainButton = useRef<HTMLButtonElement>(null);

  // Zurueck aus dem Warten: Tastatur nicht verlieren
  const previous = useRef<Phase>('idle');
  useEffect(() => {
    if (phase === 'idle' && previous.current !== 'idle') mainButton.current?.focus();
    previous.current = phase;
  }, [phase]);

  useEffect(() => {
    if (!autoStart) return;
    onAutoStart?.();
    if (phase === 'idle' ) void start();
    // start ist pro Render neu; es zaehlt nur der Wunsch selbst
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoStart]);

  if (phase === 'waiting') {
    return (
      <BrowserLoginWaiting
        flow={flow}
        title={t('login.browser.waitTitle')}
        text={t('login.browser.waitText')}
        status={t('login.browser.waiting')}
      />
    );
  }

  const busy = phase !== 'idle';
  return (
    <>
      <div className="ft-sheet rounded-[20px] p-8">
        <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-1">{t('login.title')}</h2>
        <p className="text-sm text-gray-400 mb-6">{t('login.browser.intro')}</p>
        {error && <LoginAlert>{error}</LoginAlert>}
        <button ref={mainButton} type="button" autoFocus onClick={() => { void start(); }} disabled={busy} className={primary}>
          {busy
            ? <><LoginSpinner />{t(phase === 'finishing' ? 'login.submitting' : 'login.browser.starting')}</>
            : <>{t('login.browser.submit')}<ExternalLink className="w-4 h-4" aria-hidden="true" /></>}
        </button>
      </div>
      <button type="button" onClick={onUseKey} disabled={busy} className={`${QUIET_BUTTON} mt-4`}>
        {t('login.browser.useKey')}
      </button>
    </>
  );
}
