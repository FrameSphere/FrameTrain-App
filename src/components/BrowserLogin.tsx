// Anmeldung ueber den Browser: Knopf, Wartezustand mit Code, Ergebnis.
// Den geheimen deviceCode kennt nur das Rust-Backend (device_login.rs).

import { useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Copy, ExternalLink } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { minutes, parseLoginFailure } from '../auth/loginErrors';
import { LoginAlert, LoginSpinner, QUIET_BUTTON, SECONDARY_BUTTON, usePrimaryButton } from './LoginFrame';

interface Started {
  id: number;
  userCode: string;
  verificationUrl: string;
  opened: boolean;
}

interface Result {
  status: 'approved' | 'denied' | 'expired' | 'cancelled';
  apiKey?: string;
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

type Phase = 'idle' | 'starting' | 'waiting' | 'finishing';

export default function BrowserLogin({ onApproved, onUseKey, autoStart = false, onAutoStart }: Props) {
  const { t, language } = useLanguage();
  const primary = usePrimaryButton();
  const [phase, setPhase] = useState<Phase>('idle');
  const [login, setLogin] = useState<Started | null>(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [offline, setOffline] = useState(false);
  // Nummer des laufenden Versuchs; ein aelterer darf nichts mehr anzeigen.
  const run = useRef(0);
  const active = useRef(false);
  const mainButton = useRef<HTMLButtonElement>(null);
  const reopenButton = useRef<HTMLButtonElement>(null);

  const finish = useCallback((message = '') => {
    active.current = false;
    setLogin(null);
    setError(message);
    setPhase('idle');
  }, []);

  // Fenster zu, andere Maske: nicht im Hintergrund weiterfragen
  useEffect(() => () => {
    run.current += 1;
    if (active.current) void invoke('browser_login_cancel').catch(() => {});
    active.current = false;
  }, []);

  // Der gedrueckte Knopf verschwindet beim Wechsel; Tastatur nicht verlieren
  const previous = useRef<Phase>('idle');
  useEffect(() => {
    if (phase === 'waiting') reopenButton.current?.focus();
    if (phase === 'idle' && previous.current !== 'idle') mainButton.current?.focus();
    previous.current = phase;
  }, [phase]);

  useEffect(() => {
    if (phase !== 'waiting') return;
    const update = () => setOffline(navigator.onLine === false);
    update();
    window.addEventListener('online', update);
    window.addEventListener('offline', update);
    return () => {
      window.removeEventListener('online', update);
      window.removeEventListener('offline', update);
    };
  }, [phase]);

  const start = async () => {
    const me = ++run.current;
    active.current = true;
    setError('');
    setCopied(false);
    setPhase('starting');
    try {
      const started = await invoke<Started>('browser_login_start', { locale: language });
      if (me !== run.current) return;
      setLogin(started);
      setPhase('waiting');
      const result = await invoke<Result>('browser_login_wait', { id: started.id });
      if (me !== run.current) return;
      active.current = false;
      if (result.status === 'approved' && result.apiKey) {
        setPhase('finishing');
        await onApproved(result.apiKey);
        if (me === run.current) finish();
      } else if (result.status === 'cancelled') {
        finish();
      } else {
        finish(t(`login.browser.errors.${result.status === 'denied' ? 'denied' : 'expired'}`));
      }
    } catch (err) {
      if (me !== run.current) return;
      const f = parseLoginFailure(err);
      switch (f.code) {
        case 'cancelled': finish(); break;
        case 'offline': case 'storage': finish(t(`login.browser.errors.${f.code}`)); break;
        case 'rate_limited': finish(t('login.browser.errors.rate_limited', { count: minutes(f.retryAfter) })); break;
        default: finish(t('login.browser.errors.server'));
      }
    }
  };

  useEffect(() => {
    if (!autoStart) return;
    onAutoStart?.();
    if (phase === 'idle' && !active.current) void start();
    // start ist pro Render neu; es zaehlt nur der Wunsch selbst
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoStart]);

  const cancel = async () => {
    const stopped = await invoke<boolean>('browser_login_cancel').catch(() => true);
    // false: die Bestaetigung war schneller, die Anmeldung laeuft gerade durch
    if (stopped === false) return;
    run.current += 1;
    finish();
  };

  const reopen = async () => {
    const opened = await invoke<boolean>('browser_login_reopen').catch(() => false);
    setLogin(l => (l ? { ...l, opened } : l));
  };

  const copyLink = async () => {
    if (!login) return;
    try {
      await navigator.clipboard.writeText(login.verificationUrl);
      setCopied(true);
    } catch { /* der Link steht daneben und laesst sich markieren */ }
  };

  if (phase === 'waiting' && login) {
    return (
      <div className="ft-sheet rounded-[20px] p-8" onKeyDown={e => { if (e.key === 'Escape') void cancel(); }}>
        <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-1">{t('login.browser.waitTitle')}</h2>
        <p className="text-sm text-gray-400 mb-5">{t('login.browser.waitText')}</p>

        <div
          role="group"
          aria-label={t('login.browser.codeLabel', { code: login.userCode.split('').join(' ') })}
          className="mb-5 py-5 rounded-xl bg-white/5 border border-white/10 text-center font-mono font-medium text-[32px] leading-none tracking-[0.08em] text-white select-text"
        >
          {login.userCode}
        </div>

        <div role="status" className="mb-5 flex items-center justify-center gap-2 text-sm text-gray-300">
          {!offline && <LoginSpinner />}
          {offline ? t('login.browser.waitOffline') : t('login.browser.waiting')}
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
