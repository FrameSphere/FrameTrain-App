// Ablauf der Anmeldung ueber den Browser: Code holen, warten, Ergebnis. Genutzt von
// der Anmeldemaske und vom Uebergang nach der Einrichtung.
// Den geheimen deviceCode kennt nur das Rust-Backend (device_login.rs).

import { useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { useLanguage } from '../contexts/LanguageContext';
import { minutes, parseLoginFailure } from './loginErrors';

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

export type Phase = 'idle' | 'starting' | 'waiting' | 'finishing';

/** `onApproved`: bestaetigt und gespeichert, die App prueft den Schluessel und meldet an. */
export function useBrowserLogin(onApproved: (apiKey: string) => Promise<void>) {
  const { t, language } = useLanguage();
  const [phase, setPhase] = useState<Phase>('idle');
  const [login, setLogin] = useState<Started | null>(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const [offline, setOffline] = useState(false);
  // Nummer des laufenden Versuchs; ein aelterer darf nichts mehr anzeigen.
  const run = useRef(0);
  const active = useRef(false);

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

  const start = async (newAccount = false) => {
    const me = ++run.current;
    active.current = true;
    setError('');
    setCopied(false);
    setPhase('starting');
    try {
      const started = await invoke<Started>('browser_login_start', { locale: language, ...(newAccount ? { newAccount } : {}) });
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
        finish(newAccount && result.status === 'expired'
          ? t('login.welcome.expired')
          : t(`login.browser.errors.${result.status === 'denied' ? 'denied' : 'expired'}`));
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

  return { phase, login, error, copied, offline, start, cancel, reopen, copyLink };
}

export type BrowserLoginFlow = ReturnType<typeof useBrowserLogin>;
