// Uebergang von der Ersteinrichtung zum Konto. Kommt nur, solange in dieser App
// noch nie jemand angemeldet war (auth/signedInBefore.ts), auch nach einem Neustart.
// Zeigt, was erledigt ist, und den letzten Schritt: das Konto im Browser.

import { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Check, ExternalLink, Mail } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { useBrowserLogin, type Phase } from '../auth/useBrowserLogin';
import { BrowserLoginWaiting } from './BrowserLogin';
import { LoginAlert, LoginSpinner } from './LoginFrame';

/** So lange steht "Konto verbunden", bevor die App aufgeht. */
export const CONNECTED_MS = 1800;

const EDGES = ['M28 32L62 50', 'M28 50H62', 'M28 68L62 50'];

/** Logo: setzt sich beim Erscheinen zusammen, beim Verbinden laeuft ein Ring nach aussen. */
function Mark({ connected }: { connected: boolean }) {
  return (
    <svg viewBox="0 0 100 100" width="64" height="64" className="ft-load-mark ft-ready-mark" aria-hidden="true">
      <defs>
        <linearGradient id="ft-ready-tile" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#5559F2" />
          <stop offset="1" stopColor="#3B3ED6" />
        </linearGradient>
      </defs>
      <rect className="ft-load-tile" width="100" height="100" rx="22.5" fill="url(#ft-ready-tile)" />
      <g fill="none" stroke="#FFFFFF" strokeOpacity="0.55" strokeWidth="5" strokeLinecap="round">
        {EDGES.map((d, i) => (
          <path key={d} className="ft-load-edge" style={{ animationDelay: `${0.18 + i * 0.07}s` }} d={d} pathLength={1} />
        ))}
      </g>
      {[32, 50, 68].map((cy, i) => (
        <circle key={cy} className="ft-load-in" style={{ animationDelay: `${i * 0.07}s` }} cx="28" cy={cy} r="7" fill="#FFFFFF" />
      ))}
      {connected && <circle className="ft-ready-ring" cx="62" cy="50" r="17" fill="none" stroke="#FF7A3D" strokeWidth="2.5" />}
      <circle className="ft-ready-out" cx="62" cy="50" r="17" fill="#FF7A3D" />
    </svg>
  );
}

function Step({ index, state, label, note }: { index: number; state: 'done' | 'now' | 'later'; label: string; note: string }) {
  return (
    <li className={`ft-ready-step is-${state}`} style={{ '--i': index } as React.CSSProperties}>
      <span className="ft-ready-dot" aria-hidden="true">{state === 'done' && <Check strokeWidth={3} />}</span>
      <span>{label}</span>
      <span className="ft-ready-note">{note}</span>
    </li>
  );
}

/** Womit die Anmeldung im Browser geht. Nur Hinweis, gewaehlt wird auf der Website. */
function SignInWays({ label, email }: { label: string; email: string }) {
  return (
    <ul className="ft-ready-ways" aria-label={label}>
      <li>
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z" />
          <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z" />
          <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z" />
          <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z" />
        </svg>
        Google
      </li>
      <li>
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path fill="currentColor" d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0 0 24 12c0-6.63-5.37-12-12-12z" />
        </svg>
        GitHub
      </li>
      <li>
        <Mail strokeWidth={1.75} aria-hidden="true" />
        {email}
      </li>
    </ul>
  );
}

interface Props {
  onApproved: (apiKey: string) => Promise<void>;
  /** Business-Plaetze haben kein Website-Konto und brauchen den Zugangsschluessel */
  onUseKey: () => void;
  /** Schluessel geprueft: kurzer Erfolgsmoment, danach oeffnet App.tsx die App */
  connected: boolean;
  /** Link frametrain://login */
  autoStart?: boolean;
  onAutoStart?: () => void;
}

export default function WelcomeAccount({ onApproved, onUseKey, connected, autoStart = false, onAutoStart }: Props) {
  const { t } = useLanguage();
  const flow = useBrowserLogin(onApproved);
  const { phase, error } = flow;
  const [creating, setCreating] = useState(true);
  // null = noch nicht gelesen; bis dahin nichts behaupten
  const [incomplete, setIncomplete] = useState<boolean | null>(null);
  const createButton = useRef<HTMLButtonElement>(null);
  const existingButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    let alive = true;
    invoke<boolean>('is_setup_incomplete').catch(() => false)
      .then(v => { if (alive) setIncomplete(v === true); });
    return () => { alive = false; };
  }, []);

  const begin = (newAccount: boolean) => {
    setCreating(newAccount);
    void flow.start(newAccount);
  };

  // Der Link kommt aus dem Browser: dort gibt es das Konto schon
  useEffect(() => {
    if (!autoStart) return;
    onAutoStart?.();
    if (phase === 'idle') begin(false);
    // begin ist pro Render neu; es zaehlt nur der Wunsch selbst
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoStart]);

  // Abgebrochen oder abgelaufen: Tastatur zurueck auf den benutzten Knopf
  const previous = useRef<Phase>('idle');
  useEffect(() => {
    if (phase === 'idle' && previous.current !== 'idle') (creating ? createButton : existingButton).current?.focus();
    previous.current = phase;
  }, [phase, creating]);

  if (incomplete === null) return <div className="ft-ready" />;

  const [title, text] = connected ? ['connectedTitle', 'connectedText']
    : phase === 'waiting' ? ['waitTitle', creating ? 'waitCreate' : 'waitExisting']
    : incomplete ? ['titleIncomplete', 'textIncomplete'] : ['title', 'text'];
  const busy = phase !== 'idle';
  const spinner = (forNew: boolean) => busy && creating === forNew && <LoginSpinner />;

  return (
    <div className="ft-ready">
      <main className="ft-ready-body">
        <Mark connected={connected} />
        <div role="status">
          <h1>{t(`login.welcome.${title}`)}</h1>
          <p className="ft-ready-text">{t(`login.welcome.${text}`)}</p>
        </div>

        <ol className="ft-ready-steps" aria-label={t('login.welcome.steps')}>
          <Step index={0} state="done" label={t('login.welcome.stepApp')} note={t('login.welcome.done')} />
          <Step index={1} state={incomplete ? 'later' : 'done'}
            label={t(incomplete ? 'login.welcome.stepEnvMissing' : 'login.welcome.stepEnv')}
            note={t(incomplete ? 'login.welcome.later' : 'login.welcome.done')} />
          <Step key={String(connected)} index={connected ? -3 : 2} state={connected ? 'done' : 'now'}
            label={t(connected ? 'login.welcome.stepAccountDone' : 'login.welcome.stepAccount')}
            note={t(connected ? 'login.welcome.done' : 'login.welcome.last')} />
        </ol>

        {!connected && (phase === 'waiting' ? (
          <div className="ft-ready-wait">
            <BrowserLoginWaiting
              flow={flow}
              status={t('login.welcome.waiting')}
            />
          </div>
        ) : (
          <div className="ft-ready-actions">
            {error && <LoginAlert>{error}</LoginAlert>}
            <button ref={createButton} type="button" autoFocus disabled={busy} onClick={() => begin(true)} className="ft-btn ft-btn-primary ft-setup-btn">
              {spinner(true)}
              {t('login.welcome.create')}
              <ExternalLink className="w-4 h-4" aria-hidden="true" />
            </button>
            <SignInWays label={t('login.welcome.ways')} email={t('login.welcome.wayEmail')} />
            <p className="ft-ready-trial">{t('login.welcome.trial')}</p>
            <button ref={existingButton} type="button" disabled={busy} onClick={() => begin(false)} className="ft-ready-link">
              {spinner(false)}
              {t('login.welcome.existing')}
            </button>
            <button type="button" disabled={busy} onClick={onUseKey} className="ft-ready-link is-minor">
              {t('login.browser.useKey')}
            </button>
          </div>
        ))}
      </main>
    </div>
  );
}
