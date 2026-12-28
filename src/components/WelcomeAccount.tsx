// Uebergang von der Ersteinrichtung zum Konto. Kommt nur, solange in dieser App
// noch nie jemand angemeldet war (auth/signedInBefore.ts), auch nach einem Neustart.
// Zeigt, was erledigt ist, und den letzten Schritt: das Konto im Browser.

import { useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Check, ExternalLink } from 'lucide-react';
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
