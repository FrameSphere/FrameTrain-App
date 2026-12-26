// Die gespeicherte Anmeldung ist noch da, laesst sich aber gerade nicht nutzen:
// Abo beendet, kein Netz, Server gestoert. Nichts davon loescht Daten.

import { useState } from 'react';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import { ExternalLink } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { minutes, PAYMENT_URL, type AccessIssueKind } from '../auth/loginErrors';
import LoginFrame, { LoginSpinner, QUIET_BUTTON, SECONDARY_BUTTON, usePrimaryButton } from './LoginFrame';

interface Props {
  kind: AccessIssueKind;
  /** Ergebnis des letzten "Erneut pruefen" auf dem Abo-Bildschirm */
  note?: AccessIssueKind | null;
  retryAfter?: number | null;
  /** Business-Platz: hier zahlt der Team-Inhaber, also kein Knopf zur Zahlung */
  seat?: boolean;
  onRetry: () => Promise<void>;
  onOtherLogin: () => void;
}

export default function AccessIssue({ kind, note = null, retryAfter = null, seat = false, onRetry, onOtherLogin }: Props) {
  const { t } = useLanguage();
  const primary = usePrimaryButton();
  const [busy, setBusy] = useState(false);
  const expired = kind === 'access_expired';
  const pay = expired && !seat;
  const count = minutes(retryAfter);

  const retry = async () => {
    setBusy(true);
    try { await onRetry(); } finally { setBusy(false); }
  };

  return (
    <LoginFrame>
      <div className="ft-sheet rounded-[20px] p-8">
        <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-1">{t(`login.issue.${kind}.title`)}</h2>
        <p className="text-sm text-gray-400">{expired && seat ? t('login.issue.access_expired.seatText') : t(`login.issue.${kind}.text`, { count })}</p>
        {/* Bereich steht immer da, damit Screenreader die Aenderung vorlesen */}
        <p role="status" className={note && !busy ? 'mt-4 text-sm text-gray-300' : 'sr-only'}>
          {note && !busy ? t(note === 'access_expired' && seat ? 'login.issue.note.seat' : `login.issue.note.${note}`, { count }) : ''}
        </p>
        <div className="mt-6 space-y-2">
          {pay && (
            <button type="button" autoFocus onClick={() => { void openUrl(PAYMENT_URL).catch(() => {}); }} className={primary}>
              {t('login.issue.activate')}<ExternalLink className="w-4 h-4" aria-hidden="true" />
            </button>
          )}
          <button type="button" autoFocus={!pay} onClick={() => { void retry(); }} disabled={busy} className={pay ? SECONDARY_BUTTON : primary}>
            {busy ? <><LoginSpinner />{t('login.issue.checking')}</> : t(expired ? 'login.issue.recheck' : 'login.issue.retry')}
          </button>
        </div>
      </div>
      <button type="button" onClick={onOtherLogin} disabled={busy} className={`${QUIET_BUTTON} mt-4`}>
        {t('login.issue.otherLogin')}
      </button>
    </LoginFrame>
  );
}
