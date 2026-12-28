// War auf diesem Computer schon einmal jemand angemeldet? Davon haengt ab, ob nach
// der Einrichtung der Uebergang zum Konto kommt oder die normale Anmeldung. Der
// Vermerk ueberlebt das Abmelden.

import { AUTO_REPORTING_KEY } from '../utils/errorReport';

const KEY = 'ft_account_known';

/**
 * Bis 1.15 gab es den Vermerk nicht. Wer sich damals abgemeldet hat, ist an dem
 * zu erkennen, was pro Konto liegen bleibt: Eintraege mit der Nutzer-ID am Ende
 * und der aus dem Konto uebernommene Schalter fuer Fehlerberichte.
 */
const PER_ACCOUNT = /^(ft|synapse)_.*_[A-Za-z0-9-]{20,}$/;

export function hasSignedInBefore(): boolean {
  try {
    if (localStorage.getItem(KEY) || localStorage.getItem(AUTO_REPORTING_KEY)) return true;
    for (let i = 0; i < localStorage.length; i++) {
      if (PER_ACCOUNT.test(localStorage.key(i) ?? '')) return true;
    }
  } catch { /* ohne Speicher wie beim ersten Mal */ }
  return false;
}

export function rememberSignIn(): void {
  try { localStorage.setItem(KEY, '1'); } catch { /* dann kommt der Uebergang noch einmal */ }
}
