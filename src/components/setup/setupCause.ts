// Woran ist die Einrichtung gescheitert? Danach richtet sich die Hilfe auf der
// Fehlerseite. Der technische Text aus dem Backend steht immer mit dabei.

export type SetupCause = 'python' | 'venv' | 'disk' | 'offline' | 'blocked' | 'other';

interface Check {
  python_found: boolean;
  python_version_ok: boolean;
  pip_found: boolean;
  free_gb: number;
  free_gb_ok: boolean;
}

export function causeOfCheck(c: Check): SetupCause {
  if (!c.python_found || !c.python_version_ok) return 'python';
  if (!c.pip_found) return 'venv';
  if (!c.free_gb_ok && c.free_gb > 0) return 'disk';
  return 'other';
}

export function causeOfError(message: string): SetupCause {
  const m = message.toLowerCase();
  if (/python wurde nicht gefunden|python [\d.]+ ist zu alt|python .*(not installed|nicht installiert)/.test(m)) return 'python';
  if (/modul venv|ensurepip/.test(m)) return 'venv';
  if (/no space left|errno 28|not enough space|disk full|zu wenig speicherplatz/.test(m)) return 'disk';
  if (/keine verbindung|connection|timed out|temporary failure in name resolution|ssl/.test(m)) return 'offline';
  if (/permission denied|access is denied|zugriff verweigert|winerror 5\b|winerror 32\b|errno 13/.test(m)) return 'blocked';
  return 'other';
}

export type Os = 'mac' | 'windows' | 'linux';

/** `platform` kommt aus dem System-Check ("macos/aarch64"); ohne ihn der Browser. */
export function osOf(platform: string | undefined): Os {
  const p = (platform || navigator.platform || '').toLowerCase();
  if (p.includes('mac')) return 'mac';
  return p.includes('win') ? 'windows' : 'linux';
}

// Feste Version statt der Download-Seite: deren grosser Knopf fuehrt zu einem
// Python, das neuer ist als alles, womit FrameTrain getestet ist.
const PYTHON = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10';
export const PYTHON_DOWNLOAD: Record<'mac' | 'windows', string> = {
  mac: `${PYTHON}-macos11.pkg`,
  windows: `${PYTHON}-amd64.exe`,
};

export function linuxCommand(cause: SetupCause, version?: string | null): string {
  const minor = cause === 'venv' ? version?.match(/^3\.\d+/)?.[0] : null;
  return minor ? `sudo apt install python${minor}-venv` : 'sudo apt install python3 python3-venv';
}

/** Pfade enthalten oft den Namen der Person; der geht uns nichts an. */
export function withoutHome(text: string): string {
  return text.replace(/(\/Users\/|\/home\/|[A-Za-z]:\\+Users\\+)[^/\\\s"']+/g, '$1…');
}
