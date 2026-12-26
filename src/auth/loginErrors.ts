// Fehler der Anmeldung. Das Rust-Backend schickt sie als JSON-Text
// {"code", "message", "retryAfter"}; Codes laut Vertrag mit der Website
// (desktop-login-contract.md) plus die eigenen: offline, server, storage, bad_url.

export type LoginErrorCode =
  | 'invalid_key' | 'device_mismatch' | 'access_expired'
  | 'password_required' | 'wrong_password' | 'rate_limited'
  | 'offline' | 'server' | 'storage' | 'bad_url' | 'cancelled';

const CODES: readonly LoginErrorCode[] = [
  'invalid_key', 'device_mismatch', 'access_expired', 'password_required', 'wrong_password',
  'rate_limited', 'offline', 'server', 'storage', 'bad_url', 'cancelled',
];

export interface LoginFailure {
  /** null = Klartext eines aelteren Servers oder ein unerwarteter Fehler */
  code: LoginErrorCode | null;
  message: string;
  /** Sekunden bis zum naechsten Versuch (nur rate_limited) */
  retryAfter: number | null;
  /** access_expired bei einem Business-Platz: dort zahlt der Team-Inhaber */
  seat: boolean;
}

export function parseLoginFailure(raw: unknown): LoginFailure {
  const text = typeof raw === 'string' ? raw : raw instanceof Error ? raw.message : '';
  if (text.startsWith('{')) {
    try {
      const v = JSON.parse(text);
      const code = CODES.find(c => c === v?.code) ?? null;
      return {
        code,
        message: typeof v?.message === 'string' ? v.message : '',
        retryAfter: typeof v?.retryAfter === 'number' ? v.retryAfter : null,
        seat: v?.seat === true,
      };
    } catch { /* kein JSON */ }
  }
  return { code: null, message: text, retryAfter: null, seat: false };
}

/** Nur hier darf die App die gespeicherte Anmeldung loeschen: Der Server sagt
 *  ausdruecklich, dass es diesen Zugang nicht mehr gibt. */
export function accessIsGone(f: LoginFailure): boolean {
  return f.code === 'invalid_key' || f.code === 'device_mismatch';
}

/** Gruende, bei denen die Anmeldung gespeichert bleibt und ein neuer Versuch hilft. */
export type AccessIssueKind = 'access_expired' | 'offline' | 'server' | 'rate_limited' | 'storage';

export function issueKind(f: LoginFailure): AccessIssueKind | null {
  switch (f.code) {
    case 'access_expired': case 'offline': case 'server': case 'rate_limited': case 'storage':
      return f.code;
    default:
      return null;
  }
}

export function minutes(seconds: number | null): number {
  return Math.max(1, Math.ceil((seconds ?? 60) / 60));
}

export const PAYMENT_URL = 'https://frame-train.com/payment';
