import { describe, it, expect } from 'vitest';
import { accessIsGone, issueKind, minutes, parseLoginFailure } from '../loginErrors';

const fail = (code: string) => parseLoginFailure(JSON.stringify({ code, message: 'm' }));

describe('Anmeldefehler', () => {
  it('nur invalid_key und device_mismatch duerfen gespeicherte Daten loeschen', () => {
    expect(accessIsGone(fail('invalid_key'))).toBe(true);
    expect(accessIsGone(fail('device_mismatch'))).toBe(true);
    for (const c of ['access_expired', 'password_required', 'wrong_password', 'rate_limited', 'offline', 'server', 'storage', 'neu']) {
      expect(accessIsGone(fail(c)), c).toBe(false);
    }
    expect(accessIsGone(parseLoginFailure('invalid_key'))).toBe(false);
  });

  it('liest Klartext, Fehlerobjekte und kaputtes JSON', () => {
    expect(parseLoginFailure('Falsches Passwort')).toEqual({ code: null, message: 'Falsches Passwort', retryAfter: null, seat: false });
    expect(parseLoginFailure(new Error('x')).message).toBe('x');
    expect(parseLoginFailure('{kaputt').code).toBeNull();
    expect(parseLoginFailure(undefined).message).toBe('');
    expect(issueKind(fail('offline'))).toBe('offline');
    expect(issueKind(fail('wrong_password'))).toBeNull();
  });

  it('rundet die Wartezeit auf', () => {
    expect([minutes(null), minutes(5), minutes(61)]).toEqual([1, 1, 2]);
  });
});
