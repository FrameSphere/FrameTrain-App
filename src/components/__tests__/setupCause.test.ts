import { describe, expect, it } from 'vitest';
import { causeOfError, linuxCommand, withoutHome } from '../setup/setupCause';

describe('Ursache einer gescheiterten Einrichtung', () => {
  it.each([
    ['Python wurde nicht gefunden. Installiere Python 3.12', 'python'],
    ['PyTorch konnte nicht installiert werden: Keine Verbindung zum Paketserver.', 'offline'],
    ['ERROR: [Errno 28] No space left on device', 'disk'],
    ['ERROR: [WinError 5] Access is denied', 'blocked'],
    ['ERROR: No matching distribution found for torch', 'other'],
  ])('%s', (message, cause) => { expect(causeOfError(message)).toBe(cause); });

  it('Befehl passt zur Python-Version', () => {
    expect(linuxCommand('venv', '3.11.2')).toBe('sudo apt install python3.11-venv');
    expect(linuxCommand('python', '3.8.1')).toBe('sudo apt install python3 python3-venv');
  });

  it('die Meldung nennt keinen Benutzernamen', () => {
    expect(withoutHome('/Users/erika/x und C:\\Users\\Max\\y')).toBe('/Users/…/x und C:\\Users\\…\\y');
  });
});
