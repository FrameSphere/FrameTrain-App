// Uebergang von der Ersteinrichtung zum Konto: wer ihn sieht, was er oeffnet und
// was nach der Bestaetigung kommt. Die App laeuft echt, das Rust-Backend nicht.

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';

const { mockInvoke, openUrl, listeners } = vi.hoisted(() => ({
  mockInvoke: vi.fn(), openUrl: vi.fn(() => Promise.resolve()), listeners: new Map<string, () => void>(),
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mockInvoke }));
vi.mock('@tauri-apps/api/event', () => ({
  listen: (event: string, fn: () => void) => {
    listeners.set(event, fn);
    return Promise.resolve(() => { listeners.delete(event); });
  },
}));
vi.mock('@tauri-apps/plugin-shell', () => ({ open: openUrl }));
vi.mock('../../mcp/bridge', () => ({ setMcpUser: vi.fn(), startMcpBridge: vi.fn() }));
vi.mock('../../mcp/ApprovalDialog', () => ({ default: () => null }));
vi.mock('../FirstLaunchSetup', () => ({
  default: ({ onComplete }: { onComplete: () => void }) => <button onClick={onComplete}>eingerichtet</button>,
}));
vi.mock('../UpdateChecker', () => ({ UpdateChecker: () => null }));
vi.mock('../TauriAutoUpdater', () => ({ TauriAutoUpdater: () => null }));
vi.mock('../../team/teamApi', () => ({ runAutoShare: vi.fn(() => Promise.resolve(0)) }));
vi.mock('../Dashboard', () => ({
  default: ({ userData, onLogout }: { userData: Record<string, unknown>; onLogout: (e: unknown) => void }) => (
    <div>
      <pre data-testid="user">{JSON.stringify(userData)}</pre>
      <button onClick={onLogout}>raus</button>
    </div>
  ),
}));

import App from '../../App';
import de from '../../locales/de.json';
import { hasSignedInBefore } from '../../auth/signedInBefore';

const W = de.login.welcome;
const L = de.login;
const DEVICE_KEY = 'ft_geraet00000000000000000000';

type Handler = (args: Record<string, unknown>) => unknown;
let backend: Record<string, Handler>;
const calls = (cmd: string) => mockInvoke.mock.calls.filter(c => c[0] === cmd).map(c => c[1]);
const err = (code: string, extra = {}) => Promise.reject(JSON.stringify({ code, message: `Server: ${code}`, ...extra }));

const session = (key: string, device: boolean, extra = {}) => ({
  user_id: 'u1', email: 'a@b.de', logged_in_at: '', terms_accepted: true, terms_updated: false,
  diagnostics_consent: false, team: null, member_name: null, api_key: key, device_key: device, ...extra,
});

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>(r => { resolve = r; });
  return { promise, resolve };
}

beforeEach(() => {
  localStorage.clear();
  openUrl.mockClear();
  backend = {
    check_first_launch: () => false,
    load_config: () => Promise.reject('Keine Konfiguration gefunden'),
    login_user: a => session(a.apiKey as string, a.password === ''),
    browser_login_start: () => ({ id: 7, userCode: 'BCDF-GHJK', verificationUrl: 'https://frame-train.com/de/connect?code=BCDF-GHJK', opened: true }),
    browser_login_wait: () => new Promise(() => {}),
    browser_login_cancel: () => true,
    browser_login_reopen: () => true,
  };
  mockInvoke.mockReset().mockImplementation(async (cmd: string, args: Record<string, unknown> = {}) => backend[cmd]?.(args) ?? null);
});

const button = (name: string) => screen.findByRole('button', { name });
const click = async (name: string) => { const el = await button(name); await act(async () => { fireEvent.click(el); }); };

describe('Uebergang zum Konto', () => {
  it('kommt direkt nach der Einrichtung und fragt vorher nichts beim Server an', async () => {
    backend.check_first_launch = () => true;
    render(<App />);
    await click('eingerichtet');
    expect(await screen.findByRole('heading', { name: W.title })).toBeTruthy();
    expect(screen.getByText(W.stepApp)).toBeTruthy();
    expect(screen.getByText(W.stepEnv)).toBeTruthy();
    expect(screen.getByText(W.trial)).toBeTruthy();
    expect(screen.getByRole('list', { name: W.ways }).textContent).toBe('GoogleGitHubE-Mail');
    expect(document.activeElement).toBe(await button(W.create));
    expect(calls('login_user')).toHaveLength(0);
    expect(calls('browser_login_start')).toHaveLength(0);
  });

  it('kommt nach einem Neustart wieder, solange kein Konto verbunden ist', async () => {
    const first = render(<App />);
    await button(W.create);
    first.unmount();
    render(<App />);
    expect(await button(W.create)).toBeTruthy();
  });

  it('behauptet bei unvollstaendiger Einrichtung nicht, alles sei fertig', async () => {
    backend.is_setup_incomplete = () => true;
    render(<App />);
    expect(await screen.findByRole('heading', { name: W.titleIncomplete })).toBeTruthy();
    expect(screen.getByText(W.stepEnvMissing)).toBeTruthy();
    expect(screen.queryByText(W.stepEnv)).toBeNull();
  });

  it('Konto erstellen: Registrierung im Browser, Code, Erfolg, dann die App', async () => {
    const wait = deferred<object>();
    backend.browser_login_wait = () => wait.promise;
    render(<App />);
    await click(W.create);
    expect(calls('browser_login_start')).toEqual([{ locale: 'de', newAccount: true }]);
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(screen.getByText(W.waitTitle)).toBeTruthy();
    expect(document.activeElement).toBe(await button(L.browser.reopen));

    await act(async () => { wait.resolve({ status: 'approved', apiKey: DEVICE_KEY }); });
    expect(await screen.findByRole('heading', { name: W.connectedTitle })).toBeTruthy();
    expect(screen.queryByTestId('user')).toBeNull();
    const user = await screen.findByTestId('user', {}, { timeout: 4000 });
    expect(JSON.parse(user.textContent!)).toMatchObject({ apiKey: DEVICE_KEY });
    expect(hasSignedInBefore()).toBe(true);
  });

  it('vorhandenes Konto: Browser-Login ohne Registrierung', async () => {
    render(<App />);
    await click(W.existing);
    expect(calls('browser_login_start')).toEqual([{ locale: 'de' }]);
    expect(await screen.findByText(W.waitExisting)).toBeTruthy();
  });

  it('Abbrechen fuehrt zurueck auf den benutzten Knopf', async () => {
    render(<App />);
    await click(W.existing);
    await click(L.browser.cancel);
    expect(calls('browser_login_cancel')).toHaveLength(1);
    await waitFor(() => expect(document.activeElement?.textContent).toBe(W.existing));
  });

  it('laeuft der Code beim Registrieren ab, steht der Weg mit Konto da', async () => {
    backend.browser_login_wait = () => ({ status: 'expired' });
    render(<App />);
    await click(W.create);
    expect((await screen.findByRole('alert')).textContent).toBe(W.expired);
  });

  it('nach dem Abmelden kommt die normale Anmeldung', async () => {
    backend.browser_login_wait = () => ({ status: 'approved', apiKey: DEVICE_KEY });
    render(<App />);
    await click(W.existing);
    await screen.findByTestId('user', {}, { timeout: 4000 });
    await click('raus');
    expect(await button(L.browser.submit)).toBeTruthy();
    expect(screen.queryByText(W.title)).toBeNull();
  });

  it('gespeicherte Anmeldung, die nicht mehr gilt: normale Anmeldung mit Hinweis', async () => {
    backend.load_config = () => JSON.stringify({ api_key: DEVICE_KEY });
    backend.login_user = () => err('invalid_key');
    render(<App />);
    expect(await button(L.browser.submit)).toBeTruthy();
    expect(screen.getByText(L.hint.disconnected)).toBeTruthy();
  });

  it('abgelaufener Zugang bleibt gesperrt, kein Erfolgsmoment', async () => {
    backend.browser_login_wait = () => ({ status: 'approved', apiKey: DEVICE_KEY });
    backend.login_user = () => err('access_expired');
    render(<App />);
    await click(W.existing);
    expect(await screen.findByText(L.issue.access_expired.title)).toBeTruthy();
    expect(screen.queryByText(W.connectedTitle)).toBeNull();
    expect(screen.queryByTestId('user')).toBeNull();
  });

  it('Zugangsschluessel (Business-Platz) bleibt erreichbar', async () => {
    render(<App />);
    await click(L.browser.useKey);
    expect(await screen.findByLabelText(L.apiKey.label)).toBeTruthy();
  });

  it('Link aus dem Browser startet die Anmeldung ohne Registrierung', async () => {
    let wanted = true;
    backend.take_login_link = () => { const w = wanted; wanted = false; return w; };
    render(<App />);
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(calls('browser_login_start')).toEqual([{ locale: 'de' }]);
  });
});

describe('Wer schon einmal angemeldet war', () => {
  it.each([
    ['nichts', [], false],
    ['nur Einstellungen ohne Konto', ['ft_ai_settings', 'ft_language', 'ft_auto_error_reporting_pending', 'ft_training_sessions_anon'], false],
    ['Vermerk', ['ft_account_known'], true],
    ['aeltere Version: Eintrag eines Kontos', ['ft_training_sessions_clx3k2j9f0000abcd1234efgh'], true],
    ['aeltere Version: Fehlerberichte aus dem Konto', ['ft_auto_error_reporting'], true],
  ])('%s', (_name, keys, known) => {
    (keys as string[]).forEach(k => localStorage.setItem(k, 'on'));
    expect(hasSignedInBefore()).toBe(known);
  });
});
