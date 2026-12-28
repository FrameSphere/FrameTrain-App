// Anmeldung ueber den Browser, App-Start mit gespeicherten Daten und Abmelden.
// Die App laeuft echt, nur das Rust-Backend ist durch `backend` ersetzt.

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
import { TEAM_HEARTBEAT_MS } from '../../team/team';

const L = de.login;
const DEVICE_KEY = 'ft_geraet00000000000000000000';
const OLD_KEY = 'ft_alt0000000000000000000000';

type Handler = (args: Record<string, unknown>) => unknown;
let backend: Record<string, Handler>;
const calls = (cmd: string) => mockInvoke.mock.calls.filter(c => c[0] === cmd).map(c => c[1]);
const err = (code: string, extra = {}) => Promise.reject(JSON.stringify({ code, message: `Server: ${code}`, ...extra }));

const session = (key: string, device: boolean, extra = {}) => ({
  user_id: 'u1', email: 'a@b.de', logged_in_at: '', terms_accepted: true, terms_updated: false,
  diagnostics_consent: false, team: null, member_name: null, api_key: key, device_key: device, ...extra,
});

function saved(config: object) {
  backend.load_config = () => JSON.stringify(config);
}

function deferred<T>() {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>(r => { resolve = r; });
  return { promise, resolve };
}

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem('ft_account_known', '1'); // ohne: welcomeAccount.test.tsx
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

const startBrowser = async () => {
  render(<App />);
  { const el = await screen.findByRole('button', { name: L.browser.submit }); await act(async () => { fireEvent.click(el); }); }
};
const user = async () => JSON.parse((await screen.findByTestId('user')).textContent!);

describe('Anmeldung ueber den Browser', () => {
  it('zeigt den Code, wartet und meldet nach der Bestaetigung an', async () => {
    const wait = deferred<object>();
    backend.browser_login_wait = () => wait.promise;
    await startBrowser();
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(calls('browser_login_start')).toEqual([{ locale: 'de' }]);
    expect(calls('browser_login_wait')).toEqual([{ id: 7 }]);

    const reopen = screen.getByRole('button', { name: L.browser.reopen });
    expect(document.activeElement).toBe(reopen);
    fireEvent.click(reopen);
    expect(calls('browser_login_reopen')).toHaveLength(1);

    await act(async () => { wait.resolve({ status: 'approved', apiKey: DEVICE_KEY }); });
    const u = await user();
    expect(u).toMatchObject({ apiKey: DEVICE_KEY, deviceKey: true });
    expect(u).not.toHaveProperty('password');
    expect(calls('login_user')).toEqual([{ apiKey: DEVICE_KEY, password: '', stored: true }]);
  });

  it.each([['denied', L.browser.errors.denied], ['expired', L.browser.errors.expired]])('%s: Hinweis und neuer Versuch', async (status, text) => {
    backend.browser_login_wait = () => ({ status });
    await startBrowser();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: L.browser.submit })); });
    expect(calls('browser_login_start')).toHaveLength(2);
  });

  it.each([
    ['offline', {}, L.browser.errors.offline],
    ['server', {}, L.browser.errors.server],
    ['bad_url', {}, L.browser.errors.server],
    ['storage', {}, L.browser.errors.storage],
    ['rate_limited', { retryAfter: 300 }, 'Zu viele Versuche. Warte 5 Minuten und versuche es erneut.'],
    ['rate_limited', { retryAfter: 20 }, L.browser.errors.rate_limited_one],
  ])('Start scheitert mit %s', async (code, extra, text) => {
    backend.browser_login_start = () => err(code, extra);
    await startBrowser();
    expect((await screen.findByRole('alert')).textContent).toBe(text);
  });

  it('Abbrechen per Escape beendet das Warten, ein spaetes Ergebnis zaehlt nicht mehr', async () => {
    const wait = deferred<object>();
    backend.browser_login_wait = () => wait.promise;
    await startBrowser();
    { const el = await screen.findByRole('button', { name: L.browser.reopen }); await act(async () => { fireEvent.keyDown(el, { key: 'Escape' }); }); }
    expect(calls('browser_login_cancel')).toHaveLength(1);
    const main = screen.getByRole('button', { name: L.browser.submit });
    expect(document.activeElement).toBe(main);
    await act(async () => { wait.resolve({ status: 'approved', apiKey: DEVICE_KEY }); });
    expect(calls('login_user')).toHaveLength(0);
  });

  it('war die Bestaetigung schneller als Abbrechen, geht die Anmeldung weiter', async () => {
    const wait = deferred<object>();
    backend.browser_login_wait = () => wait.promise;
    backend.browser_login_cancel = () => false;
    await startBrowser();
    { const el = await screen.findByRole('button', { name: L.browser.cancel }); await act(async () => { fireEvent.click(el); }); }
    await act(async () => { wait.resolve({ status: 'approved', apiKey: DEVICE_KEY }); });
    expect((await user()).apiKey).toBe(DEVICE_KEY);
  });

  it('geht kein Browser auf, steht der Link zum Kopieren da', async () => {
    const start = backend.browser_login_start;
    backend.browser_login_start = a => ({ ...(start(a) as object), opened: false });
    await startBrowser();
    expect(await screen.findByText('https://frame-train.com/de/connect?code=BCDF-GHJK')).toBeTruthy();
    expect(screen.getByRole('button', { name: L.browser.copyLink })).toBeTruthy();
  });

  it('beendet das Warten, wenn die Maske verschwindet', async () => {
    const { unmount } = render(<App />);
    { const el = await screen.findByRole('button', { name: L.browser.submit }); await act(async () => { fireEvent.click(el); }); }
    unmount();
    expect(calls('browser_login_cancel')).toHaveLength(1);
  });

  it('bestaetigt, aber ohne Netz bei der Pruefung: erneut versuchen genuegt', async () => {
    backend.browser_login_wait = () => ({ status: 'approved', apiKey: DEVICE_KEY });
    backend.login_user = () => err('offline');
    await startBrowser();
    const retry = await screen.findByRole('button', { name: L.issue.retry });
    backend.login_user = a => session(a.apiKey as string, true);
    await act(async () => { fireEvent.click(retry); });
    expect((await user()).apiKey).toBe(DEVICE_KEY);
    expect(calls('clear_config')).toHaveLength(0);
  });
});

describe('App-Start mit gespeicherter Anmeldung', () => {
  it('Geraeteschluessel: automatische Anmeldung mit leerem Passwort', async () => {
    saved({ api_key: DEVICE_KEY, password: '' });
    render(<App />);
    expect((await user()).deviceKey).toBe(true);
    expect(calls('login_user')).toEqual([{ apiKey: DEVICE_KEY, password: '', stored: true }]);
  });

  it('bestehender Nutzer: arbeitet nach der Umstellung mit dem neuen Schluessel', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim' });
    backend.login_user = () => session(DEVICE_KEY, true);
    render(<App />);
    expect(await user()).toMatchObject({ apiKey: DEVICE_KEY, deviceKey: true });
    expect(calls('login_user')).toEqual([{ apiKey: OLD_KEY, password: 'geheim', stored: true }]);
  });

  it.each(['invalid_key', 'device_mismatch'])('%s: Daten loeschen und Anmeldung zeigen', async code => {
    saved({ api_key: DEVICE_KEY, password: '' });
    backend.login_user = () => err(code);
    render(<App />);
    expect(await screen.findByText(L.hint.disconnected)).toBeTruthy();
    expect(screen.getByRole('button', { name: L.browser.submit })).toBeTruthy();
    expect(calls('clear_config')).toHaveLength(1);
    expect(calls('logout_user')).toHaveLength(0);
  });

  it.each([
    ['offline', L.issue.offline.title],
    ['server', L.issue.server.title],
    ['rate_limited', L.issue.rate_limited.title],
  ])('%s: Daten behalten und erneut versuchen', async (code, title) => {
    saved({ api_key: DEVICE_KEY, password: '' });
    backend.login_user = () => err(code);
    render(<App />);
    expect(await screen.findByText(title)).toBeTruthy();
    expect(calls('clear_config')).toHaveLength(0);
    backend.login_user = a => session(a.apiKey as string, true);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: L.issue.retry })); });
    await user();
    expect(calls('load_config').length, 'Schluesselbund nicht erneut lesen').toBeLessThanOrEqual(2);
  });

  it('access_expired: Abo aktivieren, erneut pruefen, Daten behalten', async () => {
    saved({ api_key: DEVICE_KEY, password: '' });
    backend.login_user = () => err('access_expired');
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: L.issue.activate }));
    expect(openUrl).toHaveBeenCalledWith('https://frame-train.com/payment');

    const recheck = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: L.issue.recheck })); });
    await recheck();
    expect(await screen.findByText(L.issue.note.access_expired)).toBeTruthy();
    backend.login_user = () => err('rate_limited', { retryAfter: 600 });
    await recheck();
    expect(screen.getByText('Zu viele Versuche. Warte 10 Minuten.')).toBeTruthy();
    expect(screen.getByRole('button', { name: L.issue.activate }), 'Abo-Knopf bleibt').toBeTruthy();
    expect(calls('clear_config')).toHaveLength(0);

    backend.login_user = a => session(a.apiKey as string, true);
    await recheck();
    await user();
  });

  it('access_expired mit Key und Passwort: ohne seat fuehrt der Bildschirm zur Zahlung', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim1' });
    backend.login_user = () => err('access_expired', { seat: false });
    render(<App />);
    expect(await screen.findByRole('button', { name: L.issue.activate })).toBeTruthy();
    expect(screen.getByText(L.issue.access_expired.text)).toBeTruthy();
    expect(screen.queryByText(L.issue.access_expired.seatText)).toBeNull();
  });

  it('access_expired mit seat: Team-Inhaber statt Zahlung, auch nach einer Stoerung', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim1' });
    backend.login_user = () => err('access_expired', { seat: true });
    render(<App />);
    expect(await screen.findByText(L.issue.access_expired.seatText)).toBeTruthy();
    backend.login_user = () => err('offline');
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: L.issue.recheck })); });
    expect(screen.getByText(L.issue.note.offline)).toBeTruthy();
    expect(screen.getByText(L.issue.access_expired.seatText)).toBeTruthy();
    expect(screen.queryByRole('button', { name: L.issue.activate })).toBeNull();
    expect(calls('clear_config')).toHaveLength(0);
  });

  it.each(['wrong_password', 'password_required'])('%s: neu anmelden, Daten bleiben bis dahin', async code => {
    saved({ api_key: OLD_KEY, password: 'alt' });
    backend.login_user = () => err(code);
    render(<App />);
    expect(await screen.findByText(L.hint.password)).toBeTruthy();
    expect(calls('clear_config')).toHaveLength(0);
  });

  it('aelterer Server ohne Codes: Meldung zeigen, nichts loeschen', async () => {
    saved({ api_key: OLD_KEY, password: 'alt' });
    backend.login_user = () => Promise.reject('API-Key ist deaktiviert');
    render(<App />);
    expect(await screen.findByText(/API-Key ist deaktiviert/)).toBeTruthy();
    expect(calls('clear_config')).toHaveLength(0);
  });

  it('Schluesselbund nicht lesbar: erneut versuchen statt loeschen', async () => {
    backend.load_config = () => Promise.reject('Konnte Geheimnis nicht lesen: abgelehnt');
    render(<App />);
    const retry = await screen.findByRole('button', { name: L.issue.retry });
    saved({ api_key: DEVICE_KEY, password: '' });
    await act(async () => { fireEvent.click(retry); });
    await user();
    expect(calls('clear_config')).toHaveLength(0);
  });

  it('ohne gespeicherte Anmeldung kommt direkt die Maske', async () => {
    saved({ theme: 'dark' });
    render(<App />);
    expect(await screen.findByRole('button', { name: L.browser.submit })).toBeTruthy();
    expect(calls('login_user')).toHaveLength(0);
  });
});

describe('Zugangsschluessel und Business-Platz', () => {
  const seat = (code: string, extra = {}) => Promise.reject(JSON.stringify({ code, message: 'x', ...extra }));
  const openKeyForm = async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: L.browser.useKey }));
    fireEvent.change(screen.getByLabelText(L.apiKey.label), { target: { value: OLD_KEY } });
  };
  const submit = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: L.submit })); });

  it('meldet mit Schluessel und Passwort an', async () => {
    await openKeyForm();
    fireEvent.change(screen.getByLabelText(L.password.label), { target: { value: 'geheim1' } });
    await submit();
    expect(calls('login_user')).toEqual([{ apiKey: OLD_KEY, password: 'geheim1', takeover: false }]);
    expect(await user()).toMatchObject({ apiKey: OLD_KEY, deviceKey: false });
  });

  it('neuer Platz: Passwort festlegen und anmelden', async () => {
    backend.login_user = () => seat('seat_password', { seatName: 'Anna', teamName: 'Muster GmbH' });
    await openKeyForm();
    await submit();
    expect(await screen.findByText(L.seat.passwordTitle)).toBeTruthy();
    fireEvent.change(screen.getByLabelText(L.seat.newPassword), { target: { value: 'langgenug' } });
    fireEvent.change(screen.getByLabelText(L.seat.confirmPassword), { target: { value: 'langgenug' } });
    backend.login_user = a => session(a.apiKey as string, false);
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: L.seat.passwordSubmit })); });
    expect(calls('team_set_seat_password')).toEqual([{ apiKey: OLD_KEY, password: 'langgenug' }]);
    await user();
  });

  it('Platz laeuft woanders: beim Start nachfragen und uebernehmen', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim1' });
    backend.login_user = a => (a.takeover ? session(OLD_KEY, false) : seat('seat_in_use', { deviceName: 'Annas Mac' }));
    render(<App />);
    { const el = await screen.findByRole('button', { name: L.seat.takeover }); await act(async () => { fireEvent.click(el); }); }
    expect(calls('login_user')[1]).toEqual({ apiKey: OLD_KEY, password: 'geheim1', takeover: true });
    await user();
  });

  it('gesperrter Platz: Hinweis in der Maske mit Zugangsschluessel', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim1' });
    backend.login_user = () => seat('seat_locked');
    render(<App />);
    expect(await screen.findByText(L.seat.ended.locked)).toBeTruthy();
    expect(screen.getByLabelText(L.apiKey.label)).toBeTruthy();
  });

  it('beendetes Abo in der Maske: Meldung und Link zur Zahlung', async () => {
    backend.login_user = () => err('access_expired');
    await openKeyForm();
    await submit();
    expect((await screen.findByRole('link', { name: L.issue.activate })).getAttribute('href')).toBe('https://frame-train.com/payment');
  });

  it('abgelaufener Platz in der Maske: Team-Inhaber, kein Link zur Zahlung', async () => {
    backend.login_user = () => err('access_expired', { seat: true });
    await openKeyForm();
    await submit();
    expect((await screen.findByRole('alert')).textContent).toBe(L.issue.access_expired.seatText);
    expect(screen.queryByRole('link', { name: L.issue.activate })).toBeNull();
  });

  it.each([
    ['no_access', L.issue.access_expired.title, 0],
    ['other_device', L.seat.ended.other_device, 1],
  ])('Lebenszeichen %s beendet die Sitzung, ohne den Schluessel beim Server abzumelden', async (reason, text, cleared) => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      saved({ api_key: OLD_KEY, password: 'geheim1' });
      backend.login_user = () => session(OLD_KEY, false, { team: { id: 't', name: 'T', seatLimit: 5, role: 'member', isOwner: false, seatId: 's' } });
      backend.team_overview = () => ({ active: false, reason, team: null });
      render(<App />);
      await user();
      await act(async () => { await vi.advanceTimersByTimeAsync(TEAM_HEARTBEAT_MS + 10); });
      expect(await screen.findByText(text)).toBeTruthy();
      expect(calls('logout_user')).toEqual([{ revokeKey: null }]);
      expect(calls('clear_config')).toHaveLength(cleared);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('Abmelden', () => {
  it('meldet den Geraeteschluessel beim Server ab und loescht die Anmeldung', async () => {
    saved({ api_key: DEVICE_KEY, password: '' });
    render(<App />);
    { const el = await screen.findByText('raus'); await act(async () => { fireEvent.click(el); }); }
    expect(calls('logout_user')).toEqual([{ revokeKey: DEVICE_KEY }]);
    await waitFor(() => expect(calls('clear_config')).toHaveLength(1));
    expect(await screen.findByRole('button', { name: L.browser.submit })).toBeTruthy();
  });
});

describe('Link frametrain://login', () => {
  let wanted: boolean;
  beforeEach(() => {
    wanted = false;
    backend.take_login_link = () => { const w = wanted; wanted = false; return w; };
  });
  const openLink = () => act(async () => { wanted = true; listeners.get('login-link')!(); });
  const starts = () => calls('browser_login_start').length;

  it('startet die Browser-Anmeldung wie ein Klick, ein zweiter Link nicht noch einmal', async () => {
    render(<App />);
    await screen.findByRole('button', { name: L.browser.submit });
    expect(starts()).toBe(0);
    await openLink();
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    await openLink();
    expect(screen.getByText('BCDF-GHJK')).toBeTruthy();
    expect(starts()).toBe(1);
    expect(calls('browser_login_cancel')).toHaveLength(0);
    // Abbrechen gilt: kein neuer Versuch ohne neuen Link
    fireEvent.click(screen.getByRole('button', { name: L.browser.cancel }));
    await screen.findByRole('button', { name: L.browser.submit });
    expect(starts()).toBe(1);
    await openLink();
    expect(starts()).toBe(2);
  });

  it('startet der Link die App, folgt die Anmeldung direkt', async () => {
    wanted = true;
    render(<App />);
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(starts()).toBe(1);
  });

  it('beim ersten Start kommt zuerst die Einrichtung', async () => {
    wanted = true;
    backend.check_first_launch = () => true;
    render(<App />);
    const done = await screen.findByText('eingerichtet');
    await act(async () => {});
    expect(starts()).toBe(0);
    await act(async () => { fireEvent.click(done); });
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(starts()).toBe(1);
  });

  it('wartet die automatische Anmeldung ab; angemeldet passiert nichts, auch nicht nach dem Abmelden', async () => {
    const login = deferred<object>();
    saved({ api_key: DEVICE_KEY, password: '' });
    backend.login_user = () => login.promise;
    wanted = true;
    render(<App />);
    await act(async () => {});
    await act(async () => { login.resolve(session(DEVICE_KEY, true)); });
    await user();
    await openLink();
    await act(async () => { fireEvent.click(screen.getByText('raus')); });
    await screen.findByRole('button', { name: L.browser.submit });
    expect(starts()).toBe(0);
  });

  it('fuehrt auch vom Hinweis-Bildschirm und aus der Maske mit Zugangsschluessel dorthin', async () => {
    saved({ api_key: DEVICE_KEY, password: '' });
    backend.login_user = () => err('access_expired');
    const first = render(<App />);
    await screen.findByText(L.issue.access_expired.title);
    await openLink();
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    first.unmount();

    backend.load_config = () => Promise.reject('Keine Konfiguration gefunden');
    render(<App />);
    fireEvent.click(await screen.findByRole('button', { name: L.browser.useKey }));
    await openLink();
    expect(await screen.findByText('BCDF-GHJK')).toBeTruthy();
    expect(starts()).toBe(2);
  });

  it('unterbricht keine laufende Anmeldung mit Zugangsschluessel und keine Platz-Frage', async () => {
    saved({ api_key: OLD_KEY, password: 'geheim1' });
    backend.login_user = () => err('seat_in_use', { deviceName: 'Mac von Ada' });
    render(<App />);
    const takeover = await screen.findByRole('button', { name: L.seat.takeover });
    await openLink();
    expect(screen.getByRole('button', { name: L.seat.takeover })).toBeTruthy();
    const login = deferred<object>();
    backend.login_user = () => login.promise;
    fireEvent.click(takeover);
    await openLink();
    expect(starts()).toBe(0);
    await act(async () => { login.resolve(session(OLD_KEY, false)); });
    await user();
    expect(starts()).toBe(0);
  });
});
