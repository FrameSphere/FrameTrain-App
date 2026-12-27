// Erststart: scheitert eine Installation, kommt das als Ereignis an, nicht als
// Fehler von install_plugins. Frueher drehte sich in der Plugin-Auswahl danach
// der Ladekreis weiter, ohne Weg zurueck.

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';

const { mockInvoke, mockListen } = vi.hoisted(() => ({ mockInvoke: vi.fn(), mockListen: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mockInvoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen: mockListen }));
vi.mock('@tauri-apps/plugin-shell', () => ({ open: vi.fn() }));
vi.mock('../AIAssistantSettingsPanel', () => ({ default: () => null }));
vi.mock('../hosting/useHosting', () => ({ useHostingSettings: () => ({ settings: null, status: null, save: vi.fn() }) }));
vi.mock('../ui/ThemePicker', () => ({ default: () => null }));
vi.mock('../../contexts/ThemeContext', () => ({
  useTheme: () => ({ currentTheme: { id: 'x', colors: { background: '', gradient: '' } }, setTheme: vi.fn(), themes: {} }),
}));
vi.mock('../../contexts/LanguageContext', () => ({
  LANGUAGE_META: { de: { label: 'Deutsch' }, en: { label: 'English' } },
  useLanguage: () => ({ language: 'de', setLanguage: vi.fn(), t: (k: string) => k }),
}));

import FirstLaunchSetup from '../FirstLaunchSetup';

type Cb = (e: { payload: unknown }) => void;
let listeners: Record<string, Cb[]> = {};
let packagesInstalled: boolean;
let check: Record<string, unknown>;
const emit = (event: string, payload: unknown) => act(async () => { [...(listeners[event] ?? [])].forEach(cb => cb({ payload })); });
const failed = (message: string) => emit('plugin-install-progress', { plugin_id: 'system', status: 'failed', message, progress: 10 });
const installs = () => mockInvoke.mock.calls.filter(c => c[0] === 'install_plugins').length;

beforeEach(() => {
  listeners = {};
  packagesInstalled = true;
  check = {};
  mockListen.mockReset().mockImplementation((event: string, cb: Cb) => {
    (listeners[event] ??= []).push(cb);
    return Promise.resolve(() => { listeners[event] = listeners[event].filter(f => f !== cb); });
  });
  mockInvoke.mockReset().mockImplementation((cmd: string) => Promise.resolve({
    run_preflight_check: {
      ok: true, python_found: true, python_version: '3.12.4', python_version_ok: true, pip_found: true,
      free_gb: 50, free_gb_ok: true, platform: 'x', errors: [], warnings: [],
      gpu_info: { has_nvidia_gpu: false, cuda_available: false, recommended_torch_index: 'cpu' },
      ...check,
    },
    check_dependency_status: [{ package: 'torch', installed: packagesInstalled }],
    get_available_plugins: [{
      id: 'seq_classification', name: 'HF', description: 'd', category: 'NLP', icon: '', built_in: true,
      required_packages: [], estimated_size_mb: 10, install_time_minutes: 1, is_selected: true,
    }],
  }[cmd] ?? null));
});

async function bisNachSystemCheck(onComplete = vi.fn()) {
  render(<FirstLaunchSetup onComplete={onComplete} />);
  // Sprache, Design, KI, Schnell-Zugriff: jeweils der letzte Knopf fuehrt weiter
  for (let i = 0; i < 4; i++) {
    const knoepfe = screen.getAllByRole('button');
    await act(async () => { fireEvent.click(knoepfe[knoepfe.length - 1]); });
  }
  const weiter = await screen.findByText(/firstLaunch\.preflight\.continue/);
  await waitFor(() => expect((weiter as HTMLButtonElement).disabled).toBe(false));
  await act(async () => { fireEvent.click(weiter); });
  return onComplete;
}

describe('Erststart nach einer gescheiterten Installation', () => {
  it('Plugin-Auswahl: Grund, erneut versuchen, zurueck', async () => {
    const onComplete = await bisNachSystemCheck();
    fireEvent.click(await screen.findByText('firstLaunch.plugins.install'));
    await waitFor(() => expect(installs()).toBe(1));

    // Das Spiel gehoert zum Warten und macht dem Fehler Platz
    expect(screen.getByText('firstLaunch.game.image.question')).toBeTruthy();
    await failed('Keine Verbindung');
    expect(screen.queryByText('firstLaunch.game.image.question')).toBeNull();
    expect(screen.getByRole('alert').textContent).toContain('Keine Verbindung');
    fireEvent.click(screen.getByText('firstLaunch.plugins.retry'));
    await waitFor(() => expect(installs()).toBe(2));
    expect(screen.queryByRole('alert')).toBeNull();

    await failed('Platte voll');
    fireEvent.click(screen.getByText('firstLaunch.plugins.backToSelection'));
    expect(await screen.findByText('firstLaunch.plugins.install')).toBeTruthy();

    await emit('plugin-install-complete', null);
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('Grundpakete: erneut versuchen, Ende wird nur einmal gemeldet', async () => {
    packagesInstalled = false;
    await bisNachSystemCheck();
    await waitFor(() => expect(installs()).toBe(1));
    await waitFor(() => expect(listeners['plugin-install-complete']?.length).toBe(1));

    await failed('Keine Verbindung');
    expect(screen.getByText('Keine Verbindung')).toBeTruthy();
    fireEvent.click(screen.getByText('firstLaunch.plugins.retry'));
    await waitFor(() => expect(installs()).toBe(2));
    await waitFor(() => expect(listeners['plugin-install-complete']?.length).toBe(1));

    await emit('plugin-install-complete', null);
    expect(await screen.findByText('firstLaunch.plugins.install')).toBeTruthy();
    expect(mockInvoke.mock.calls.filter(c => c[0] === 'get_available_plugins').length).toBe(1);
  });

  it('Grundpakete scheitern: trotzdem starten merkt sich, dass etwas fehlt', async () => {
    packagesInstalled = false;
    const onComplete = await bisNachSystemCheck();
    await waitFor(() => expect(listeners['plugin-install-progress']?.length).toBe(1));
    await failed('ERROR: [Errno 28] No space left on device');
    expect(screen.getByText('firstLaunch.help.disk.title')).toBeTruthy();
    await act(async () => { fireEvent.click(screen.getByText('firstLaunch.help.startAnyway')); });
    expect(mockInvoke).toHaveBeenCalledWith('finish_first_launch', { incomplete: true });
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('Python fehlt: Hilfe und trotzdem starten statt gesperrtem Weiter', async () => {
    check = { ok: false, python_found: false, python_version_ok: false, errors: ['Python wurde nicht gefunden.'], platform: 'macos/aarch64' };
    const onComplete = vi.fn();
    render(<FirstLaunchSetup onComplete={onComplete} resume />);
    expect(await screen.findByText('firstLaunch.help.python.title')).toBeTruthy();
    expect(screen.getByText('firstLaunch.help.downloadPython')).toBeTruthy();
    expect(screen.queryByText(/preflight\.continue/)).toBeNull();
    // Beim spaeteren Fertigstellen heisst derselbe Weg "Spaeter"
    await act(async () => { fireEvent.click(screen.getByText('firstLaunch.help.later')); });
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('Ueberspringen installiert nichts mehr und kann nicht scheitern', async () => {
    const onComplete = await bisNachSystemCheck();
    await act(async () => { fireEvent.click(await screen.findByText('firstLaunch.plugins.skip')); });
    expect(installs()).toBe(0);
    expect(mockInvoke).toHaveBeenCalledWith('finish_first_launch', { incomplete: false });
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('Nebenpakete fehlen: nennt sie, bevor die App startet', async () => {
    const onComplete = await bisNachSystemCheck();
    fireEvent.click(await screen.findByText('firstLaunch.plugins.install'));
    await waitFor(() => expect(installs()).toBe(1));
    await emit('plugin-install-complete', [{ package: 'sacrebleu', error: 'x' }]);
    expect(onComplete).not.toHaveBeenCalled();
    await act(async () => { fireEvent.click(screen.getByText('firstLaunch.skipped.start')); });
    expect(onComplete).toHaveBeenCalledTimes(1);
  });
});
