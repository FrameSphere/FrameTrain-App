import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, expect, it, vi } from 'vitest';

const m = vi.hoisted(() => ({ check: vi.fn(), relaunch: vi.fn(), install: vi.fn() }));
vi.mock('@tauri-apps/plugin-updater', () => ({ check: m.check }));
vi.mock('@tauri-apps/plugin-process', () => ({ relaunch: m.relaunch }));
vi.mock('@tauri-apps/plugin-shell', () => ({ open: vi.fn() }));
vi.mock('@tauri-apps/api/app', () => ({ getVersion: async () => '1.0.0' }));
vi.mock('../../contexts/LanguageContext', () => ({ useLanguage: () => ({ t: (k: string) => k }) }));

import { UpdateChecker } from '../UpdateChecker';

beforeEach(() => {
  vi.clearAllMocks();
  m.check.mockResolvedValue({ version: '1.0.1', downloadAndInstall: m.install });
});

it('installiert per Klick und startet neu', async () => {
  m.install.mockResolvedValue(undefined);
  render(<UpdateChecker />);
  fireEvent.click(await screen.findByText('updateChecker.updateNow'));
  await waitFor(() => expect(m.relaunch).toHaveBeenCalledOnce());
});

it('zeigt nach einem Fehler die Anleitung von Hand', async () => {
  m.install.mockRejectedValue(new Error('kaputt'));
  render(<UpdateChecker />);
  fireEvent.click(await screen.findByText('updateChecker.updateNow'));
  expect(await screen.findByText('updateChecker.failed')).toBeTruthy();
  expect(screen.getByText('updateChecker.dashboardButton')).toBeTruthy();
  expect(m.relaunch).not.toHaveBeenCalled();
});
