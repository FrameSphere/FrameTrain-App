// Ein KI-Schluessel aus der Ersteinrichtung: dort gibt es noch kein Konto, der
// Schluesselbund lehnt ab. Er darf trotzdem nicht verloren gehen.

import { it, expect, vi, beforeEach } from 'vitest';
import { render, screen, act, waitFor } from '@testing-library/react';

const { mockInvoke } = vi.hoisted(() => ({ mockInvoke: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mockInvoke }));

import { AISettingsProvider, useAISettings } from '../AISettingsContext';

let user: string | null;
let ring: Record<string, string>;
beforeEach(() => {
  localStorage.clear();
  user = null;
  ring = {};
  mockInvoke.mockImplementation(async (cmd: string, { key, value }: { key: string; value?: string }) => {
    if (!user) throw new Error('Nicht angemeldet');
    if (cmd === 'secret_set') ring[`${user}:${key}`] = value!;
    if (cmd === 'secret_get') return ring[`${user}:${key}`] ?? null;
    return null;
  });
});

let ctx: ReturnType<typeof useAISettings>;
function Probe() {
  ctx = useAISettings();
  return <p>{ctx.keyLoading ? 'laedt' : `${ctx.settings.provider}:${ctx.settings.apiKey}`}</p>;
}

it('wandert bei der ersten Anmeldung in das Konto', async () => {
  const setup = render(<AISettingsProvider><Probe /></AISettingsProvider>);
  await waitFor(() => expect(ctx.keyLoading).toBe(false));
  await act(async () => { ctx.updateDraft({ provider: 'anthropic' }); });
  await act(async () => { ctx.updateDraft({ apiKey: 'sk-test' }); });
  await act(async () => { await ctx.saveSettings(); });
  expect(ctx.keychainAvailable).toBe(true);
  expect(JSON.stringify(localStorage)).not.toContain('sk-test');
  setup.unmount();

  user = 'u1';
  render(<AISettingsProvider userId="u1"><Probe /></AISettingsProvider>);
  expect(await screen.findByText('anthropic:sk-test')).toBeTruthy();
  expect(ring).toEqual({ 'u1:ai_key:anthropic': 'sk-test' });
});
