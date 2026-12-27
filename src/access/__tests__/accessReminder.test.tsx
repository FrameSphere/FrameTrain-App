import { beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, render, screen } from '@testing-library/react';

const { mockInvoke, training } = vi.hoisted(() => ({ mockInvoke: vi.fn(), training: { currentJob: null as null | { status: string } } }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mockInvoke }));
vi.mock('../../contexts/TrainingContext', () => ({ useTrainingContext: () => ({ state: training }) }));

import AccessReminder from '../AccessReminder';
import { daysLeft } from '../freeAccess';

const inDays = (n: number) => { const d = new Date(); d.setDate(d.getDate() + n); return d.toISOString(); };
const show = async (freeUntil: string | null, onSubscribe = vi.fn()) => {
  const view = render(<AccessReminder userId="u" freeUntil={freeUntil} onSubscribe={onSubscribe} />);
  await act(async () => {});
  return { ...view, onSubscribe };
};

beforeEach(() => {
  localStorage.clear();
  training.currentJob = null;
  mockInvoke.mockReset().mockResolvedValue([]);
});

describe('Restzeit', () => {
  it('zaehlt Kalendertage und schweigt bei langem oder ohne Ende', () => {
    const now = new Date(2027, 0, 10, 23, 0).getTime();
    expect(daysLeft(new Date(2027, 0, 10, 23, 30).toISOString(), now)).toBe(0);
    expect(daysLeft(new Date(2027, 0, 11, 1, 0).toISOString(), now)).toBe(1);
    expect(daysLeft(new Date(2027, 0, 9).toISOString(), now)).toBe(0);
    expect(daysLeft(new Date(2027, 5, 1).toISOString(), now)).toBeNull();
    expect(daysLeft(null, now)).toBeNull();
    expect(daysLeft('quatsch', now)).toBeNull();
  });
});

describe('Abo-Erinnerung', () => {
  it('schweigt am Anfang der Testphase und mit Abo', async () => {
    expect((await show(inDays(10))).container.innerHTML).toBe('');
    mockInvoke.mockResolvedValue([{ status: 'completed' }]);
    expect((await show(null)).container.innerHTML).toBe('');
  });

  it('kommt nach dem ersten fertigen Training, einmal', async () => {
    mockInvoke.mockResolvedValue([{ status: 'failed' }, { status: 'completed' }]);
    const { onSubscribe, container, unmount } = await show(inDays(10));
    fireEvent.click(screen.getByText('Abo ansehen'));
    expect(onSubscribe).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText('Hinweis schließen'));
    expect(container.innerHTML).toBe('');
    unmount();
    expect((await show(inDays(10))).container.innerHTML).toBe('');
  });

  it('kommt in den letzten Tagen, nach dem Schliessen erst am naechsten wieder', async () => {
    const { container, unmount } = await show(inDays(2));
    expect(container.textContent).toContain('endet in 2 Tagen');
    fireEvent.click(screen.getByLabelText('Hinweis schließen'));
    expect(container.innerHTML).toBe('');
    unmount();
    expect((await show(inDays(1))).container.textContent).toContain('endet morgen');
  });

  it('stoert kein laufendes Training', async () => {
    training.currentJob = { status: 'running' };
    expect((await show(inDays(1))).container.innerHTML).toBe('');
  });
});
