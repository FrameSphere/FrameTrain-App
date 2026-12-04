// Augmentieren-Dialog: Vorschau aus der Engine, Lauf mit den richtigen
// Argumenten, Hinweis statt Formular, wenn ein Dataset nicht passt.

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';

const invokeMock = vi.fn();
vi.mock('@tauri-apps/api/core', () => ({
  invoke: (...a: unknown[]) => invokeMock(...a),
  convertFileSrc: (p: string) => `asset://${p}`,
}));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));
const success = vi.fn();
vi.mock('../../contexts/NotificationContext', () => ({
  useNotification: () => ({ success, error: vi.fn(), warning: vi.fn(), info: vi.fn() }),
}));

import AugmentDialog from '../augment/AugmentDialog';

const STUDIO = { kind: 'studio' as const, projectId: 'p1', projectName: 'Poller', task: 'bbox', classes: ['Poller'],
  confirmed: 4, augmented: 0, selection: [] as string[] };

const vorschau = (n: number) => Array.from({ length: n }, (_, i) => ({
  data_url: `data:image/jpeg;base64,AA${i}`, boxes: [{ cls: 0, x: 0.5, y: 0.5, w: 0.2, h: 0.2 }],
  ops: [`flip_h`, `rotate ${i}°`], width: 100, height: 80,
}));

describe('AugmentDialog', () => {
  beforeEach(() => { invokeMock.mockReset(); success.mockReset(); localStorage.clear(); });

  it('zeigt die Vorschau der Engine und startet den Lauf im Projekt', async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'studio_list_samples') return { total: 1, items: [
        { id: 's1', abs_path: '/d/s1.jpg', mime: 'image/jpeg', ann: { boxes: [{ cls: 0, x: 0.4, y: 0.4, w: 0.1, h: 0.1 }] } }] };
      if (cmd === 'augment_preview') return vorschau(4);
      if (cmd === 'studio_augment') return { originals: 4, created: 12, removed: 0, dropped_boxes: 1, unreadable: 0,
        identical: 0, skipped_unlabeled: 0, per_class: [['Poller', 12]], total_copies: 12 };
      throw new Error(`unerwartet: ${cmd}`);
    });
    const onDone = vi.fn();
    render(<AugmentDialog target={STUDIO} onClose={vi.fn()} onDone={onDone} />);

    expect(await screen.findByText('flip_h · rotate 3°')).toBeInTheDocument();
    const pv = invokeMock.mock.calls.find(c => c[0] === 'augment_preview')![1];
    expect(pv).toMatchObject({ imagePath: '/d/s1.jpg', count: 4 });
    expect(pv.recipe).toMatchObject({ flip_h: true, rotate: 10, zoom: 0.2 });
    expect(screen.getByText(/4 Bilder × Kopien = 12 neue Bilder/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Augmentieren' }));
    await waitFor(() => expect(onDone).toHaveBeenCalled());
    const lauf = invokeMock.mock.calls.find(c => c[0] === 'studio_augment')![1];
    expect(lauf).toMatchObject({ projectId: 'p1', copies: 3, balance: false, sampleIds: null, replace: true });
    expect(await screen.findByText('12 Kopien aus 4 Bildern erzeugt.')).toBeInTheDocument();
    expect(screen.getByText(/1 Boxen lagen nach dem Drehen/)).toBeInTheDocument();
  });

  it('ohne Abwandlung keine Vorschau und kein Lauf', async () => {
    localStorage.setItem('ft_augment_recipe', JSON.stringify({ on: [], strength: {} }));
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'studio_list_samples') return { total: 1, items: [{ id: 's1', abs_path: '/d/s1.jpg', mime: 'image/jpeg', ann: { boxes: [] } }] };
      throw new Error(`unerwartet: ${cmd}`);
    });
    render(<AugmentDialog target={STUDIO} onClose={vi.fn()} onDone={vi.fn()} />);
    expect(await screen.findByText('Mindestens eine Abwandlung auswählen.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Augmentieren' })).toBeDisabled();
  });

  it('Auswahl: nur die gewaehlten Bilder', async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'studio_list_samples') return { total: 0, items: [] };
      if (cmd === 'studio_augment') return { originals: 2, created: 2, removed: 0, dropped_boxes: 0, unreadable: 0,
        identical: 0, skipped_unlabeled: 0, per_class: [], total_copies: 2 };
      return [];
    });
    render(<AugmentDialog target={{ ...STUDIO, selection: ['a', 'b'] }} onClose={vi.fn()} onDone={vi.fn()} />);
    expect(await screen.findByLabelText('Nur die 2 ausgewählten')).toBeChecked();
    fireEvent.change(screen.getByLabelText('Kopien je Bild'), { target: { value: '1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Augmentieren' }));
    await waitFor(() => expect(invokeMock.mock.calls.some(c => c[0] === 'studio_augment')).toBe(true));
    expect(invokeMock.mock.calls.find(c => c[0] === 'studio_augment')![1]).toMatchObject({ sampleIds: ['a', 'b'], copies: 1 });
  });

  it('Dataset ohne Aufteilung: Hinweis statt Formular', async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'dataset_augment_probe') return { kind: '', train_images: 0, total_images: 0, samples: [],
        problem: 'Das Dataset ist nicht in train/val/test aufgeteilt.' };
      throw new Error(`unerwartet: ${cmd}`);
    });
    render(<AugmentDialog target={{ kind: 'dataset', datasetId: 'd1', datasetName: 'Poller' }} onClose={vi.fn()} onDone={vi.fn()} />);
    expect(await screen.findByText(/nicht in train\/val\/test aufgeteilt/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Augmentieren' })).toBeNull();
  });

  it('Dataset: neues Dataset mit Namen', async () => {
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === 'dataset_augment_probe') return { kind: 'boxes', train_images: 10, total_images: 14,
        samples: [{ image_path: '/d/a.jpg', boxes: [] }], problem: null };
      if (cmd === 'augment_preview') return vorschau(4);
      if (cmd === 'dataset_augment') return { dataset: { id: 'd2', name: 'Poller (augmentiert)' }, train_images: 10, created: 30, dropped_boxes: 0, unreadable: 0 };
      throw new Error(`unerwartet: ${cmd}`);
    });
    const onDone = vi.fn();
    render(<AugmentDialog target={{ kind: 'dataset', datasetId: 'd1', datasetName: 'Poller' }} onClose={vi.fn()} onDone={onDone} />);
    expect(await screen.findByText(/10 Bilder in train × Kopien = 30 neue Bilder/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Augmentieren' }));
    await waitFor(() => expect(onDone).toHaveBeenCalled());
    expect(invokeMock.mock.calls.find(c => c[0] === 'dataset_augment')![1])
      .toMatchObject({ datasetId: 'd1', copies: 3, name: 'Poller (augmentiert)' });
  });
});
