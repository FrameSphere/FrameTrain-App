// MCP-Werkzeuge fuer Augmentation: Vorschau als Bilder, Lauf mit Rezept,
// klare Fehler bei leerem Rezept und ungeteiltem Dataset.

import { beforeEach, describe, expect, it, vi } from 'vitest';

const { mockInvoke } = vi.hoisted(() => ({ mockInvoke: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: mockInvoke }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));

import { registry } from '../registry';
import { resetJobs } from '../jobs';
import type { CallToolResult, McpCallContext } from '../types';

const ctx: McpCallContext = { callId: 't', client: { name: 'Test' }, source: 'local', userId: 'u1' };
const run = (name: string, args: Record<string, unknown>): Promise<CallToolResult> => registry.get(name)!.run(args, ctx);

type Handler = (args: Record<string, unknown>) => unknown;
function backend(h: Record<string, unknown>) {
  mockInvoke.mockImplementation(async (cmd: string, args: Record<string, unknown> = {}) => {
    if (!(cmd in h)) throw new Error(`unexpected command ${cmd}`);
    const v = h[cmd];
    return typeof v === 'function' ? (v as Handler)(args) : v;
  });
}
const argsOf = (cmd: string) => mockInvoke.mock.calls.filter(c => c[0] === cmd).map(c => c[1]);

const PROJECT = { id: 'p1', name: 'Poller', modality: 'image', task: 'bbox', classes: ['Poller'] };
const PREVIEW = [{ data_url: 'data:image/jpeg;base64,QUJD', boxes: [{ cls: 0 }], ops: ['flip_h'], width: 10, height: 10 }];
const DATASET = { id: 'd1', name: 'Poller', model_id: 'm1', source: 'local', storage_path: '/x', size_bytes: 1, file_count: 1, created_at: '', status: 'split' };

beforeEach(() => { mockInvoke.mockReset(); resetJobs(); });

describe('studio_augment*', () => {
  it('Vorschau: Original plus Kopien als Bilder, Boxen eingezeichnet', async () => {
    backend({
      studio_list_projects: [PROJECT],
      studio_list_samples: { total: 1, items: [{ id: 's1', abs_path: '/d/s1.jpg', mime: 'image/jpeg', ann: { boxes: [{ cls: 0, x: 0.5, y: 0.5, w: 0.1, h: 0.1 }] } }] },
      preview_media: { data: 'T1JJRw==', mime: 'image/jpeg' },
      augment_preview: PREVIEW,
    });
    const r = await run('studio_augment_preview', { project_id: 'p1', flip_h: true, rotate: 10 });
    expect(r.isError).toBeFalsy();
    expect(r.content.filter(c => c.type === 'image')).toHaveLength(2);
    expect(argsOf('augment_preview')[0]).toMatchObject({ imagePath: '/d/s1.jpg', draw: true, count: 3,
      recipe: { flip_h: true, rotate: 10, grayscale: false } });
  });

  it('leeres Rezept wird abgelehnt', async () => {
    backend({ studio_list_projects: [PROJECT] });
    await expect(run('studio_augment', { project_id: 'p1' })).rejects.toThrow(/at least one change/);
  });

  it('Lauf: Rezept, Kopien und Ausgleich gehen ans Backend', async () => {
    backend({
      studio_list_projects: [PROJECT],
      studio_augment: { originals: 5, created: 9, removed: 2, dropped_boxes: 1, unreadable: 0, identical: 0,
        skipped_unlabeled: 0, per_class: [['Poller', 9]], total_copies: 9 },
    });
    const r = await run('studio_augment', { project_id: 'p1', grayscale: true, copies: 2, balance: true });
    expect(r.content[0].text).toMatch(/Created 9 copies from 5 image/);
    expect(r.content[0].text).toMatch(/Replaced 2 earlier copies/);
    expect(argsOf('studio_augment')[0]).toMatchObject({ projectId: 'p1', copies: 2, balance: true, replace: true,
      sampleIds: null, recipe: { grayscale: true } });
  });

  it('clear entfernt Kopien ohne Rezept', async () => {
    backend({ studio_list_projects: [PROJECT], studio_augment_clear: 7 });
    const r = await run('studio_augment', { project_id: 'p1', clear: true });
    expect(r.content[0].text).toContain('Removed 7 augmented copies');
  });

  it('copies ausserhalb 1..10 ist ein Argumentfehler', async () => {
    backend({ studio_list_projects: [PROJECT] });
    await expect(run('studio_augment', { project_id: 'p1', flip_h: true, copies: 50 })).rejects.toThrow(/1 to 10/);
  });
});

describe('datasets_augment*', () => {
  it('Vorschau meldet ein ungeteiltes Dataset als Fehler', async () => {
    backend({
      list_all_datasets: [DATASET], list_datasets: [DATASET],
      dataset_augment_probe: { kind: '', train_images: 0, total_images: 3, samples: [], problem: 'Das Dataset ist nicht aufgeteilt.', problem_code: 'not_split' },
    });
    await expect(run('datasets_augment_preview', { dataset_id: 'd1', flip_h: true })).rejects.toThrow(/not split into train/);
  });

  it('Lauf erzeugt ein neues Dataset', async () => {
    backend({
      list_all_datasets: [DATASET], list_datasets: [DATASET],
      dataset_augment: { dataset: { ...DATASET, id: 'd2', name: 'Poller (augmented)' }, train_images: 10, created: 30, dropped_boxes: 0, unreadable: 0 },
    });
    const r = await run('datasets_augment', { dataset_id: 'd1', brightness: 0.3, copies: 3 });
    expect(r.content[0].text).toContain('New dataset "Poller (augmented)" (id d2): 30 copies of 10 train image(s)');
    expect(argsOf('dataset_augment')[0]).toMatchObject({ datasetId: 'd1', copies: 3, name: 'Poller (augmented)', recipe: { brightness: 0.3 } });
  });
});
