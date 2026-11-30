import { describe, expect, it } from 'vitest';
import { adoptBackendJob, type TrainingState } from '../TrainingContext';

const base: TrainingState = {
  isDashMinimized: false, showDashboard: false, currentJob: null, lossPoints: [], statusMessage: null,
  sessionId: '', dashStartedAt: 0, completedVersionId: null, mode: 'standard', modelName: '', datasetName: '',
  config: null, startedBy: null,
};

const job = {
  id: 'train_abc', status: 'running' as const, model_name: 'YOLOv8 (Ultralytics)', dataset_name: 'FruitDet Obst',
  started_at: '2026-11-30T10:00:00Z',
  progress: { epoch: 3, total_epochs: 50, step: 30, total_steps: 500, train_loss: 0.84, progress_percent: 6 },
};

describe('KI-gestartetes Training in der App', () => {
  it('uebernimmt ein laufendes Training als Kapsel mit Herkunft', () => {
    const s = adoptBackendJob(base, job, 'Claude')!;
    expect(s.currentJob?.id).toBe('train_abc');
    expect(s.currentJob?.progress.epoch).toBe(3);
    expect(s.currentJob?.progress.val_loss).toBeNull();
    expect([s.showDashboard, s.isDashMinimized]).toEqual([true, true]);
    expect([s.modelName, s.datasetName, s.startedBy]).toEqual(['YOLOv8 (Ultralytics)', 'FruitDet Obst', 'Claude']);
    expect(s.dashStartedAt).toBe(Date.parse('2026-11-30T10:00:00Z'));
  });

  it('laesst ein schon bekanntes Training in Ruhe, ergaenzt nur die Herkunft', () => {
    const known = adoptBackendJob(base, job, null)!;
    expect(adoptBackendJob(known, job, null)).toBeNull();
    expect(adoptBackendJob(known, job, 'ChatGPT')?.startedBy).toBe('ChatGPT');
  });

  it('ignoriert beendete Trainings und Dev-Trainings', () => {
    expect(adoptBackendJob(base, { ...job, status: 'completed' }, null)).toBeNull();
    expect(adoptBackendJob(base, { ...job, id: 'dev_1' }, null)).toBeNull();
    expect(adoptBackendJob(base, null, null)).toBeNull();
  });
});
