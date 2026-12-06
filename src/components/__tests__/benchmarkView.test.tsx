// Farben im Streudiagramm "Ergebnis vs. Tempo" muessen zu Balken und Tabelle passen.
// Vorher wurde ab der vierten Modellfarbe grau gezeichnet (YOLOv8s grau, in der Tabelle gelb).
import { describe, it, expect, vi } from 'vitest';
import { render } from '@testing-library/react';

vi.mock('../../contexts/LanguageContext', () => ({
  useLanguage: () => ({ language: 'de' as const, t: (key: string) => key }),
}));

import { BenchmarkView } from '../BenchmarkView';
import { buildBenchmarks } from '../homeBenchmarks';
import { buildPipeline, type PipelineTest } from '../homePipeline';

const iso = (minAgo: number) => new Date(Date.now() - minAgo * 60000).toISOString();
const test = (model: string, map50: number, ms: number, minAgo: number): PipelineTest => ({
  id: `t-${model}`, model_id: model, model_name: model, version_id: `${model}-v1`, version_name: 'v1',
  dataset_name: 'traffic', status: 'completed', created_at: iso(minAgo), completed_at: iso(minAgo - 1),
  results: { metrics: { mAP50: map50 }, total_samples: 40, average_inference_time: ms / 1000 } as PipelineTest['results'],
});

const f = { date: () => '', ago: () => '', number: (v: number, d: number) => v.toFixed(d) };

describe('BenchmarkView', () => {
  it('zeichnet jeden Punkt im Streudiagramm in der Farbe seines Modells', () => {
    const models = ['a', 'b', 'c', 'd'];
    const rows = buildPipeline({
      models: models.map(id => ({ id, name: id })),
      datasets: [], trainings: [], hosts: [],
      tests: models.map((m, i) => test(m, 0.5 + i * 0.1, 40 + i * 20, 10 + i)),
    });
    const { tasks, withoutResult } = buildBenchmarks(rows, () => 'detect', () => true);
    const { container } = render(<BenchmarkView tasks={tasks} withoutResult={withoutResult} taskLabel={k => k} f={f} />);

    const dots = [...container.querySelectorAll('circle.ft-pop')].map(c => c.getAttribute('fill'));
    expect(dots).toEqual(['var(--ft-series-1)', 'var(--ft-series-2)', 'var(--ft-series-3)', 'var(--ft-series-4)']);
  });
});
