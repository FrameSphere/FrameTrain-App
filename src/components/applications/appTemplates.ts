// Vorlagen fuer neue Applications. Modelle bleiben leer: die waehlt man im
// Editor aus den eigenen Modellen.

import { emptyDoc, newId, newNode, type AppDoc, type AppEdge, type AppNode, type Handle, type NodeType } from './appModel';

export type TemplateId = 'blank' | 'sortImages' | 'textCheck' | 'speechSummary' | 'tableLabel';

export const TEMPLATES: { id: TemplateId; icon: string }[] = [
  { id: 'blank', icon: 'Plus' },
  { id: 'sortImages', icon: 'FolderInput' },
  { id: 'textCheck', icon: 'Split' },
  { id: 'speechSummary', icon: 'AudioLines' },
  { id: 'tableLabel', icon: 'Table' },
];

type Step = [NodeType, string, number, number, Record<string, any>?];

function build(name: string, steps: Step[], links: [number, number, Handle?][]): AppDoc {
  const doc = emptyDoc(name);
  const nodes: AppNode[] = [];
  for (const [type, label, x, y, config] of steps) nodes.push(newNode(type, label, nodes.map(n => n.key), x, y, config));
  const edges: AppEdge[] = links.map(([a, b, h]) => ({ id: newId('e'), source: nodes[a].id, target: nodes[b].id, sourceHandle: h ?? 'out' }));
  return { ...doc, nodes, edges };
}

/** Texte kommen aus applications.templates.<id>.*, Bausteinnamen aus applications.tpl.* */
export function createFromTemplate(id: TemplateId, name: string, t: (k: string) => string): AppDoc {
  const L = (k: string) => t(`applications.tpl.${k}`);
  switch (id) {
    case 'sortImages':
      return build(name, [
        ['input.folder', L('photos'), 0, 0, { accept: 'image' }],
        ['model', L('classifier'), 0, 130],
        ['condition', L('sure'), 0, 260, { field: 'confidence', op: 'gte', value: '0.8' }],
        ['output.sort', L('sorted'), -150, 400],
        ['output.table', L('unsure'), 150, 400, { path: '', format: 'csv' }],
      ], [[0, 1], [1, 2], [2, 3, 'yes'], [2, 4, 'no']]);
    case 'textCheck':
      return build(name, [
        ['input.text', L('text'), 0, 0],
        ['model', L('classifier'), 0, 130],
        ['condition', L('match'), 0, 260, { field: 'label', op: 'eq', value: '' }],
        ['template', L('answerYes'), -150, 400, { template: '{{input.label}} ({{input.confidence}})' }],
        ['output.result', L('result'), -150, 530],
      ], [[0, 1], [1, 2], [2, 3, 'yes'], [3, 4]]);
    case 'speechSummary':
      return build(name, [
        ['input.file', L('recording'), 0, 0, { accept: 'audio' }],
        ['model', L('speechToText'), 0, 130],
        ['template', L('prompt'), 0, 260, { template: `${L('promptText')}\n\n{{input.text}}` }],
        ['model', L('llm'), 0, 390, { maxTokens: 256 }],
        ['output.result', L('summary'), 0, 520],
      ], [[0, 1], [1, 2], [2, 3], [3, 4]]);
    case 'tableLabel':
      return build(name, [
        ['input.table', L('table'), 0, 0, { column: 'text' }],
        ['model', L('classifier'), 0, 130],
        ['output.table', L('labeled'), 0, 260, { format: 'csv' }],
      ], [[0, 1], [1, 2]]);
    default:
      return build(name, [['input.text', L('text'), 0, 0], ['output.result', L('result'), 0, 260]], [[0, 1]]);
  }
}
