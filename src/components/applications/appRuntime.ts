// AppRuntime fuer die App: Modelle ueber das Hosting (wird bei Bedarf
// aufgenommen und beim ersten Aufruf geladen), Dateien ueber apps_* in Rust.

import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import type { AppDoc, AppNode } from './appModel';
import type { AppRuntime, InferRequest, InferResultLike } from './appEngine';

export interface ModelChoice {
  id: string;
  name: string;
  model_type: string | null;
  versions: { id: string; name: string; is_root: boolean; version_number: number }[];
}

export function versionLabel(v: { name: string; is_root: boolean }, original: string): string {
  return v.is_root ? original : v.name;
}

/** Eigene Modelle mit Versionen (neueste zuerst) */
export function useModelChoices(): { models: ModelChoice[]; loading: boolean } {
  const [models, setModels] = useState<ModelChoice[]>([]);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let alive = true;
    Promise.all([
      invoke<{ id: string; name: string; model_type: string | null }[]>('list_models').catch(() => []),
      invoke<{ id: string; name: string; versions: ModelChoice['versions'] }[]>('list_models_with_version_tree').catch(() => []),
    ]).then(([list, trees]) => {
      if (!alive) return;
      setModels(trees.filter(tr => tr.versions.length > 0).map(tr => ({
        id: tr.id,
        name: tr.name,
        model_type: list.find(m => m.id === tr.id)?.model_type ?? null,
        versions: [...tr.versions].sort((a, b) => b.version_number - a.version_number),
      })).sort((a, b) => a.name.localeCompare(b.name)));
    }).finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, []);
  return { models, loading };
}

export function tauriRuntime(): AppRuntime {
  const ensured = new Set<string>();
  return {
    async infer(node: AppNode, req: InferRequest): Promise<InferResultLike> {
      const c = node.config;
      if (!c.versionId) throw new Error('no-model');
      if (!ensured.has(c.versionId)) {
        const name = c.versionName && c.versionName !== c.modelName ? `${c.modelName} · ${c.versionName}` : (c.modelName || node.label);
        await invoke('apps_ensure_hosted', { versionId: c.versionId, modelId: c.modelId, name });
        ensured.add(c.versionId);
      }
      return invoke<InferResultLike>('hosting_infer', {
        id: c.versionId,
        requestId: `app-${node.key}-${Date.now()}`,
        input: { text: req.text ?? '', file_path: req.file ?? null, question: req.question ?? null, params: req.params ?? null, stream: false },
      });
    },
    listFolder: (path, extensions, recursive) => invoke<string[]>('apps_list_folder', { path, extensions, recursive }),
    readText: path => invoke<string>('apps_read_text', { path }),
    writeText: (path, content, append, header) => invoke('apps_write_text', { path, content, append, header: header ?? null }),
    copyFile: (src, folder, sub) => invoke<string>('apps_copy_file', { src, folder, sub }),
    cropImage: (src, rects, folder, padding) => invoke<(string | null)[]>('apps_crop_image', {
      src, folder, padding, rects: rects.map(r => ({ x1: r.x1, y1: r.y1, x2: r.x2, y2: r.y2, normalized: r.normalized, label: r.label })),
    }),
  };
}

export const appsApi = {
  list: () => invoke<AppDoc[]>('apps_list'),
  get: (id: string) => invoke<AppDoc>('apps_get', { id }),
  save: (doc: AppDoc) => invoke<AppDoc>('apps_save', { doc }),
  remove: (id: string) => invoke('apps_delete', { id }),
};
