// Rezept der Augmentation: was die Oberflaeche an das Backend schickt.

import { describe, it, expect, beforeEach } from 'vitest';
import {
  DEFAULT_STATE, enabledOps, estimate, loadState, recipeFromArgs, riskyOps, saveState, toRecipe,
} from '../augment/augmentRecipe';

describe('augmentRecipe', () => {
  beforeEach(() => localStorage.clear());

  it('ausgeschaltete Abwandlungen sind 0 oder false', () => {
    const r = toRecipe({ on: ['flip_h', 'rotate'], strength: { rotate: 12, zoom: 0.3 } });
    expect(r.flip_h).toBe(true);
    expect(r.rotate).toBe(12);
    expect(r.zoom).toBe(0);
    expect(r.grayscale).toBe(false);
    expect(enabledOps(r)).toEqual(['flip_h', 'rotate']);
  });

  it('Regler bleiben in ihren Grenzen', () => {
    const r = toRecipe({ on: ['rotate', 'noise'], strength: { rotate: 400, noise: -1 } });
    expect(r.rotate).toBe(45);
    expect(r.noise).toBe(0);
  });

  it('MCP-Argumente: Zahlen begrenzt, true bei Reglern heisst Standardstaerke, Unbekanntes faellt weg', () => {
    const r = recipeFromArgs({ rotate: 90, brightness: true, grayscale: true, flip_h: 'ja', foo: 1 });
    expect(r.rotate).toBe(45);
    expect(r.brightness).toBe(0.25);
    expect(r.grayscale).toBe(true);
    expect(r.flip_h).toBe(false);
    expect(enabledOps(r)).toEqual(['rotate', 'brightness', 'grayscale']);
  });

  it('merkt sich den Stand und uebersteht kaputten Speicher', () => {
    saveState({ on: ['grayscale'], strength: { rotate: 20 } });
    expect(loadState().on).toEqual(['grayscale']);
    expect(loadState().strength.rotate).toBe(20);
    localStorage.setItem('ft_augment_recipe', '{kaputt');
    expect(loadState()).toEqual(DEFAULT_STATE);
    localStorage.setItem('ft_augment_recipe', JSON.stringify({ on: ['flip_h', 'gibtsnicht'] }));
    expect(loadState().on).toEqual(['flip_h']);
  });

  it('warnt bei Spiegeln und Drehen, schaetzt die Menge', () => {
    expect(riskyOps({ on: ['brightness'], strength: {} })).toEqual([]);
    expect(riskyOps({ on: ['flip_v', 'rotate90'], strength: {} })).toEqual(['flip_v', 'rotate90']);
    expect(estimate(120, 3)).toBe(360);
    expect(estimate(-1, 3)).toBe(0);
  });
});
