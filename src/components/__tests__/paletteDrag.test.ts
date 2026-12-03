import { describe, expect, it, vi } from 'vitest';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { startPaletteDrag } from '../ui/paletteDrag';

const down = (x: number, y: number) => {
  const preventDefault = vi.fn();
  return { e: { button: 0, clientX: x, clientY: y, preventDefault } as unknown as ReactPointerEvent, preventDefault };
};
const pointer = (type: string, x: number, y: number) => {
  window.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y, bubbles: true }));
};

describe('startPaletteDrag', () => {
  it('verhindert Text-Markieren und meldet das Ablegen mit Position', () => {
    const drops: unknown[] = [];
    const onDrop = (e: Event) => drops.push((e as CustomEvent).detail);
    window.addEventListener('ft-palette-drop', onDrop);
    const { e, preventDefault } = down(10, 10);
    startPaletteDrag(e, 'app-node:model', 'Model');
    expect(preventDefault).toHaveBeenCalled();
    pointer('pointermove', 60, 80);
    expect(document.querySelector('[data-palette-ghost]')).not.toBeNull();
    pointer('pointerup', 300, 200);
    expect(document.querySelector('[data-palette-ghost]')).toBeNull();
    expect(drops).toEqual([{ payload: 'app-node:model', x: 300, y: 200 }]);
    window.removeEventListener('ft-palette-drop', onDrop);
  });

  it('ein Klick ohne Bewegung legt nichts ab', () => {
    const drops: unknown[] = [];
    const onDrop = (e: Event) => drops.push(e);
    window.addEventListener('ft-palette-drop', onDrop);
    startPaletteDrag(down(10, 10).e, 'x', 'X');
    pointer('pointerup', 11, 11);
    expect(drops).toHaveLength(0);
    window.removeEventListener('ft-palette-drop', onDrop);
  });
});
