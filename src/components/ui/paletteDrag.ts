// Bausteine aus einer Seitenleiste auf eine Flaeche ziehen, ohne HTML5-Drag-and-Drop.
//
// Mit "dragDropEnabled" (tauri.conf.json) faengt Tauri unter macOS das
// HTML5-drop-Event fuer Ziehen innerhalb der App ab: das gruene Plus erscheint,
// aber die Flaeche bekommt nie ein drop. Abschalten geht nicht, weil das Ablegen
// von Dateien aus dem Finder (Datensaetze, Dataset Builder, Hosting-Chat)
// genau diesen Weg braucht. Darum laeuft das Ziehen hier ueber Pointer-Events.

import { useEffect, type PointerEvent as ReactPointerEvent, type RefObject } from 'react';

const EVENT = 'ft-palette-drop';
const THRESHOLD = 4;

export interface PaletteDropDetail { payload: string; x: number; y: number }

/** Im onPointerDown eines Bausteins aufrufen. Ein Klick ohne Bewegung bleibt ein Klick. */
export function startPaletteDrag(e: ReactPointerEvent, payload: string, label: string, color = 'var(--ft-accent, #8b7cf6)') {
  if (e.button !== 0) return;
  // Kein Text-Markieren beim Ziehen: ohne das markiert WebKit die ganze
  // Bausteinliste bis zur Flaeche, und die Markierung bleibt danach stehen.
  // Der Klick (Baustein anhaengen) kommt trotzdem an.
  e.preventDefault();
  const startX = e.clientX;
  const startY = e.clientY;
  let ghost: HTMLDivElement | null = null;

  const move = (ev: PointerEvent) => {
    if (!ghost) {
      if (Math.hypot(ev.clientX - startX, ev.clientY - startY) < THRESHOLD) return;
      ghost = document.createElement('div');
      ghost.textContent = label;
      ghost.setAttribute('data-palette-ghost', '');
      ghost.style.cssText = [
        'position:fixed', 'left:0', 'top:0', 'z-index:100000', 'pointer-events:none',
        'padding:5px 11px', 'border-radius:8px', 'font-size:12px', 'white-space:nowrap',
        'background:var(--ft-panel, #1e1e24)', 'color:var(--ft-ink, #fff)',
        `border:1px solid ${color}`, 'box-shadow:0 8px 24px rgba(0,0,0,.35)', 'opacity:.95',
      ].join(';');
      document.body.appendChild(ghost);
      window.getSelection()?.removeAllRanges();
      document.body.style.userSelect = 'none';
      document.body.style.cursor = 'grabbing';
    }
    ghost.style.transform = `translate(${ev.clientX + 10}px, ${ev.clientY + 8}px)`;
  };

  const end = (ev: PointerEvent | null) => {
    window.removeEventListener('pointermove', move);
    window.removeEventListener('pointerup', up);
    window.removeEventListener('pointercancel', cancel);
    window.removeEventListener('keydown', key);
    if (!ghost) return;
    ghost.remove();
    ghost = null;
    window.getSelection()?.removeAllRanges();
    document.body.style.userSelect = '';
    document.body.style.cursor = '';
    // Der Klick nach dem Loslassen gehoert nicht mehr zum Baustein
    const swallow = (c: MouseEvent) => { c.stopPropagation(); c.preventDefault(); };
    window.addEventListener('click', swallow, { capture: true, once: true });
    window.setTimeout(() => window.removeEventListener('click', swallow, { capture: true }), 0);
    if (ev) window.dispatchEvent(new CustomEvent<PaletteDropDetail>(EVENT, { detail: { payload, x: ev.clientX, y: ev.clientY } }));
  };
  const up = (ev: PointerEvent) => end(ev);
  const cancel = () => end(null);
  const key = (ev: KeyboardEvent) => { if (ev.key === 'Escape') end(null); };

  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', up);
  window.addEventListener('pointercancel', cancel);
  window.addEventListener('keydown', key);
}

/** Nimmt Bausteine an, die ueber dem Element `ref` losgelassen werden. */
export function usePaletteDrop(ref: RefObject<HTMLElement | null>, onDrop: (payload: string, x: number, y: number) => void) {
  useEffect(() => {
    const handler = (e: Event) => {
      const { payload, x, y } = (e as CustomEvent<PaletteDropDetail>).detail;
      const el = ref.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      if (x < r.left || x > r.right || y < r.top || y > r.bottom) return;
      onDrop(payload, x, y);
    };
    window.addEventListener(EVENT, handler);
    return () => window.removeEventListener(EVENT, handler);
  }, [ref, onDrop]);
}
