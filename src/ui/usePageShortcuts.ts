// Seiten-Kuerzel mit ⌘ (bzw. Strg) — etwa ⌘N fuer "Neu", ⌘↵ fuer "Starten".
//
// Die Kuerzel gelten, solange die Seite gemountet und `enabled` wahr ist (z. B.
// kein Dialog offen). In Eingabefeldern bleiben ⌘N/⌘E/⌘L beim Feld; nur ⌘↵ und
// ⌘. greifen auch dort, weil man sie gerade nach dem Tippen braucht.
// Die Handler werden bei jedem Tastendruck frisch gelesen (kein veralteter State).

import { useEffect, useRef } from 'react';

/** Taste nach ⌘: ein Buchstabe ('n'), 'enter' oder '.'. */
export type PageShortcutKey = string;

const AUCH_IM_FELD = new Set(['enter', '.']);

export function usePageShortcuts(map: Record<PageShortcutKey, (() => void) | undefined>, enabled = true): void {
  const ref = useRef(map);
  ref.current = map;
  useEffect(() => {
    if (!enabled) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || !(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey) return;
      const key = e.key === 'Enter' ? 'enter' : e.key.toLowerCase();
      const fn = ref.current[key];
      if (!fn) return;
      const el = e.target as HTMLElement | null;
      const imFeld = !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
      if (imFeld && !AUCH_IM_FELD.has(key)) return;
      e.preventDefault();
      fn();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [enabled]);
}
