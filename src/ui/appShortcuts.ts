// App-weite Tastenkuerzel und die Seitenliste fuer "Gehe zu …".
//
// Reihenfolge wie in der Seitenleiste: ⌘1 bis ⌘9 sind die ersten neun
// Eintraege dort, damit man die Zahl am Platz in der Leiste ablesen kann.
// Danach folgen die Seiten ohne Zahl. ⌘, oeffnet wie in jeder Mac-App die
// Einstellungen, ⌘/ die Uebersicht aller Kuerzel.

import type { AppView } from './navigationEvents';

export interface NavEntry {
  id: AppView;
  /** Uebersetzungsschluessel des Seitennamens (wie in der Seitenleiste). */
  key: string;
  shortcut?: string;
  /** Nur fuer Konten in einem Team. */
  teamOnly?: boolean;
}

export const NAV_ENTRIES: NavEntry[] = [
  { id: 'home',         key: 'sidebar.home',              shortcut: '⌘1' },
  { id: 'models',       key: 'sidebar.nav.models',        shortcut: '⌘2' },
  { id: 'versions',     key: 'sidebar.nav.versions',      shortcut: '⌘3' },
  { id: 'dataset',      key: 'sidebar.nav.datasets',      shortcut: '⌘4' },
  { id: 'training',     key: 'sidebar.nav.training',      shortcut: '⌘5' },
  { id: 'analysis',     key: 'sidebar.nav.analysis',      shortcut: '⌘6' },
  { id: 'tests',        key: 'sidebar.nav.tests',         shortcut: '⌘7' },
  { id: 'laboratory',   key: 'sidebar.nav.laboratory',    shortcut: '⌘8' },
  { id: 'hosting',      key: 'sidebar.nav.hosting',       shortcut: '⌘9' },
  { id: 'applications', key: 'sidebar.nav.applications' },
  { id: 'synapse',      key: 'sidebar.nav.synapse' },
  { id: 'studio',       key: 'studio.title' },
  { id: 'team',         key: 'sidebar.nav.team',          teamOnly: true },
  { id: 'settings',     key: 'sidebar.settings',          shortcut: '⌘,' },
];

/** Kuerzel einer Seite fuer Tooltips der Seitenleiste ("Modelle (⌘2)"). */
export function navShortcut(view: string): string | undefined {
  return NAV_ENTRIES.find(n => n.id === view)?.shortcut;
}

/**
 * "?" allein oeffnet die Kuerzel-Uebersicht (ausserhalb von Eingabefeldern).
 * Auf deutschen Tastaturen ist ⌘/ = ⌘⇧7; dazu gibt es den Eintrag im
 * Hilfe-Menue der Menueleiste, der ⌘/ nativ abfaengt.
 */
export function isHelpKey(e: Pick<KeyboardEvent, 'key' | 'metaKey' | 'ctrlKey' | 'altKey'>): boolean {
  return e.key === '?' && !e.metaKey && !e.ctrlKey && !e.altKey;
}

/** Ereignis der Menueleiste (Hilfe → Tastenkuerzel), gesendet vom Rust-Teil. */
export const SHORTCUT_HELP_EVENT = 'open-shortcut-help';

export type GlobalShortcut =
  | { kind: 'navigate'; view: AppView }
  | { kind: 'help' };

/**
 * Welches app-weite Kuerzel ein Tastendruck ausloest — oder null.
 * Nur mit ⌘ (bzw. Strg) und ohne Shift/Alt; die Seiten behalten so ihre
 * eigenen Kuerzel (Zahlen ohne ⌘ waehlen im Dataset Builder die Klasse).
 */
export function matchGlobalShortcut(e: Pick<KeyboardEvent, 'key' | 'metaKey' | 'ctrlKey' | 'shiftKey' | 'altKey'>): GlobalShortcut | null {
  if (!(e.metaKey || e.ctrlKey) || e.altKey) return null;
  // ⌘/ ist auf deutschen Tastaturen ⇧7 — Shift hier also zulassen.
  if (e.key === '/' || e.key === '?') return { kind: 'help' };
  if (e.shiftKey) return null;
  if (e.key === ',') return { kind: 'navigate', view: 'settings' };
  if (e.key >= '1' && e.key <= '9' && e.key.length === 1) {
    const entry = NAV_ENTRIES.find(n => n.shortcut === `⌘${e.key}`);
    return entry ? { kind: 'navigate', view: entry.id } : null;
  }
  return null;
}
