// AppContextMenu — app-weites Rechtsklick-Menü.
//
// Struktur (nur nicht-leere Abschnitte werden gezeigt):
//   1. Auswahl-Aktionen   — nur wenn Text markiert ist (Kopieren, AI Coach)
//   2. Seiten-Aktionen    — von der aktuell gemounteten Seite (Registry)
//   3. Globale Aktionen   — AI Coach öffnen
//   4. Navigation         — "Gehe zu …" (Untermenü, alle Seiten mit ⌘1–9)
//   5. Tastenkürzel       — Übersicht (⌘/), auch per Tastatur
//
// App-weite Kürzel (⌘1–9, ⌘, und ⌘/) hängen ebenfalls hier, damit Menü und
// Tastatur dieselbe Liste nutzen (ui/appShortcuts.ts).
//
// In Eingabefeldern (input/textarea/contenteditable) bleibt das native
// macOS-Menü aktiv — inkl. Apples Rechtschreib-Vorschlägen, die keine
// Web-API nachbauen kann.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Copy, Check, Sparkles, MessageSquarePlus, Compass, ChevronRight,
  Layers, Database, Play, BarChart3, FlaskConical, Microscope, Network, GitBranch,
  Home, Server, Workflow, Hammer, Users, Settings, Keyboard, X,
  type LucideIcon,
} from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';
import { openAICoach } from '../../ai/aiCoachEvents';
import { navigateTo, type AppView } from '../../ui/navigationEvents';
import { collectContextMenuActions, type ContextMenuAction } from '../../ui/contextMenuRegistry';
import { NAV_ENTRIES, matchGlobalShortcut, isHelpKey, SHORTCUT_HELP_EVENT } from '../../ui/appShortcuts';
import { listen } from '@tauri-apps/api/event';
import ModalPortal from './ModalPortal';

interface MenuState {
  x: number;
  y: number;
  selection: string;
  pageActions: ContextMenuAction[];
}

interface Row {
  id: string;
  label: string;
  icon?: LucideIcon;
  onSelect: () => void;
  disabled?: boolean;
  danger?: boolean;
  accent?: boolean;
  shortcut?: string;
  submenu?: Row[];
}

interface Section {
  rows: Row[];
  heading?: string;
}

const MENU_WIDTH = 248;

const NAV_ICONS: Record<AppView, LucideIcon> = {
  home: Home, models: Layers, versions: GitBranch, dataset: Database,
  training: Play, analysis: BarChart3, tests: FlaskConical, laboratory: Microscope,
  hosting: Server, applications: Workflow, synapse: Network, studio: Hammer,
  team: Users, settings: Settings,
};

const ROW_H = 36;

export default function AppContextMenu({ hasTeam = false }: { hasTeam?: boolean }) {
  const { t, language } = useLanguage();
  const [menu, setMenu] = useState<MenuState | null>(null);
  const [copied, setCopied] = useState(false);
  const [openSub, setOpenSub] = useState<string | null>(null);
  // Verschiebung des Untermenues nach oben, damit es unten nicht abgeschnitten wird
  const [subShift, setSubShift] = useState(0);
  const [showHelp, setShowHelp] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);
  // War vor dem Rechtsklick schon Text markiert? WebKit markiert beim
  // Rechtsklick das Wort unter dem Zeiger — das soll kein Kopieren anbieten.
  const hadSelectionRef = useRef(false);

  const close = useCallback(() => { setMenu(null); setCopied(false); setOpenSub(null); }, []);

  // App-weite Kuerzel: ⌘1–9 Seiten, ⌘, Einstellungen, ⌘/ Uebersicht
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (isHelpKey(e)) {
        const el = e.target as HTMLElement | null;
        const imFeld = !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
        if (imFeld) return;
        e.preventDefault();
        close();
        setShowHelp(v => !v);
        return;
      }
      const hit = matchGlobalShortcut(e);
      if (!hit) return;
      if (hit.kind === 'navigate' && hit.view === 'team' && !hasTeam) return;
      e.preventDefault();
      close();
      if (hit.kind === 'help') setShowHelp(v => !v);
      else { setShowHelp(false); navigateTo(hit.view); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [close, hasTeam]);

  // Hilfe → Tastenkuerzel (⌘/) aus der Menueleiste
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let disposed = false;
    listen(SHORTCUT_HELP_EVENT, () => { close(); setShowHelp(true); })
      .then(fn => { if (disposed) fn(); else unlisten = fn; })
      .catch(() => { /* ausserhalb von Tauri (Tests, Vorschau) */ });
    return () => { disposed = true; if (unlisten) { try { unlisten(); } catch { /* schon weg */ } } };
  }, [close]);

  useEffect(() => {
    const onContextMenu = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      // Eingabefelder: natives Apple-Menü (mit Vorschlägen) durchlassen
      if (target?.closest('input, textarea, select, [contenteditable=""], [contenteditable="true"]')) {
        close();
        return;
      }
      e.preventDefault();
      let selection = window.getSelection()?.toString().trim() ?? '';
      if (!hadSelectionRef.current && selection) {
        // nur von WebKit beim Rechtsklick markiert — nicht anbieten, Markierung weg
        window.getSelection()?.removeAllRanges();
        selection = '';
      }
      hadSelectionRef.current = false;
      const pageActions = collectContextMenuActions({ target, x: e.clientX, y: e.clientY });
      setCopied(false);
      setOpenSub(null);
      setMenu({ x: e.clientX, y: e.clientY, selection, pageActions });
    };
    const onKeyDown = (e: KeyboardEvent) => { if (e.key === 'Escape') { close(); setShowHelp(false); } };
    // Vor WebKits Wortmarkierung festhalten, ob schon etwas markiert war.
    // Ohne vorheriges mousedown (Tastatur-Kontextmenue, Tests) gilt die Markierung.
    let nachMausdruck = false;
    const onPointerDown = (e: MouseEvent) => {
      if (e.button === 2 || (e.button === 0 && e.ctrlKey)) {
        hadSelectionRef.current = !!window.getSelection()?.toString().trim();
        nachMausdruck = true;
      }
    };
    const onContextMenuCapture = () => {
      if (!nachMausdruck) hadSelectionRef.current = true;
      nachMausdruck = false;
    };
    document.addEventListener('mousedown', onPointerDown, true);
    document.addEventListener('contextmenu', onContextMenuCapture, true);
    document.addEventListener('contextmenu', onContextMenu);
    document.addEventListener('keydown', onKeyDown);
    window.addEventListener('blur', close);
    window.addEventListener('resize', close);
    document.addEventListener('scroll', close, true);
    return () => {
      document.removeEventListener('mousedown', onPointerDown, true);
      document.removeEventListener('contextmenu', onContextMenuCapture, true);
      document.removeEventListener('contextmenu', onContextMenu);
      document.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('blur', close);
      window.removeEventListener('resize', close);
      document.removeEventListener('scroll', close, true);
    };
  }, [close]);

  useEffect(() => {
    if (!menu) return;
    const onMouseDown = (e: MouseEvent) => {
      if (!menuRef.current?.contains(e.target as Node)) close();
    };
    document.addEventListener('mousedown', onMouseDown);
    return () => document.removeEventListener('mousedown', onMouseDown);
  }, [menu, close]);

  const handleCopy = useCallback(async (text: string) => {
    try { await navigator.clipboard.writeText(text); }
    catch { try { document.execCommand('copy'); } catch { /* ignore */ } }
    setCopied(true);
    setTimeout(close, 450);
  }, [close]);

  // ── Menüzeilen in Sektionen aufbauen ──────────────────────────────────────
  const sections = useMemo<Section[]>(() => {
    if (!menu) return [];
    const en = (language ?? '').toLowerCase().startsWith('en');
    const result: Section[] = [];

    // 1. Auswahl
    if (menu.selection) {
      const sel = menu.selection;
      result.push({ rows: [
        {
          id: 'copy',
          label: copied ? t('contextMenu.copied') : t('contextMenu.copy'),
          icon: copied ? Check : Copy,
          onSelect: () => handleCopy(sel),
        },
        {
          id: 'ask-coach-sel',
          label: t('contextMenu.askCoach'),
          icon: Sparkles,
          accent: true,
          onSelect: () => {
            openAICoach({
              prefill: en
                ? `Regarding this from FrameTrain:\n\n"${sel.slice(0, 1500)}"\n\n`
                : `Zu diesem Inhalt aus FrameTrain:\n\n"${sel.slice(0, 1500)}"\n\n`,
            });
            close();
          },
        },
      ] });
    }

    // 2. Seiten-Aktionen — je Gruppe ein Abschnitt mit eigener Ueberschrift,
    //    in der Reihenfolge, in der die Seite sie liefert (Box, Bild, Projekt).
    const alsZeile = (a: ContextMenuAction): Row => ({
      id: a.id,
      label: a.label,
      icon: a.icon,
      disabled: a.disabled,
      danger: a.danger,
      shortcut: a.shortcut,
      submenu: a.submenu?.map(alsZeile),
      onSelect: () => { if (!a.disabled) { a.onSelect(); close(); } },
    });
    const gruppen: { heading?: string; rows: Row[] }[] = [];
    for (const a of menu.pageActions) {
      const letzte = gruppen[gruppen.length - 1];
      if (letzte && letzte.heading === a.group) letzte.rows.push(alsZeile(a));
      else gruppen.push({ heading: a.group, rows: [alsZeile(a)] });
    }
    result.push(...gruppen);

    // 3. Globale Aktion + Navigation
    result.push({ rows: [
      {
        id: 'coach-open',
        label: t('contextMenu.openCoach'),
        icon: MessageSquarePlus,
        onSelect: () => { openAICoach({ newChat: true }); close(); },
      },
      {
        id: 'nav',
        label: t('contextMenu.goto'),
        icon: Compass,
        onSelect: () => {},
        submenu: NAV_ENTRIES.filter(n => hasTeam || !n.teamOnly).map((n) => ({
          id: `nav-${n.id}`,
          label: t(n.key),
          icon: NAV_ICONS[n.id],
          shortcut: n.shortcut,
          onSelect: () => { navigateTo(n.id); close(); },
        })),
      },
      {
        id: 'shortcuts',
        label: t('contextMenu.shortcuts'),
        icon: Keyboard,
        shortcut: '⌘/',
        onSelect: () => { setShowHelp(true); close(); },
      },
    ] });

    return result;
  }, [menu, copied, language, t, handleCopy, close, hasTeam]);

  const help = showHelp ? <ShortcutHelp hasTeam={hasTeam} onClose={() => setShowHelp(false)} /> : null;

  if (!menu) return help;

  // Menühöhe grob schätzen für Viewport-Klemmung
  const rowCount = sections.reduce((n, s) => n + s.rows.length + (s.heading ? 1 : 0), 0) + sections.length;
  const estH = rowCount * 32 + 12;
  const x = Math.max(8, Math.min(menu.x, window.innerWidth - MENU_WIDTH - 8));
  const y = Math.max(8, Math.min(menu.y, window.innerHeight - estH - 8));
  const subLeft = x + MENU_WIDTH + 4 > window.innerWidth - 8;

  return (
    <>
    {help}
    <div
      ref={menuRef}
      className="fixed z-[10000] py-1.5 rounded-xl border border-white/10 bg-slate-900/95 backdrop-blur-md shadow-2xl select-none"
      style={{ left: x, top: y, width: MENU_WIDTH, animation: 'ft-ctx-in 0.1s ease-out' }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <style>{`@keyframes ft-ctx-in { from { opacity: 0; transform: scale(0.97); } to { opacity: 1; transform: scale(1); } }`}</style>
      {sections.map((section, si) => (
        <div key={si}>
          {si > 0 && <div className="my-1 border-t border-white/10" />}
          {section.heading && (
            <div className="px-3 pt-1 pb-0.5 text-[10px] font-semibold uppercase tracking-wide text-gray-500">
              {section.heading}
            </div>
          )}
          {section.rows.map((row) => (
            <div
              key={row.id}
              className="relative"
              onMouseEnter={(e) => {
                setOpenSub(row.submenu ? row.id : null);
                if (row.submenu) {
                  const top = e.currentTarget.getBoundingClientRect().top;
                  const h = row.submenu.length * ROW_H + 12;
                  setSubShift(Math.min(0, window.innerHeight - 8 - (top + h)));
                }
              }}
            >
              <button
                onClick={() => { if (!row.submenu) row.onSelect(); }}
                disabled={row.disabled}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-left text-sm transition-colors ${
                  row.disabled
                    ? 'text-gray-600 cursor-default'
                    : row.accent
                      ? 'text-violet-300 hover:bg-violet-500/15'
                      : row.danger
                        ? 'text-red-300 hover:bg-red-500/15'
                        : 'text-gray-200 hover:bg-white/10'
                }`}
              >
                {row.icon && <row.icon className="w-3.5 h-3.5 flex-shrink-0" />}
                <span className="flex-1 truncate">{row.label}</span>
                {row.shortcut && (
                  <span className="text-[11px] font-mono text-gray-500 flex-shrink-0">{row.shortcut}</span>
                )}
                {row.submenu && <ChevronRight className="w-3.5 h-3.5 text-gray-500 flex-shrink-0" />}
              </button>

              {row.submenu && openSub === row.id && (
                <div
                  className="absolute py-1.5 rounded-xl border border-white/10 bg-slate-900/95 backdrop-blur-md shadow-2xl"
                  style={{ top: subShift, width: MENU_WIDTH - 30, [subLeft ? 'right' : 'left']: MENU_WIDTH - 2 } as React.CSSProperties}
                >
                  {row.submenu.map((sub) => (
                    <button
                      key={sub.id}
                      onClick={sub.onSelect}
                      disabled={sub.disabled}
                      className={`w-full flex items-center gap-2.5 px-3 py-2 text-left text-sm transition-colors ${sub.disabled ? 'text-gray-600 cursor-default' : 'text-gray-200 hover:bg-white/10'}`}
                    >
                      {sub.icon && <sub.icon className="w-3.5 h-3.5 flex-shrink-0 text-gray-400" />}
                      <span className="flex-1 truncate">{sub.label}</span>
                      {sub.shortcut && (
                        <span className="text-[11px] font-mono text-gray-500 flex-shrink-0">{sub.shortcut}</span>
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      ))}
    </div>
    </>
  );
}

// ── Uebersicht der Tastenkuerzel (⌘/) ──────────────────────────────────────
// Der Seitenteil kommt aus denselben Eintraegen wie das Rechtsklick-Menue —
// so bleibt die Liste ohne eigene Pflege aktuell.

function ShortcutHelp({ hasTeam, onClose }: { hasTeam: boolean; onClose: () => void }) {
  const { t } = useLanguage();
  const pageGroups = useMemo(() => {
    const groups: { heading: string; rows: { label: string; shortcut: string }[] }[] = [];
    const seen = new Set<string>();
    for (const a of collectContextMenuActions({ target: null, forHelp: true })) {
      if (!a.shortcut) continue;
      const k = `${a.label}|${a.shortcut}`;
      if (seen.has(k)) continue;
      seen.add(k);
      const heading = a.group ?? t('contextMenu.shortcutsPage');
      const g = groups.find(x => x.heading === heading);
      if (g) g.rows.push({ label: a.label, shortcut: a.shortcut });
      else groups.push({ heading, rows: [{ label: a.label, shortcut: a.shortcut }] });
    }
    return groups;
  }, [t]);

  const nav = NAV_ENTRIES.filter(n => n.shortcut && (hasTeam || !n.teamOnly));
  const global = [
    ...nav.map(n => ({ label: t(n.key), shortcut: n.shortcut! })),
    { label: t('contextMenu.shortcuts'), shortcut: '⌘/' },
    { label: t('contextMenu.closeKey'), shortcut: 'Esc' },
  ];

  const Liste = ({ heading, rows }: { heading: string; rows: { label: string; shortcut: string }[] }) => (
    <div>
      <div className="text-[10px] font-semibold uppercase tracking-wide text-gray-500 mb-1.5">{heading}</div>
      <div className="space-y-0.5">
        {rows.map(r => (
          <div key={`${r.label}${r.shortcut}`} className="flex items-center justify-between gap-3 text-sm py-1">
            <span className="text-gray-200 truncate">{r.label}</span>
            <kbd className="text-[11px] font-mono text-gray-400 border border-white/10 rounded px-1.5 py-0.5 flex-shrink-0">{r.shortcut}</kbd>
          </div>
        ))}
      </div>
    </div>
  );

  return (
    <ModalPortal>
      <div className="fixed inset-0 z-[10001] flex items-center justify-center bg-black/50 backdrop-blur-sm" onMouseDown={onClose}>
        <div
          role="dialog"
          aria-label={t('contextMenu.shortcuts')}
          className="w-[640px] max-w-[calc(100vw-32px)] max-h-[80vh] overflow-y-auto rounded-2xl border border-white/10 bg-slate-900/95 shadow-2xl p-6"
          onMouseDown={e => e.stopPropagation()}
        >
          <div className="flex items-center justify-between mb-5">
            <h2 className="text-white font-semibold flex items-center gap-2"><Keyboard className="w-4 h-4" />{t('contextMenu.shortcuts')}</h2>
            <button onClick={onClose} className="ft-icon-btn" aria-label={t('contextMenu.closeKey')}><X className="w-4 h-4" /></button>
          </div>
          <div className="grid grid-cols-2 gap-x-8 gap-y-5">
            <Liste heading={t('contextMenu.shortcutsGlobal')} rows={global} />
            {pageGroups.length > 0
              ? <div className="space-y-5">{pageGroups.map(g => <Liste key={g.heading} heading={g.heading} rows={g.rows} />)}</div>
              : <p className="text-sm text-gray-500">{t('contextMenu.shortcutsNone')}</p>}
          </div>
        </div>
      </div>
    </ModalPortal>
  );
}
