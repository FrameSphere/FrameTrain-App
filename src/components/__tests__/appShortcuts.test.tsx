// App-weite Kuerzel: ⌘1–9 folgen der Seitenleiste, ⌘, oeffnet die
// Einstellungen, ⌘/ die Uebersicht. "Gehe zu …" kennt alle Seiten, und
// Seiten-Kuerzel greifen nicht in Eingabefeldern.

import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';

vi.mock('../../ai/aiCoachEvents', () => ({ openAICoach: vi.fn() }));

import AppContextMenu from '../ui/AppContextMenu';
import { matchGlobalShortcut, NAV_ENTRIES } from '../../ui/appShortcuts';
import { onNavigate } from '../../ui/navigationEvents';
import { useContextMenuActions } from '../../ui/contextMenuRegistry';
import { usePageShortcuts } from '../../ui/usePageShortcuts';

const key = (k: string, extra: Partial<KeyboardEvent> = {}) =>
  ({ key: k, metaKey: true, ctrlKey: false, shiftKey: false, altKey: false, ...extra });

describe('matchGlobalShortcut', () => {
  it('ordnet ⌘1–9 der Reihenfolge der Seitenleiste zu', () => {
    expect(matchGlobalShortcut(key('1'))).toEqual({ kind: 'navigate', view: 'home' });
    expect(matchGlobalShortcut(key('2'))).toEqual({ kind: 'navigate', view: 'models' });
    expect(matchGlobalShortcut(key('3'))).toEqual({ kind: 'navigate', view: 'versions' });
    expect(matchGlobalShortcut(key('9'))).toEqual({ kind: 'navigate', view: 'hosting' });
    expect(matchGlobalShortcut(key(','))).toEqual({ kind: 'navigate', view: 'settings' });
    expect(matchGlobalShortcut(key('/'))).toEqual({ kind: 'help' });
    expect(matchGlobalShortcut(key('/', { shiftKey: true }))).toEqual({ kind: 'help' });
  });

  it('laesst Tasten ohne ⌘ und mit Shift den Seiten', () => {
    expect(matchGlobalShortcut(key('1', { metaKey: false }))).toBeNull();
    expect(matchGlobalShortcut(key('1', { shiftKey: true }))).toBeNull();
    expect(matchGlobalShortcut(key('0'))).toBeNull();
    expect(matchGlobalShortcut(key('n'))).toBeNull();
  });

  it('vergibt jedes Kuerzel nur einmal', () => {
    const k = NAV_ENTRIES.flatMap(n => (n.shortcut ? [n.shortcut] : []));
    expect(new Set(k).size).toBe(k.length);
  });
});

function Seite() {
  useContextMenuActions(() => [
    { id: 'x', group: 'Modelle', label: 'Importieren', shortcut: '⌘N', onSelect: () => {} },
  ]);
  return <div>Flaeche</div>;
}

describe('AppContextMenu', () => {
  it('zeigt in "Gehe zu …" alle Seiten mit Kuerzel, Team nur mit Team', () => {
    const { unmount } = render(<><Seite /><AppContextMenu /></>);
    fireEvent.contextMenu(screen.getByText('Flaeche'), { clientX: 10, clientY: 10 });
    fireEvent.mouseEnter(screen.getByText('Gehe zu …').closest('div')!);
    for (const k of ['Start', 'Applications', 'Hosting', 'Datensatz-Werkstatt', 'Einstellungen']) {
      expect(screen.getByText(k)).toBeInTheDocument();
    }
    expect(screen.queryByText('Team')).toBeNull();
    expect(screen.getByText('⌘1')).toBeInTheDocument();
    expect(screen.getByText('⌘,')).toBeInTheDocument();
    unmount();

    render(<><Seite /><AppContextMenu hasTeam /></>);
    fireEvent.contextMenu(screen.getByText('Flaeche'), { clientX: 10, clientY: 10 });
    fireEvent.mouseEnter(screen.getByText('Gehe zu …').closest('div')!);
    expect(screen.getByText('Team')).toBeInTheDocument();
  });

  it('navigiert mit ⌘2 und zeigt mit ⌘/ die Kuerzel der Seite', () => {
    const views: string[] = [];
    const off = onNavigate(v => views.push(v));
    render(<><Seite /><AppContextMenu /></>);

    fireEvent.keyDown(window, { key: '2', metaKey: true });
    expect(views).toEqual(['models']);

    fireEvent.keyDown(window, { key: '/', metaKey: true });
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent('Importieren');
    expect(dialog).toHaveTextContent('⌘N');
    expect(dialog).toHaveTextContent('⌘9');

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    off();
  });
});

describe('Hilfe und Markierung', () => {
  it('"?" oeffnet die Uebersicht, aber nicht im Eingabefeld', () => {
    render(<><Seite /><input aria-label="suche" /><AppContextMenu /></>);
    fireEvent.keyDown(screen.getByLabelText('suche'), { key: '?', shiftKey: true });
    expect(screen.queryByRole('dialog')).toBeNull();
    fireEvent.keyDown(window, { key: '?', shiftKey: true });
    expect(screen.getByRole('dialog')).toHaveTextContent('Importieren');
  });

  it('bietet kein Kopieren an, wenn erst der Rechtsklick das Wort markiert hat', () => {
    render(<><Seite /><AppContextMenu /></>);
    const flaeche = screen.getByText('Flaeche');
    const markieren = () => {
      const r = document.createRange();
      r.selectNodeContents(flaeche);
      window.getSelection()!.removeAllRanges();
      window.getSelection()!.addRange(r);
    };

    // vorher nichts markiert -> WebKit markiert beim Rechtsklick
    window.getSelection()!.removeAllRanges();
    fireEvent.mouseDown(flaeche, { button: 2 });
    markieren();
    fireEvent.contextMenu(flaeche, { clientX: 10, clientY: 10 });
    expect(screen.queryByText('Kopieren')).toBeNull();
    expect(window.getSelection()!.toString()).toBe('');
    fireEvent.keyDown(document, { key: 'Escape' });

    // vorher bewusst markiert -> Kopieren bleibt
    markieren();
    fireEvent.mouseDown(flaeche, { button: 2 });
    fireEvent.contextMenu(flaeche, { clientX: 10, clientY: 10 });
    expect(screen.getByText('Kopieren')).toBeInTheDocument();
  });
});

function KuerzelSeite({ onNeu, onStart }: { onNeu: () => void; onStart: () => void }) {
  usePageShortcuts({ n: onNeu, enter: onStart });
  return <input aria-label="feld" />;
}

describe('usePageShortcuts', () => {
  it('⌘N greift nicht im Eingabefeld, ⌘↵ schon', () => {
    const onNeu = vi.fn();
    const onStart = vi.fn();
    render(<KuerzelSeite onNeu={onNeu} onStart={onStart} />);
    const feld = screen.getByLabelText('feld');

    fireEvent.keyDown(feld, { key: 'n', metaKey: true });
    expect(onNeu).not.toHaveBeenCalled();
    fireEvent.keyDown(feld, { key: 'Enter', metaKey: true });
    expect(onStart).toHaveBeenCalledTimes(1);

    fireEvent.keyDown(window, { key: 'n', metaKey: true });
    expect(onNeu).toHaveBeenCalledTimes(1);
  });
});
