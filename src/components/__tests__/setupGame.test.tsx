// Spiel im Setup: faire Karten, falsche Antwort haelt die Karte, Runden wechseln.
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import de from '../../locales/de.json';
import en from '../../locales/en.json';

vi.mock('../../contexts/LanguageContext', () => ({
  useLanguage: () => ({
    t: (k: string, p?: Record<string, unknown>) => k.replace('firstLaunch.game.', '') + (p ? ` ${p.n}/${p.total}` : ''),
  }),
}));

import SetupGame, { CARDS_PER_ROUND, KINDS, makeCards, resetSetupGame } from '../SetupGame';

beforeEach(() => resetSetupGame());

const press = (key: string) => fireEvent.keyDown(window, { key });
/** Welche Taste ist richtig? Schraube links, Mutter rechts */
const right = () => (screen.getByRole('img').getAttribute('aria-label') === 'looks.screw' ? 'ArrowLeft' : 'ArrowRight');
const flip = (key: string) => (key === 'ArrowLeft' ? 'ArrowRight' : 'ArrowLeft');

describe('SetupGame', () => {
  it('jede Antwort gleich oft, kein Satz doppelt', () => {
    for (let round = 0; round < 30; round++) {
      const cards = makeCards(round);
      expect(cards.filter(c => c.answer === 0)).toHaveLength(CARDS_PER_ROUND / 2);
      expect(new Set(cards.map(c => `${c.answer}-${c.text}`)).size).toBe(CARDS_PER_ROUND);
    }
  });

  it('falsch bleibt stehen und zaehlt, danach kommt die naechste Art', () => {
    render(<SetupGame />);
    press(flip(right()));
    expect(screen.getByText('wrong')).toBeTruthy();
    expect(screen.getByText('count 1/6')).toBeTruthy();
    for (let i = 0; i < CARDS_PER_ROUND; i++) press(right());
    expect(screen.getByText('score 5/6')).toBeTruthy();
    expect(screen.getByText('image.facts.0')).toBeTruthy();
    press('ArrowLeft'); // nach der Runde ohne Wirkung
    expect(document.activeElement?.textContent).toBe('next');
    fireEvent.click(screen.getByText('next'));
    expect(screen.getByText('text.question')).toBeTruthy();
  });

  it('zweite Ladeseite macht mit der naechsten Runde weiter', () => {
    const { unmount } = render(<SetupGame />);
    for (let i = 0; i < CARDS_PER_ROUND; i++) press(right());
    fireEvent.click(screen.getByText('next'));
    unmount();
    render(<SetupGame />);
    expect(screen.getByText('text.question')).toBeTruthy();
  });

  it('alle Texte sind in beiden Sprachen da', () => {
    for (const { firstLaunch: { game } } of [de, en]) {
      for (const kind of KINDS) {
        expect(Object.keys(game[kind].facts)).toHaveLength(3);
        expect(Object.keys(game[kind].answers)).toHaveLength(2);
      }
      for (const list of [game.texts[0], game.texts[1]]) expect(new Set(Object.values(list)).size).toBe(6);
    }
  });
});
