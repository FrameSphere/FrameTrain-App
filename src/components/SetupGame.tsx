// SetupGame.tsx – Zeitvertreib, waehrend beim ersten Start die Pakete laden.
//
// Der Nutzer sortiert Beispiele wie spaeter sein Modell: Bilder, Texte, Objekte.
// Nach jeder Runde steht ein Satz, was ein Modell dabei lernt. Das Spiel ist
// freiwillig, weiss nichts von der Installation und haelt sie nicht auf.

import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';

export const KINDS = ['image', 'text', 'objects'] as const;
export type Kind = (typeof KINDS)[number];
type Part = 'screw' | 'nut' | 'washer';

export const CARDS_PER_ROUND = 6;
/** Je Sprache und Antwort: firstLaunch.game.texts.<0|1>.<n> */
const TEXTS_PER_ANSWER = 6;
const FACTS_PER_KIND = 3;

export interface Card {
  /** 0 = linker Knopf, 1 = rechter Knopf */
  answer: 0 | 1;
  /** Text: welcher Satz */
  text: number;
  /** Objekte: was neben der Mutter liegt */
  other: Part;
  /** Lage der beiden Teile */
  turn: [number, number];
  size: [number, number];
}

function shuffle<T>(list: T[]): T[] {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Jede Antwort gleich oft, kein Satz doppelt. Ab der zweiten Runde einer Art schwerer. */
export function makeCards(round: number): Card[] {
  const hard = round >= KINDS.length;
  const turn = () => Math.round((Math.random() - 0.5) * (hard ? 300 : 30));
  const size = () => (hard ? 0.62 + Math.random() * 0.4 : 1);
  const half = CARDS_PER_ROUND / 2;
  const texts = [0, 1].map(() => shuffle(Array.from({ length: TEXTS_PER_ANSWER }, (_, i) => i)));
  return shuffle(Array.from({ length: CARDS_PER_ROUND }, (_, i) => {
    const answer = (i < half ? 0 : 1) as 0 | 1;
    return {
      answer,
      text: texts[answer][i % half],
      other: (hard ? 'washer' : 'screw') as Part,
      turn: [turn(), turn()] as [number, number],
      size: [size(), size()] as [number, number],
    };
  }));
}

const SHAPES: Record<Part, JSX.Element> = {
  screw: (
    <>
      <path className="is-light" d="M8 3h48v15H8z" />
      <path className="is-dark" d="M23 18h18v35l-9 9-9-9z" />
      <path className="is-thread" d="M23 27l18 6M23 37l18 6M23 47l18 6" />
    </>
  ),
  nut: (
    <>
      <path className="is-dark" fillRule="evenodd" d="M32 2 58 17v30L32 62 6 47V17zM32 19a13 13 0 1 0 0 26 13 13 0 0 0 0-26z" />
      <path className="is-light" d="M32 2 58 17v30l-14.7-8.5A13 13 0 0 0 32 19z" />
    </>
  ),
  washer: (
    <>
      <path className="is-dark" fillRule="evenodd" d="M32 4a28 28 0 1 0 0 56 28 28 0 0 0 0-56zm0 15a13 13 0 1 1 0 26 13 13 0 0 1 0-26z" />
      <path className="is-light" d="M32 4a28 28 0 0 1 28 28H45a13 13 0 0 0-13-13z" />
    </>
  ),
};

function Shape({ part, turn, size }: { part: Part; turn: number; size: number }) {
  return (
    <svg viewBox="0 0 64 64" style={{ transform: `rotate(${turn}deg) scale(${size})` }} aria-hidden="true">
      {SHAPES[part]}
    </svg>
  );
}

function CardFace({ kind, card }: { kind: Kind; card: Card }) {
  const { t } = useLanguage();
  if (kind === 'text') return <p>{t(`firstLaunch.game.texts.${card.answer}.${card.text}`)}</p>;

  const looks = (part: Part) => t(`firstLaunch.game.looks.${part}`);
  if (kind === 'image') {
    const part: Part = card.answer === 0 ? 'screw' : 'nut';
    return (
      <div role="img" aria-label={looks(part)}>
        <Shape part={part} turn={card.turn[0]} size={card.size[0]} />
      </div>
    );
  }
  const parts: Part[] = card.answer === 0 ? ['nut', card.other] : [card.other, 'nut'];
  return (
    <div role="img" aria-label={parts.map(looks).join(' | ')} className="ft-game-scene">
      {parts.map((part, i) => (
        <span key={part} className={part === 'nut' ? 'is-target' : undefined}>
          <Shape part={part} turn={card.turn[i]} size={card.size[i]} />
        </span>
      ))}
    </div>
  );
}

/** Das Setup hat zwei Ladeseiten: Die zweite macht da weiter, wo die erste aufhoerte. */
let lastRound = 0;
export function resetSetupGame() { lastRound = 0; }

export default function SetupGame() {
  const { t } = useLanguage();
  const [round, setRound] = useState(lastRound);
  const [cards, setCards] = useState(() => makeCards(lastRound));
  const [index, setIndex] = useState(0);
  /** Karten, bei denen die erste Antwort daneben lag */
  const [missed, setMissed] = useState<Set<number>>(() => new Set());
  const [wrong, setWrong] = useState(0);
  const nextButton = useRef<HTMLButtonElement>(null);

  const kind = KINDS[round % KINDS.length];
  const done = index === cards.length;
  const g = (key: string, params?: Record<string, string | number>) => t(`firstLaunch.game.${key}`, params);
  const answers = [0, 1].map(i => g(`${kind}.answers.${i}`));

  const answer = useCallback((given: 0 | 1) => {
    if (index >= cards.length) return;
    if (cards[index].answer === given) {
      setIndex(index + 1);
      setWrong(0);
    } else {
      setMissed(prev => new Set(prev).add(index));
      setWrong(n => n + 1);
    }
  }, [cards, index]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      answer(e.key === 'ArrowLeft' ? 0 : 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [answer]);

  // Mit der Tastatur geht es per Enter weiter
  useEffect(() => { if (done) nextButton.current?.focus({ preventScroll: true }); }, [done]);

  const nextRound = () => {
    lastRound = round + 1;
    setRound(lastRound);
    setCards(makeCards(lastRound));
    setIndex(0);
    setMissed(new Set());
  };

  const fact = Math.floor(round / KINDS.length) % FACTS_PER_KIND;
  let hint = g('start');
  if (wrong) hint = g('wrong');
  else if (index) hint = g(`right.${index % 3}`);

  return (
    <section className="ft-game" aria-labelledby="ft-game-title">
      <header>
        <h3 id="ft-game-title">{done ? g('roundDone') : g(`${kind}.question`)}</h3>
        <span aria-hidden="true">{g('count', { n: Math.min(index + 1, cards.length), total: cards.length })}</span>
      </header>

      {done ? (
        <div className="ft-game-done" role="status">
          <strong>{g('score', { n: cards.length - missed.size, total: cards.length })}</strong>
          <p>{g(`${kind}.facts.${fact}`)}</p>
          <button ref={nextButton} className="ft-btn ft-btn-primary" onClick={nextRound}>{g('next')}</button>
        </div>
      ) : (
        <>
          <div className="ft-game-deck">
            {cards.map((card, i) => {
              const depth = i - index;
              if (depth < -1 || depth > 2) return null;
              const gone = depth < 0 ? (card.answer === 0 ? 'is-gone-left' : 'is-gone-right') : '';
              return (
                <div
                  key={`${round}-${i}`}
                  className={`ft-game-card is-${kind} ${gone}`}
                  style={{ zIndex: 10 - depth, ...(depth > 0 && { transform: `translateY(${depth * 9}px) scale(${1 - depth * 0.05})` }) }}
                  aria-hidden={depth !== 0}
                >
                  {/* Neuer Schluessel startet das Wackeln bei jedem Fehlgriff neu */}
                  <div key={depth === 0 ? wrong : 0} className={depth === 0 && wrong ? 'is-wrong' : undefined}>
                    <CardFace kind={kind} card={card} />
                  </div>
                </div>
              );
            })}
          </div>
          <p className="ft-game-hint" role="status">{hint}</p>
          <div className="ft-game-answers">
            <button className="ft-btn ft-btn-ghost" onClick={() => answer(0)}><ArrowLeft aria-hidden="true" />{answers[0]}</button>
            <button className="ft-btn ft-btn-ghost" onClick={() => answer(1)}>{answers[1]}<ArrowRight aria-hidden="true" /></button>
          </div>
        </>
      )}
      <footer>{g('optional')}</footer>
    </section>
  );
}
