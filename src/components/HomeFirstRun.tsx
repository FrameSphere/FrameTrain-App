// HomeFirstRun.tsx – Startseite, solange es kein Modell gibt.
//
// Beantwortet zwei Fragen: Was entsteht hier, und womit fange ich an? Der Weg vom
// Modell bis zur Nutzung ist das Bild der Seite und zeigt Beispiele zum gewaehlten
// Ziel. Der eine Knopf sitzt am ersten Schritt und oeffnet den vorhandenen
// Import-Dialog mit einer passenden Suche. Zahlen stehen hier keine: es gibt noch
// keine Ergebnisse.

import { useState, type ReactNode } from 'react';
import { open as openUrl } from '@tauri-apps/plugin-shell';
import {
  ArrowRight, Bike, Bird, Bus, Car, Cat, Check, Code2, Dog, Fish, Image as ImageIcon,
  MessageSquare, Mic, PlayCircle, ScanSearch, Type, Workflow, type LucideIcon,
} from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { runCoachCommand } from '../ai/coachToolEvents';
import { navigateTo } from '../ui/navigationEvents';
import { VIDEOS, youtubeWatchUrl } from '../utils/videos';

export type GoalId = 'text' | 'image' | 'objects' | 'speech';

/** `search` ist ein Ausgangsmodell, das FrameTrain fuer dieses Ziel trainieren kann. */
export const GOALS: { id: GoalId; icon: LucideIcon; search: string }[] = [
  { id: 'text', icon: Type, search: 'distilbert/distilbert-base-multilingual-cased' },
  { id: 'image', icon: ImageIcon, search: 'google/vit-base-patch16-224' },
  { id: 'objects', icon: ScanSearch, search: 'Ultralytics/YOLO11' },
  { id: 'speech', icon: Mic, search: 'openai/whisper-tiny' },
];

const PICTURES: Record<'image' | 'objects', LucideIcon[]> = {
  image: [Cat, Dog, Bird, Fish],
  objects: [Car, Bike, Bus, Car],
};
/** Hoehen der Balken je Aufnahme */
const WAVES = [
  [5, 11, 17, 9, 14, 20, 12, 6, 10, 15, 7, 4],
  [4, 8, 14, 20, 13, 7, 11, 18, 10, 13, 6, 3],
  [7, 15, 10, 18, 8, 13, 20, 14, 9, 5, 9, 4],
  [3, 9, 18, 12, 20, 15, 8, 12, 17, 11, 6, 4],
];

/** Ein Beispiel (0–2 zum Lernen, 3 zum Pruefen): Eingabe und richtige Antwort. */
function Sample({ goal, index, checked = false }: { goal: GoalId; index: number; checked?: boolean }) {
  const { t } = useLanguage();
  const text = (part: 'in' | 'out') => t(`home.first.goals.${goal}.samples.${index}.${part}`);
  let input: ReactNode;
  if (goal === 'text') input = <span className="ft-ex-text">{text('in')}</span>;
  else if (goal === 'speech') {
    input = (
      <span className="ft-ex-wave">
        {WAVES[index].map((h, i) => <i key={i} style={{ height: h }} />)}
      </span>
    );
  } else {
    const Picture = PICTURES[goal][index];
    input = <span className={`ft-ex-pic ${goal === 'objects' ? 'is-boxed' : ''}`}><Picture strokeWidth={1.5} /></span>;
  }
  return (
    <div className={`ft-ex ${checked ? 'is-checked' : ''}`}>
      {input}
      <span className="ft-ex-out">{checked && <Check strokeWidth={2.5} />}{text('out')}</span>
    </div>
  );
}

const LAYERS = [[22, 50, 78], [14, 38, 62, 86], [32, 68]];
const LAYER_X = [16, 60, 104];

function Network() {
  return (
    <svg viewBox="0 0 120 100" className="ft-first-net">
      {LAYERS.slice(1).flatMap((to, l) => LAYERS[l].flatMap(y1 => to.map(y2 => (
        <line key={`${l}-${y1}-${y2}`} x1={LAYER_X[l]} y1={y1} x2={LAYER_X[l + 1]} y2={y2} />
      ))))}
      {LAYERS.flatMap((ys, l) => ys.map(y => <circle key={`${l}-${y}`} cx={LAYER_X[l]} cy={y} r="5.5" />))}
    </svg>
  );
}

function Curve() {
  const { t } = useLanguage();
  return (
    <div className="ft-first-curve">
      <span>{t('home.first.curve.error')}</span>
      <svg viewBox="0 0 120 80" preserveAspectRatio="none">
        <path d="M2 6 C 14 44, 26 40, 36 52 S 62 62, 76 67 S 104 72, 118 73" pathLength={1} />
      </svg>
      <span>{t('home.first.curve.time')}</span>
    </div>
  );
}

function Uses() {
  const { t } = useLanguage();
  const uses: [LucideIcon, string][] = [
    [MessageSquare, t('home.first.uses.chat')], [Code2, t('home.first.uses.api')], [Workflow, t('home.first.uses.apps')],
  ];
  return <div className="ft-first-uses">{uses.map(([Icon, label]) => <span key={label}><Icon />{label}</span>)}</div>;
}

export default function HomeFirstRun() {
  const { t } = useLanguage();
  const [goal, setGoal] = useState<GoalId>('text');
  const { search } = GOALS.find(g => g.id === goal)!;

  const findModel = () => {
    runCoachCommand({ kind: 'hfSearch', query: search });
    navigateTo('models');
  };
  const importOwn = () => {
    runCoachCommand({ kind: 'openDialog', target: 'add-model' });
    navigateTo('models');
  };

  const steps: { key: string; hint: string; picture: ReactNode }[] = [
    { key: 'data', hint: t(`home.first.goals.${goal}.data`), picture: [0, 1, 2].map(i => <Sample key={i} goal={goal} index={i} />) },
    { key: 'training', hint: t('home.first.steps.training'), picture: <Curve /> },
    { key: 'test', hint: t(`home.first.goals.${goal}.test`), picture: <Sample goal={goal} index={3} checked /> },
    { key: 'use', hint: t('home.first.steps.use'), picture: <Uses /> },
  ];

  return (
    <div className="ft-first">
      <header>
        <h1>{t('home.pipeline.title.empty')}</h1>
        <p>{t('home.first.intro')}</p>
      </header>

      <fieldset className="ft-goals">
        <legend className="sr-only">{t('home.pipeline.title.empty')}</legend>
        {GOALS.map(({ id, icon: Icon }) => (
          <label key={id}>
            <input type="radio" name="ft-goal" value={id} checked={goal === id} onChange={() => setGoal(id)} />
            <Icon aria-hidden="true" />
            {t(`home.first.goals.${id}.label`)}
          </label>
        ))}
      </fieldset>

      <ol className="ft-way" aria-label={t('home.first.way')}>
        <li className="is-next">
          <div className="ft-way-pic">
            <div key={goal} className="ft-way-in" aria-hidden="true">
              <Network />
              <code>{search.split('/')[1]}</code>
            </div>
            <button className="ft-btn ft-btn-primary" onClick={findModel}>
              {t('home.first.cta')}
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
          <h2>{t('home.pipeline.cols.model')}</h2>
          <p>{t('home.first.steps.model')}</p>
        </li>
        {steps.map((step, i) => (
          <li key={step.key}>
            <div className="ft-way-pic" aria-hidden="true">
              <div key={goal} className="ft-way-in" style={{ animationDelay: `${(i + 1) * 45}ms` }}>{step.picture}</div>
            </div>
            <h2>{t(`home.first.names.${step.key}`)}</h2>
            <p>{step.hint}</p>
          </li>
        ))}
      </ol>

      <div className="ft-first-more">
        <button onClick={importOwn}>{t('home.first.own')}</button>
        <button onClick={() => { void openUrl(youtubeWatchUrl(VIDEOS.train)).catch(() => {}); }}>
          <PlayCircle className="w-4 h-4" aria-hidden="true" />
          {t('home.first.video')}
        </button>
      </div>
    </div>
  );
}
