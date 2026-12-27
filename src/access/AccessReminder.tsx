// Abo-Erinnerung auf der Startseite: einmal nach dem ersten fertigen Training und
// in den letzten Tagen des kostenlosen Zugangs. Nie waehrend eines Trainings.

import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Clock, PartyPopper, X } from 'lucide-react';
import { useLanguage } from '../contexts/LanguageContext';
import { useTrainingContext } from '../contexts/TrainingContext';
import { daysLeft, daysText, dismissKey, reminderFor } from './freeAccess';

interface Props { userId: string; freeUntil: string | null; onSubscribe: () => void }

const wasDismissed = (key: string) => { try { return localStorage.getItem(key) === '1'; } catch { return false; } };

export default function AccessReminder({ userId, freeUntil, onSubscribe }: Props) {
  const { t } = useLanguage();
  const { state } = useTrainingContext();
  const status = state.currentJob?.status;
  const training = status === 'running' || status === 'pending';
  const days = daysLeft(freeUntil);
  const [finished, setFinished] = useState(false);
  const [, redraw] = useState(0);

  useEffect(() => {
    if (days === null || training) return;
    let alive = true;
    invoke<{ status: string }[]>('get_training_history')
      .then(list => { if (alive) setFinished(Array.isArray(list) && list.some(j => j.status === 'completed')); })
      .catch(() => {});
    return () => { alive = false; };
  }, [days, training]);

  const kind = training ? null : reminderFor(days, finished);
  if (!kind || days === null) return null;
  const key = dismissKey(kind, userId, days);
  if (wasDismissed(key)) return null;
  const dismiss = () => {
    try { localStorage.setItem(key, '1'); } catch { /* dann kommt sie wieder */ }
    redraw(n => n + 1);
  };
  const Icon = kind === 'ending' ? Clock : PartyPopper;

  return (
    <section className="ft-notice mb-5" aria-label={t('access.label')}>
      <Icon className="w-[18px] h-[18px] flex-none" aria-hidden="true" />
      <p>
        <strong>{kind === 'ending' ? daysText(t, days) : t('access.firstModel.title')}</strong>{' '}
        {t(`access.${kind}.text`)}
      </p>
      <button type="button" onClick={onSubscribe} className="ft-btn ft-btn-primary">{t('access.subscribe')}</button>
      <button type="button" onClick={dismiss} aria-label={t('access.close')} title={t('access.close')} className="ft-icon-btn">
        <X className="w-4 h-4" />
      </button>
    </section>
  );
}
