// Kostenloser Zugang (Testphase oder Gratismonate ohne Abo). Das Ende kommt vom
// Server; bei Abo, dauerhaftem Zugang und Team-Plaetzen ist es null.

/** Ab hier steht die Restzeit in der Seitenleiste (die Testphase dauert 14 Tage). */
export const SHOW_FROM_DAYS = 14;
/** Ab hier erinnert auch die Startseite. */
export const REMIND_FROM_DAYS = 3;

/** Kalendertage bis zum Ende (0 = heute), nie negativ; null = nichts anzeigen. */
export function daysLeft(freeUntil: string | null | undefined, now = Date.now()): number | null {
  if (!freeUntil) return null;
  const end = new Date(freeUntil);
  if (Number.isNaN(end.getTime())) return null;
  const today = new Date(now);
  const day = (d: Date) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 86_400_000;
  const days = Math.max(0, day(end) - day(today));
  return days <= SHOW_FROM_DAYS ? days : null;
}

export type Reminder = 'ending' | 'firstModel';

export function reminderFor(days: number | null, hasFinishedTraining: boolean): Reminder | null {
  if (days === null) return null;
  if (days <= REMIND_FROM_DAYS) return 'ending';
  return hasFinishedTraining ? 'firstModel' : null;
}

/** "Erstes Modell" kommt genau einmal, "laeuft aus" nach dem Schliessen am naechsten Tag wieder. */
export function dismissKey(kind: Reminder, userId: string, days: number): string {
  return `ft_access_${kind}_${userId}${kind === 'ending' ? `_${days}` : ''}`;
}

type T = (key: string, params?: Record<string, string>) => string;

/** `where`: ganzer Satz auf der Startseite oder Kurzform in der Seitenleiste */
export function daysText(t: T, days: number, where: 'left' | 'sidebar' = 'left'): string {
  if (days === 0) return t(`access.${where}.today`);
  if (days === 1) return t(`access.${where}.tomorrow`);
  return t(`access.${where}.days`, { count: String(days) });
}
