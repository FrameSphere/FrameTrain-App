// Wer die Einrichtung mit "Trotzdem starten" verlassen hat, sieht hier auf jeder
// Seite, dass zum Trainieren noch etwas fehlt, und kommt mit einem Klick zurueck.

import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Wrench } from 'lucide-react';
import { useLanguage } from '../../contexts/LanguageContext';

export default function SetupIncompleteBar({ onFinish }: { onFinish: () => void }) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  useEffect(() => {
    let alive = true;
    invoke<boolean>('is_setup_incomplete').then(v => { if (alive) setOpen(v === true); }).catch(() => {});
    return () => { alive = false; };
  }, []);
  if (!open) return null;
  return (
    <div className="ft-notice is-warn" role="status">
      <Wrench className="w-[18px] h-[18px] flex-none" aria-hidden="true" />
      <p><strong>{t('setupIncomplete.title')}</strong> {t('setupIncomplete.text')}</p>
      <button type="button" onClick={onFinish} className="ft-btn ft-btn-primary">{t('setupIncomplete.finish')}</button>
    </div>
  );
}
