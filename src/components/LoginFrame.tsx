import type { ReactNode } from 'react';
import { AlertCircle, Loader2 } from 'lucide-react';
import { useTheme } from '../contexts/ThemeContext';
import { useLanguage } from '../contexts/LanguageContext';
import BrandMark from './ui/BrandMark';

/** Rahmen aller Bildschirme vor der Anmeldung: Logo, Karte, Fusszeile. */
export default function LoginFrame({ children }: { children: ReactNode }) {
  const { currentTheme } = useTheme();
  const { t } = useLanguage();
  return (
    <div className={`min-h-screen flex items-center justify-center bg-gradient-to-br ${currentTheme.colors.background} p-4`}>
      <div className="w-full max-w-md">
        <div className="text-center mb-8">
          <div className="inline-flex mb-4"><BrandMark size={64} className="ft-mark-shadow" /></div>
          <h1 className="text-[30px] font-semibold tracking-[-0.035em] text-white mb-1">FrameTrain</h1>
          <p className="text-gray-400">{t('login.tagline')}</p>
        </div>
        {children}
        <p className="mt-8 text-center text-sm text-gray-500">{t('login.footer')}</p>
      </div>
    </div>
  );
}

export function LoginSpinner() {
  return <Loader2 className="h-5 w-5 animate-spin motion-reduce:animate-none" aria-hidden="true" />;
}

export function LoginAlert({ children }: { children: ReactNode }) {
  return (
    <div role="alert" className="mb-4 flex items-start gap-2 p-3 bg-red-500/10 border border-red-500/20 rounded-lg">
      <AlertCircle className="w-4 h-4 text-red-400 flex-shrink-0 mt-0.5" aria-hidden="true" />
      <div className="flex-1 text-sm text-red-300">{children}</div>
    </div>
  );
}

/** Klassen der Knoepfe auf diesen Bildschirmen. */
export function usePrimaryButton(): string {
  const { currentTheme } = useTheme();
  return `w-full py-3 px-4 bg-gradient-to-r ${currentTheme.colors.gradient} text-white font-semibold rounded-lg hover:opacity-90 transition-opacity disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2`;
}
export const SECONDARY_BUTTON =
  'w-full py-2.5 px-4 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-white text-sm font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2';
export const QUIET_BUTTON =
  'w-full py-2 text-sm text-gray-400 hover:text-white transition-colors disabled:opacity-50 rounded-lg';
