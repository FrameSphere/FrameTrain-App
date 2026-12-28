import { useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { Key, Lock, Eye, EyeOff, ExternalLink, Info, MonitorSmartphone, Users } from 'lucide-react';
import { useTheme } from '../contexts/ThemeContext';
import { useLanguage } from '../contexts/LanguageContext';
import { parseSeatLoginError, type SeatEndReason, type SeatLoginError } from '../team/team';
import { minutes, parseLoginFailure, PAYMENT_URL } from '../auth/loginErrors';
import BrowserLogin from './BrowserLogin';
import LoginFrame, { LoginAlert, LoginSpinner, QUIET_BUTTON } from './LoginFrame';

/** Warum die automatische Anmeldung nicht geklappt hat. */
export interface LoginHint {
  kind: 'disconnected' | 'password' | 'other';
  message?: string;
}

interface LoginProps {
  onLogin: (apiKey: string, password: string, takeover?: boolean) => Promise<void>;
  /** Business: Anmeldung beim Start brauchte eine Entscheidung (gespeicherte Daten) */
  resume?: { apiKey: string; password: string; error: string } | null;
  /** Business: warum die App zuletzt abgemeldet hat */
  notice?: SeatEndReason | null;
  hint?: LoginHint | null;
  /** Browser-Login bestaetigt: Schluessel pruefen und anmelden */
  onBrowserApproved: (apiKey: string) => Promise<void>;
  /** Link frametrain://login: Browser-Anmeldung ohne Klick starten */
  autoStart?: boolean;
  /** Wunsch erledigt oder verworfen */
  onAutoStart?: () => void;
  /** Aus dem Uebergang nach der Einrichtung: gleich der Zugangsschluessel */
  startWithKey?: boolean;
}

const SEAT_PASSWORD_MIN = 8;

export default function Login({ onLogin, onBrowserApproved, resume = null, notice = null, hint = null, autoStart = false, onAutoStart, startWithKey = false }: LoginProps) {
  // Business-Plaetze haben kein Website-Konto und brauchen den Zugangsschluessel
  const [mode, setMode] = useState<'browser' | 'key'>(resume || notice || startWithKey ? 'key' : 'browser');
  const [expired, setExpired] = useState(false);
  const [apiKey, setApiKey] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [needsDesktopPassword, setNeedsDesktopPassword] = useState(false);
  // Business-Platz: Passwort festlegen oder Platz von anderem Geraet uebernehmen
  const [seat, setSeat] = useState<SeatLoginError | null>(() => (resume ? parseSeatLoginError(resume.error) : null));
  const [newPassword, setNewPassword] = useState('');
  const [newPasswordConfirm, setNewPasswordConfirm] = useState('');
  const { currentTheme } = useTheme();
  const { t } = useLanguage();

  // Anmeldung beim Start: Daten und Rueckfrage uebernehmen
  useEffect(() => {
    if (!resume) return;
    setMode('key');
    setApiKey(resume.apiKey);
    setPassword(resume.password);
    setSeat(parseSeatLoginError(resume.error));
  }, [resume]);

  useEffect(() => {
    if (!autoStart || mode === 'browser' && !seat) return; // startet BrowserLogin
    // Mitten in einer Anmeldung: der Link holt nur das Fenster nach vorn
    if (loading || seat) onAutoStart?.();
    else { setError(''); setMode('browser'); }
  }, [autoStart, mode, seat, loading, onAutoStart]);

  const fail = (err: unknown) => {
    const seatError = parseSeatLoginError(err);
    if (seatError && seatError.code !== 'seat_locked') {
      setSeat(seatError);
      return;
    }
    const failure = parseLoginFailure(err);
    setExpired(failure.code === 'access_expired' && !failure.seat);
    const msg: string =
      failure.code === 'offline' || failure.code === 'server' ? t(`login.browser.errors.${failure.code}`)
      : failure.code === 'rate_limited' ? t('login.browser.errors.rate_limited', { count: minutes(failure.retryAfter) })
      : failure.code === 'access_expired' && failure.seat ? t('login.issue.access_expired.seatText')
      : failure.message || t('login.errors.loginFailed');
    if (msg.includes('Kein Desktop-Passwort') || msg.includes('desktop-password') || msg.includes('needsDesktopPassword')) {
      setNeedsDesktopPassword(true);
    }
    setError(msg);
  };

  const takeOver = async () => {
    setError('');
    setLoading(true);
    try {
      await onLogin(apiKey, password, true);
    } catch (err) {
      fail(err);
    } finally {
      setLoading(false);
    }
  };

  const setSeatPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    if (newPassword.length < SEAT_PASSWORD_MIN) {
      setError(t('login.seat.passwordShort', { min: SEAT_PASSWORD_MIN }));
      return;
    }
    if (newPassword !== newPasswordConfirm) {
      setError(t('login.seat.passwordMismatch'));
      return;
    }
    setLoading(true);
    try {
      await invoke('team_set_seat_password', { apiKey, password: newPassword });
      setPassword(newPassword);
      setSeat(null);
      await onLogin(apiKey, newPassword);
    } catch (err) {
      fail(err);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setNeedsDesktopPassword(false);
    setExpired(false);

    if (!apiKey.startsWith('ft_') || apiKey.length < 24) {
      setError(t('login.errors.apiKeyInvalid'));
      return;
    }
    // Business-Platz ohne Passwort: das Feld darf leer bleiben, der Server fragt nach
    if (password && password.length < 6) {
      setError(t('login.errors.passwordShort'));
      return;
    }

    setLoading(true);
    try {
      await onLogin(apiKey, password);
    } catch (err) {
      fail(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <LoginFrame>
        {/* Business: Hinweis, warum zuletzt abgemeldet wurde */}
        {notice && !seat && (
          <div role="status" className="mb-4 flex items-start gap-2 p-3 rounded-lg border border-white/10 bg-white/5">
            <Users className="w-4 h-4 text-gray-300 flex-shrink-0 mt-0.5" />
            <p className="text-sm text-gray-300">{t(`login.seat.ended.${notice}`)}</p>
          </div>
        )}

        {hint && !seat && (
          <div role="status" className="mb-4 flex items-start gap-2 p-3 rounded-lg border border-white/10 bg-white/5">
            <Info className="w-4 h-4 text-gray-300 flex-shrink-0 mt-0.5" aria-hidden="true" />
            <p className="text-sm text-gray-300">
              {t(`login.hint.${hint.kind}`)}{hint.message ? ` (${hint.message})` : ''}
            </p>
          </div>
        )}

        {mode === 'browser' && !seat ? (
          <BrowserLogin autoStart={autoStart} onAutoStart={onAutoStart} onApproved={onBrowserApproved} onUseKey={() => { setError(''); setMode('key'); }} />
        ) : seat?.code === 'seat_password' ? (
          /* Business-Platz, erste Anmeldung: eigenes Passwort festlegen */
          <form onSubmit={setSeatPassword} className="ft-sheet rounded-[20px] p-8">
            <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-1">{t('login.seat.passwordTitle')}</h2>
            <p className="text-sm text-gray-400 mb-6">
              {seat.teamName
                ? t('login.seat.passwordIntroTeam', { name: seat.seatName ?? '', team: seat.teamName })
                : t('login.seat.passwordIntro')}
            </p>
            <div className="mb-4">
              <label htmlFor="seatPassword" className="block text-sm font-medium text-gray-300 mb-2">{t('login.seat.newPassword')}</label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none"><Lock className="h-5 w-5 text-gray-400" /></div>
                <input id="seatPassword" type={showPassword ? 'text' : 'password'} value={newPassword} autoFocus
                  onChange={e => { setNewPassword(e.target.value); setError(''); }} disabled={loading} autoComplete="new-password"
                  className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-lg text-white placeholder-gray-500 focus:outline-none focus:ring-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed" style={{ '--tw-ring-color': currentTheme.colors.primary } as React.CSSProperties} />
              </div>
              <p className="mt-1 text-xs text-gray-400">{t('login.seat.passwordHint', { min: SEAT_PASSWORD_MIN })}</p>
            </div>
            <div className="mb-5">
              <label htmlFor="seatPasswordConfirm" className="block text-sm font-medium text-gray-300 mb-2">{t('login.seat.confirmPassword')}</label>
              <div className="relative">
                <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none"><Lock className="h-5 w-5 text-gray-400" /></div>
                <input id="seatPasswordConfirm" type={showPassword ? 'text' : 'password'} value={newPasswordConfirm}
                  onChange={e => { setNewPasswordConfirm(e.target.value); setError(''); }} disabled={loading} autoComplete="new-password"
                  className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-lg text-white placeholder-gray-500 focus:outline-none focus:ring-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed" style={{ '--tw-ring-color': currentTheme.colors.primary } as React.CSSProperties} />
              </div>
              <label className="mt-2 flex items-center gap-2 text-xs text-gray-400 cursor-pointer w-fit">
                <input type="checkbox" checked={showPassword} onChange={e => setShowPassword(e.target.checked)} />
                {t('login.seat.showPassword')}
              </label>
            </div>
            {error && <LoginAlert>{error}</LoginAlert>}
            <button type="submit" disabled={loading || !newPassword}
              className={`w-full py-3 px-4 bg-gradient-to-r ${currentTheme.colors.gradient} text-white font-semibold rounded-lg hover:opacity-90 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2`}>
              {loading ? <><LoginSpinner />{t('login.submitting')}</> : t('login.seat.passwordSubmit')}
            </button>
            <button type="button" onClick={() => { setSeat(null); setError(''); }} disabled={loading}
              className="w-full mt-3 py-2 text-sm text-gray-400 hover:text-white transition-colors">
              {t('login.seat.back')}
            </button>
          </form>
        ) : seat?.code === 'seat_in_use' ? (
          /* Business-Platz laeuft auf einem anderen Geraet: hier weiterarbeiten? */
          <div className="ft-sheet rounded-[20px] p-8">
            <div className="flex items-center gap-2 mb-1">
              <MonitorSmartphone className="w-5 h-5 text-gray-300" />
              <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white">{t('login.seat.inUseTitle')}</h2>
            </div>
            <p className="text-sm text-gray-400 mb-6">
              {t('login.seat.inUseText', { device: seat.deviceName || t('login.seat.otherDevice') })}
            </p>
            {error && <LoginAlert>{error}</LoginAlert>}
            <button type="button" onClick={() => { void takeOver(); }} disabled={loading}
              className={`w-full py-3 px-4 bg-gradient-to-r ${currentTheme.colors.gradient} text-white font-semibold rounded-lg hover:opacity-90 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2`}>
              {loading ? <><LoginSpinner />{t('login.submitting')}</> : t('login.seat.takeover')}
            </button>
            <button type="button" onClick={() => { setSeat(null); setError(''); }} disabled={loading}
              className="w-full mt-3 py-2 text-sm text-gray-400 hover:text-white transition-colors">
              {t('login.seat.back')}
            </button>
          </div>
        ) : (
        /* Login Card */
        <form onSubmit={handleSubmit} className="ft-sheet rounded-[20px] p-8">
          <h2 className="text-[19px] font-semibold tracking-[-0.02em] text-white mb-6">{t('login.title')}</h2>

          {/* API-Key */}
          <div className="mb-5">
            <label htmlFor="apiKey" className="block text-sm font-medium text-gray-300 mb-2">
              {t('login.apiKey.label')}
            </label>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                <Key className="h-5 w-5 text-gray-400" />
              </div>
              <input
                id="apiKey"
                type="text"
                value={apiKey}
                onChange={e => { setApiKey(e.target.value); setError(''); setNeedsDesktopPassword(false); }}
                placeholder="ft_xxxxxxxxxxxxxxxx"
                disabled={loading}
                className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 rounded-lg text-white placeholder-gray-500 focus:outline-none focus:ring-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                style={{ '--tw-ring-color': currentTheme.colors.primary } as React.CSSProperties}
              />
            </div>
            <p className="mt-1 text-xs text-gray-400">{t('login.apiKey.hint')}</p>
          </div>

          {/* Passwort */}
          <div className="mb-5">
            <label htmlFor="password" className="block text-sm font-medium text-gray-300 mb-2">
              {t('login.password.label')}
            </label>
            <div className="relative">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                <Lock className="h-5 w-5 text-gray-400" />
              </div>
              <input
                id="password"
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={e => { setPassword(e.target.value); setError(''); setNeedsDesktopPassword(false); }}
                placeholder={t('login.password.placeholder')}
                disabled={loading}
                className="w-full pl-10 pr-12 py-3 bg-white/5 border border-white/10 rounded-lg text-white placeholder-gray-500 focus:outline-none focus:ring-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
                style={{ '--tw-ring-color': currentTheme.colors.primary } as React.CSSProperties}
              />
              <button
                type="button"
                onClick={() => setShowPassword(p => !p)}
                aria-label={t('login.seat.showPassword')}
                aria-pressed={showPassword}
                className="absolute inset-y-0 right-0 pr-3 flex items-center text-gray-400 hover:text-white transition-colors"
              >
                {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
            {/* Hover-Tooltip */}
            <div className="mt-1 flex items-center gap-1 group relative w-fit">
              <Info className="h-3.5 w-3.5 text-gray-500 cursor-help" />
              <span className="text-xs text-gray-500 cursor-help">{t('login.password.hintLabel')}</span>
              <div className="absolute bottom-full left-0 mb-2 hidden group-hover:block z-10 w-72">
                <div className="bg-gray-900 border border-white/10 rounded-lg p-3 shadow-xl text-xs text-gray-300 leading-relaxed">
                  <p className="font-semibold text-white mb-1">{t('login.password.tooltipTitle')}</p>
                  <p><span className="text-purple-400">E-Mail-Account:</span> {t('login.password.tooltipEmail')}</p>
                  <p className="mt-1"><span className="text-blue-400">{t('login.password.tooltipOAuthLabel')}</span> {t('login.password.tooltipOAuth')}</p>
                </div>
                <div className="w-2.5 h-2.5 bg-gray-900 border-r border-b border-white/10 rotate-45 ml-3 -mt-1.5" />
              </div>
            </div>
          </div>

          {/* Fehlermeldung */}
          {error && (
            <LoginAlert>
              <p>{error}</p>
              {(needsDesktopPassword || expired) && (
                <a
                  href={expired ? PAYMENT_URL : 'https://frame-train.com/dashboard'}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 mt-1.5 text-xs text-purple-400 hover:text-purple-300 underline"
                >
                  <ExternalLink className="w-3 h-3" />
                  {t(expired ? 'login.issue.activate' : 'login.dashboardLink')}
                </a>
              )}
            </LoginAlert>
          )}

          <button
            type="submit"
            disabled={loading || !apiKey}
            className={`w-full py-3 px-4 bg-gradient-to-r ${currentTheme.colors.gradient} text-white font-semibold rounded-lg hover:opacity-90 transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2`}
          >
            {loading ? <><LoginSpinner />{t('login.submitting')}</> : t('login.submit')}
          </button>
        </form>
        )}

        {/* Wer keinen API-Key hat, findet hier den Weg dorthin. */}
        {mode === 'key' && !seat && (
          <div className="mt-4 space-y-2 text-center">
            <button type="button" disabled={loading} onClick={() => { setError(''); setMode('browser'); }} className={QUIET_BUTTON}>
              {t('login.browser.useBrowser')}
            </button>
            <div className="pt-4 border-t border-white/10 space-y-2">
              <a
                href="https://frame-train.com/dashboard"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 text-sm text-purple-400 hover:text-purple-300 transition-colors"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                {t('login.noKeyLink')}
              </a>
              <p className="text-xs text-gray-600">{t('login.noKeyHint')}</p>
            </div>
          </div>
        )}
    </LoginFrame>
  );
}
